"""Add artworks that are not on WikiArt to the local artwork index (app/assets/wikiart_index.npz) from a curated list,
scripts/extra_works.csv (columns wikidata_id, image_url, artist, title, date; one artwork per row).

For each row:
  1. the Wikidata item is checked: it must exist and record a creator (P170) that shares a name word with the
     row's artist; when its inception year (P571) is recorded it must equal the row's date; when the image is a
     Wikimedia Commons file, the item's image (P18) must be that file. A row that fails is reported and not added.
  2. the image is downloaded: a Commons file page (https://commons.wikimedia.org/wiki/File:...), a
     Special:FilePath link or an upload.wikimedia.org URL is resolved through the Commons API and checked against
     the SHA-1 Commons gives; any other URL is downloaded as it is
  3. embedded with the same encoder as the index (CLIP ViT-L/14@336 projected global embedding,
     build_wikiart_full_index.Encoder): the full-size image and two small copies (236 and 474 px wide, JPEG
     quality 80, the sizes Pinterest serves), and the L2-normalised mean of the three is stored (float16), so
     a small re-shared copy still reaches the match threshold
  4. merged into the index without duplicates, as source "wikidata" with artwork_id
     "Wikidata/<artist-slug>_<QID>" (the artist slug keeps the artist fallback working) and the Wikidata item as
     its URL:
       - the same QID already in the index: its row and embedding are updated if they changed, else skipped
       - an image >= --dup-sim similar to any index entry (the same picture, already in the index): skipped
       - anything else: appended

Wikidata answers, Commons answers, images and embeddings are cached under --cache, so a rerun makes no request for
what is already there; requests are --delay seconds apart. The previous index is kept once as
<cache>/wikiart_index.pre_extra.npz.

    /workspace/.venv/bin/python scripts/add_extra_works.py
    /workspace/.venv/bin/python scripts/add_extra_works.py --dry-run
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
import iconography as icon  # noqa: E402
from add_wikiart_artists import cached, index_rows  # noqa: E402
from build_wikiart_full_index import slug  # noqa: E402

CSV = ROOT / "scripts" / "extra_works.csv"
CACHE = ROOT / "data/features/extra_works"
COLUMNS = ("wikidata_id", "image_url", "artist", "title", "date")
SOURCE = "wikidata"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
FIELDS = icon.FULL_FIELDS
_QID = re.compile(r"Q[1-9]\d*")
# A curated work is often uploaded as a small re-shared copy (Pinterest serves pins 236 and 474 px wide), and a
# drawing loses most at that size: its index embedding is the mean of the full-size image's and these copies'.
PIN_WIDTHS, PIN_QUALITY = (236, 474), 80
VARIANTS = "avg-full-" + "-".join(map(str, PIN_WIDTHS)) + f"q{PIN_QUALITY}"  # in the embedding cache key


def small_copy(data: bytes, width: int, quality: int = PIN_QUALITY) -> bytes:
    """The image resized to `width` px wide (aspect kept, Lanczos) and saved as JPEG, as an image site serves it.
    An image no wider than `width` is only re-encoded."""
    import io
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.width > width:
            im = im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=quality)
        return b.getvalue()


def variants(data: bytes) -> list[bytes]:
    """What is embedded for one curated image: the file itself, then its PIN_WIDTHS copies."""
    return [data] + [small_copy(data, w) for w in PIN_WIDTHS]


def averaged(embs: np.ndarray) -> np.ndarray:
    """The L2-normalised mean of L2-normalised embeddings (n, d) -> (d,) float32."""
    e = np.asarray(embs, np.float32)
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    m = e.mean(axis=0)
    return m / np.linalg.norm(m)


def read_list(path: Path) -> list[dict]:
    """The curated rows, stripped. Raises ValueError for a wrong header, a bad QID, an empty field, a date that is
    not a year, or a QID listed twice."""
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        if tuple(r.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: the columns must be {','.join(COLUMNS)}; found {r.fieldnames}")
        rows, seen = [], set()
        for n, d in enumerate(r, start=2):
            d = {k: (d.get(k) or "").strip() for k in COLUMNS}
            if not _QID.fullmatch(d["wikidata_id"]):
                raise ValueError(f"{path}:{n}: not a Wikidata item id: {d['wikidata_id']!r}")
            if not all(d.values()):
                raise ValueError(f"{path}:{n}: every column needs a value")
            if not re.fullmatch(r"\d{3,4}", d["date"]):
                raise ValueError(f"{path}:{n}: date must be a year, e.g. 1924: {d['date']!r}")
            if d["wikidata_id"] in seen:
                raise ValueError(f"{path}:{n}: {d['wikidata_id']} is listed twice")
            seen.add(d["wikidata_id"])
            rows.append(d)
    return rows


def commons_file(url: str) -> str | None:
    """A Wikimedia Commons image URL -> its file name with spaces ("Abraham Manievich. Self-Portrait.jpg"); None for
    any other URL. Accepts file pages, Special:FilePath links and upload.wikimedia.org URLs."""
    p = urllib.parse.urlsplit(url)
    path = urllib.parse.unquote(p.path)
    if p.scheme != "https":
        return None
    if p.hostname == "commons.wikimedia.org":
        m = re.fullmatch(r"/wiki/(?:File:|Special:FilePath/)(.+)", path)
    elif p.hostname == "upload.wikimedia.org":
        m = re.fullmatch(r"/wikipedia/commons/(?:thumb/)?[0-9a-f]/[0-9a-f]{2}/([^/]+)(?:/.*)?", path)
    else:
        m = None
    return m.group(1).replace("_", " ").strip() if m else None


def same_file(a: str, b: str) -> bool:
    """Two Commons file names are the same file (underscores = spaces; the first letter is case-insensitive)."""
    a, b = a.replace("_", " ").strip(), b.replace("_", " ").strip()
    return a[:1].upper() + a[1:] == b[:1].upper() + b[1:]


def check_item(row: dict, ent: dict, creator_label: str) -> list[str]:
    """Problems with the row against its Wikidata item (ent: wbgetentities, labels + claims; creator_label: the
    English label of its first creator). [] = checked."""
    if not ent:
        return [f"{row['wikidata_id']} does not exist on Wikidata"]
    out = []
    if not icon._claim_ids(ent, "P170"):
        out.append("Wikidata records no creator (P170): not an artwork")
    elif not (icon._name_words(creator_label) & icon._name_words(row["artist"])):
        out.append(f"Wikidata's creator is {creator_label!r}, not {row['artist']!r}")
    year = icon._claim_year(ent)
    if year and year != row["date"]:
        out.append(f"Wikidata dates it {year}, the list {row['date']}")
    f = commons_file(row["image_url"])
    p18 = [((c.get("mainsnak") or {}).get("datavalue") or {}).get("value") for c in (ent.get("claims") or {}).get("P18") or []]
    if f and not any(isinstance(v, str) and same_file(v, f) for v in p18):
        out.append(f"the image {f!r} is not the item's image (P18: {p18 or 'none'})")
    return out


def artwork_id(row: dict) -> str:
    return f"Wikidata/{slug(row['artist'])}_{row['wikidata_id']}"


def index_row(row: dict) -> dict:
    return {"artwork_id": artwork_id(row), "artist": row["artist"], "title": row["title"], "year": row["date"],
            "style": "", "url": f"https://www.wikidata.org/wiki/{row['wikidata_id']}", "source": SOURCE,
            "viewer_top": "", "viewer_share": "", "n_votes": ""}


def qid_of(r: dict) -> str | None:
    """The QID of an index row added from the curated list; None for any other row."""
    if r.get("source") != SOURCE:
        return None
    q = r["artwork_id"].rsplit("_", 1)[-1]
    return q if _QID.fullmatch(q) else None


def merge(rows: list[dict], E: np.ndarray, works: list[dict], embs: np.ndarray, dup_sim: float
          ) -> tuple[list[dict], np.ndarray, dict]:
    """rows/E: the index; works: curated rows (read_list) and embs their L2-normalised embeddings.
    -> (rows, E, {"added": [qid], "updated": [qid], "skipped": [(qid, reason)]}). Never adds a work twice."""
    rows, E = list(rows), np.asarray(E, np.float32).copy()
    by_qid = {q: i for i, r in enumerate(rows) if (q := qid_of(r))}
    rep: dict = {"added": [], "updated": [], "skipped": []}
    for w, e in zip(works, np.asarray(embs, np.float32)):
        q, new = w["wikidata_id"], index_row(w)
        if q in by_qid:
            i = by_qid[q]
            if rows[i] == new and float(E[i] @ e) >= 0.999:
                rep["skipped"].append((q, f"in the index as {rows[i]['artwork_id']}"))
            else:
                rows[i], E[i] = new, e
                rep["updated"].append(q)
            continue
        sims = E @ e if len(E) else np.zeros(0)
        j = int(np.argmax(sims)) if len(sims) else -1
        if j >= 0 and sims[j] >= dup_sim:
            rep["skipped"].append((q, f"same picture as {rows[j]['artwork_id']} (cosine {sims[j]:.3f})"))
            continue
        rows.append(new)
        E = np.concatenate([E, e[None]])
        by_qid[q] = len(rows) - 1
        rep["added"].append(q)
    return rows, E, rep


class Getter:
    """GETs with a User-Agent and `delay` seconds between requests. get(url, params) -> bytes."""

    def __init__(self, delay: float, opener=None, sleep=time.sleep, clock=time.monotonic):
        self.delay, self.opener, self.sleep, self.clock, self.last, self.requests = delay, opener, sleep, clock, None, 0

    def get(self, url: str, params: dict | None = None) -> bytes:
        if params:
            url += "?" + urllib.parse.urlencode(params)
        if self.last is not None and (left := self.delay - (self.clock() - self.last)) > 0:
            self.sleep(left)
        self.last, self.requests = self.clock(), self.requests + 1
        if self.opener:
            return self.opener(url)
        req = urllib.request.Request(url, headers={"User-Agent": icon.USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()


def fetch(row: dict, get, cache: Path) -> tuple[list[str], Path | None]:
    """(problems, image path) for one curated row: the Wikidata check, then the image (cached)."""
    q = row["wikidata_id"]
    wd = lambda i: json.loads(cached(cache / "wikidata" / f"{i}.json", lambda: get(icon.WIKIDATA_API, {  # noqa: E731
        "action": "wbgetentities", "ids": i, "props": "labels|claims", "languages": "en", "format": "json"})))
    ent = (wd(q).get("entities") or {}).get(q) or {}
    if "missing" in ent:
        ent = {}
    creators = icon._claim_ids(ent, "P170")
    label = icon._label((wd(creators[0]).get("entities") or {}).get(creators[0]) or {}) if creators else ""
    problems = check_item(row, ent, label)
    img = cache / "img" / f"{q}.jpg"
    if problems:
        return problems, None
    f = commons_file(row["image_url"])
    if f is None:
        cached(img, lambda: get(row["image_url"]))
        return [], img
    info = json.loads(cached(cache / "commons" / f"{q}.json", lambda: get(COMMONS_API, {
        "action": "query", "titles": f"File:{f}", "prop": "imageinfo", "iiprop": "url|sha1", "format": "json"})))
    ii = next(iter((info.get("query") or {}).get("pages", {}).values()), {}).get("imageinfo") or [{}]
    url, sha1 = ii[0].get("url", "").split("?", 1)[0], ii[0].get("sha1", "")
    if not url:
        return [f"Commons has no file {f!r}"], None
    data = cached(img, lambda: get(url))
    if sha1 and hashlib.sha1(data).hexdigest() != sha1:
        img.unlink()
        return [f"the downloaded {f!r} does not have Commons' SHA-1"], None
    return [], img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", default=str(CSV))
    ap.add_argument("--index", default=str(icon.INDEX_FILE))
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--dup-sim", type=float, default=0.95, help="an image this similar to an index entry is a duplicate")
    ap.add_argument("--dry-run", action="store_true", help="report, do not write the index")
    a = ap.parse_args()
    cache, path = Path(a.cache), Path(a.index)
    works = read_list(Path(a.list))
    idx = icon.load_index(path)
    if idx is None:
        sys.exit(f"no readable index at {path}")
    if tuple(idx.fields) != tuple(FIELDS):
        sys.exit(f"{path} has fields {idx.fields}; expected the extended index ({FIELDS})")
    rows, E = index_rows(idx), idx.embeddings.astype(np.float32)
    print(f"index: {len(rows):,} artworks; {len(works)} curated works in {a.list}")
    getter, ok, imgs = Getter(a.delay), [], []
    for w in works:
        problems, img = fetch(w, getter.get, cache)
        if problems:
            print(f"  ! {w['wikidata_id']} ({w['artist']}, {w['title']}) not added: " + "; ".join(problems))
            continue
        ok.append(w)
        imgs.append(img)
    emb_f = cache / "embeddings.npz"
    done = {}
    if emb_f.exists():
        with np.load(emb_f, allow_pickle=False) as z:
            done = {(q, s): e for q, s, e in zip(z["qids"].tolist(), z["sha"].tolist(), z["emb"])}
    keys = [(w["wikidata_id"], f"{hashlib.sha256(p.read_bytes()).hexdigest()}:{VARIANTS}") for w, p in zip(ok, imgs)]
    todo = [k for k, key in enumerate(keys) if key not in done]
    if todo:
        from build_wikiart_full_index import Encoder
        from build_wikiart_index import clip_id
        srcs = [v for k in todo for v in variants(imgs[k].read_bytes())]  # full size, then the small copies
        em, enc_ok = Encoder(clip_id(), 32, 4)(srcs)
        got = dict(zip(enc_ok, em))
        n = 1 + len(PIN_WIDTHS)
        for t, k in enumerate(todo):
            vs = [got[i] for i in range(t * n, (t + 1) * n) if i in got]
            if len(vs) == n:  # all readable
                done[keys[k]] = averaged(np.stack(vs))
        tmp = emb_f.with_suffix(".tmp.npz")
        np.savez(tmp, qids=np.array([k[0] for k in done]), sha=np.array([k[1] for k in done]),
                 emb=np.stack(list(done.values())))
        tmp.replace(emb_f)
    pairs = [(w, done[k]) for w, k in zip(ok, keys) if k in done]
    if not pairs:
        print("nothing to merge")
        return
    embs = np.stack([e.astype(np.float32) for _, e in pairs])
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    rows, E, rep = merge(rows, E, [w for w, _ in pairs], embs, a.dup_sim)
    print(f"  {len(rep['added'])} added, {len(rep['updated'])} updated, {len(rep['skipped'])} skipped "
          f"({getter.requests} requests this run)")
    for q in rep["added"]:
        print(f"    + {q}")
    for q in rep["updated"]:
        print(f"    ^ {q}")
    for q, why in rep["skipped"]:
        print(f"    = {q}: {why}")
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "merge.json").write_text(json.dumps(rep, indent=1))
    if a.dry_run or not (rep["added"] or rep["updated"]):
        print("index not written" + (" (dry run)" if a.dry_run else " (no change)"))
        return
    backup = cache / f"{path.stem}.pre_extra.npz"  # outside app/assets: never packaged
    if not backup.exists():
        shutil.copy2(path, backup)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    tmp = path.with_suffix(".tmp.npz")
    icon.save_index(tmp, E, rows, idx.clip, dt.datetime.now(dt.timezone.utc).date().isoformat(), fields=FIELDS)
    tmp.replace(path)
    src = Counter(r["source"] for r in rows)
    print(f"wrote {path}: {len(rows):,} artworks ({src['artemis']:,} ArtEmis, {src['wikiart']:,} WikiArt only, "
          f"{src[SOURCE]:,} Wikidata), {path.stat().st_size:,} bytes, SHA-256 {icon.file_sha256(path)}; "
          f"previous index: {backup.name}")


if __name__ == "__main__":
    main()
