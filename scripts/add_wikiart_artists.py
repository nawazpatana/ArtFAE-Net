"""Add every WikiArt artwork of some artists to the local artwork index (app/assets/wikiart_index.npz).

For each artist slug (the part after wikiart.org/en/, e.g. abraham-manievich):
  1. the artist's artwork list from WikiArt's own JSON listing (/en/<artist>/mode/all-paintings?json=2, page by
     page): title, year, page URL, image URL
  2. each artwork's page (its first style) and its full-size image
  3. the image embedded with the same encoder as the index (CLIP ViT-L/14@336 projected global embedding,
     build_wikiart_full_index.Encoder), L2-normalised, float16
  4. merged into the index without duplicates:
       - the same work already in the index (same artist and page slug, or the same artist + title without a year
         or "(n)": build_wikiart_full_index.work_key): skipped; but when that row is one of the 256 x 256
         Artificio/WikiArt images (ids in data/features/wikiart_index_ext/hf_*.npz), its embedding and URL are
         replaced by the full-size image's (the squashed copy rarely reaches the 0.95 match threshold)
       - an image >= --dup-sim similar to any index entry (the same picture under another name): skipped
       - anything else: appended as a WikiArt-only work (source "wikiart", no viewer votes)

Polite and resumable: robots.txt is read first and every URL is checked against it (with its Crawl-delay if longer
than --delay); requests are --delay seconds apart; the listing, the pages, the images and the embeddings are cached
under --cache, so a rerun makes no request for what is already there. The previous index is kept once as
<cache>/wikiart_index.pre_artists.npz.

    /workspace/.venv/bin/python scripts/add_wikiart_artists.py abraham-manievich
    /workspace/.venv/bin/python scripts/add_wikiart_artists.py --dry-run abraham-manievich david-burliuk
"""
import argparse
import datetime as dt
import json
import re
import shutil
import sys
import time
import urllib.request
import urllib.robotparser
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
import iconography as icon  # noqa: E402
from build_wikiart_full_index import slug, work_key  # noqa: E402

SITE = "https://www.wikiart.org"
CACHE = ROOT / "data/features/wikiart_artists"
HF_SHARDS = ROOT / "data/features/wikiart_index_ext"
USER_AGENT = icon.USER_AGENT
FIELDS = icon.FULL_FIELDS


class Fetcher:
    """GETs that obey robots.txt and keep `delay` seconds between requests. get(url) -> bytes."""

    def __init__(self, delay: float, opener=None, robots_txt: str | None = None, sleep=time.sleep, clock=time.monotonic):
        self.opener = opener or self._urlopen
        self.sleep, self.clock, self.last = sleep, clock, None
        self.robots = urllib.robotparser.RobotFileParser()
        self.delay = delay
        text = robots_txt if robots_txt is not None else self._raw(f"{SITE}/robots.txt").decode("utf-8", "replace")
        self.robots.parse(text.splitlines())
        cd = self.robots.crawl_delay(USER_AGENT)
        self.delay = max(delay, float(cd or 0))
        self.requests = 0

    @staticmethod
    def _urlopen(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read()

    def _raw(self, url: str) -> bytes:
        self._wait()
        return self.opener(url)

    def _wait(self):
        if self.last is not None:
            left = self.delay - (self.clock() - self.last)
            if left > 0:
                self.sleep(left)
        self.last = self.clock()

    def get(self, url: str) -> bytes:
        if not self.robots.can_fetch(USER_AGENT, url):
            raise PermissionError(f"robots.txt disallows {url}")
        self.requests += 1
        return self._raw(url)


def cached(path: Path, make) -> bytes:
    """The bytes at path, else make() written there first (atomically)."""
    if path.exists():
        return path.read_bytes()
    data = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return data


def artist_works(artist: str, get, cache: Path) -> list[dict]:
    """[{slug, title, year, artist, url, image}] for every artwork on the artist's WikiArt pages, in WikiArt's order."""
    works, seen, page, total = [], set(), 1, None
    while True:
        url = f"{SITE}/en/{artist}/mode/all-paintings?json=2&layout=new&page={page}&resultType=masonry"
        d = json.loads(cached(cache / artist / f"list_{page:03d}.json", lambda: get(url)))
        total = d.get("AllPaintingsCount") if total is None else total
        new = 0
        for p in d.get("Paintings") or []:
            m = re.fullmatch(rf"/en/{re.escape(artist)}/([^/?#]+)", p.get("paintingUrl") or "")
            if not m or m.group(1) in seen or not p.get("image"):
                continue
            seen.add(m.group(1))
            new += 1
            works.append({"slug": m.group(1), "title": (p.get("title") or "").strip(),
                          "year": str(p.get("year") or "").strip() if re.fullmatch(r"\d{3,4}", str(p.get("year") or "").strip()) else "",
                          "artist": (p.get("artistName") or "").strip(), "url": SITE + p["paintingUrl"],
                          "image": p["image"].split("!", 1)[0]})
        if not new or (total and len(works) >= total):
            return works
        page += 1


_STYLE = re.compile(r'href="/en/paintings-by-style/[^"#?]+"[^>]*>\s*([^<]+?)\s*<')


def page_style(html: str) -> str:
    """The artwork page's first style ("Expressionism"), "" when it names none."""
    m = _STYLE.search(html)
    return m.group(1).strip() if m else ""


def style_dir(style: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", style).strip("_") or "Unknown"


def hf_ids(shards: Path = HF_SHARDS) -> set:
    """The artwork ids that came from the 256 x 256 Artificio/WikiArt images (build_wikiart_full_index --hf)."""
    out = set()
    for f in sorted(shards.glob("hf_*.npz")):
        with np.load(f, allow_pickle=False) as z:
            out.update(z["ids"].tolist())
    return out


def merge(rows: list[dict], E: np.ndarray, low_res: set, works: list[dict], embs: np.ndarray, artist: str,
          dup_sim: float) -> tuple[list[dict], np.ndarray, dict]:
    """rows/E: the index; works/embs: the scraped artworks of one artist and their L2-normalised embeddings.
    -> (rows, E, {"added": [...], "upgraded": [...], "skipped": [(slug, reason)]}). Never adds a work twice."""
    rows, E = list(rows), np.asarray(E, np.float32).copy()
    by_slug, by_key = {}, {}
    for i, r in enumerate(rows):
        a, _, t = r["artwork_id"].split("/", 1)[-1].partition("_")
        if a == artist and r.get("source") != "wikidata":  # curated works (add_extra_works.py): by picture only
            by_slug.setdefault(t, i)
            by_key.setdefault(work_key(a, t), i)
            by_key.setdefault(work_key(a, slug(r["title"])), i)
    rep: dict = {"added": [], "upgraded": [], "skipped": []}
    new_rows, new_E = [], []
    for w, e in zip(works, np.asarray(embs, np.float32)):
        i = by_slug.get(w["slug"])
        if i is None:
            i = by_key.get(work_key(artist, w["slug"]), by_key.get(work_key(artist, slug(w["title"]))))
        if i is not None and i >= len(rows):  # a work added earlier in this run
            rep["skipped"].append((w["slug"], f"same work as {new_rows[i - len(rows)]['artwork_id']}"))
            continue
        if i is not None:
            if rows[i]["artwork_id"] in low_res:
                E[i] = e
                rows[i] = {**rows[i], "url": w["url"]}
                low_res = low_res - {rows[i]["artwork_id"]}  # upgraded once
                rep["upgraded"].append(w["slug"])
            else:
                rep["skipped"].append((w["slug"], f"in the index as {rows[i]['artwork_id']}"))
            continue
        best = float((E @ e).max()) if len(E) else -1.0
        if new_E:
            best = max(best, float(np.max(np.stack(new_E) @ e)))
        if best >= dup_sim:
            rep["skipped"].append((w["slug"], f"same picture as an index entry (cosine {best:.3f})"))
            continue
        aid = f"{style_dir(w.get('style', ''))}/{artist}_{w['slug']}"
        row = {"artwork_id": aid, "artist": w["artist"], "title": w["title"] or w["slug"].replace("-", " ").title(),
               "year": w["year"], "style": w.get("style", ""), "url": w["url"], "source": "wikiart",
               "viewer_top": "", "viewer_share": "", "n_votes": ""}
        new_rows.append(row)
        new_E.append(e)
        j = len(rows) + len(new_rows) - 1  # its position once appended: a second page of the same work is skipped
        by_slug[w["slug"]] = j
        by_key.setdefault(work_key(artist, w["slug"]), j)
        by_key.setdefault(work_key(artist, slug(row["title"])), j)
        rep["added"].append(w["slug"])
    if new_rows:
        rows += new_rows
        E = np.concatenate([E, np.stack(new_E)])
    return rows, E, rep


def index_rows(idx) -> list[dict]:
    rows = []
    for i in range(len(idx)):
        r = idx.row(i)
        r.pop("score", None)
        rows.append({k: r.get(k, "") or "" for k in FIELDS})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("artists", nargs="+", help="WikiArt artist slugs, e.g. abraham-manievich")
    ap.add_argument("--index", default=str(icon.INDEX_FILE))
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--delay", type=float, default=2.0, help="seconds between requests (robots.txt may ask more)")
    ap.add_argument("--dup-sim", type=float, default=0.95, help="an image this similar to an index entry is a duplicate")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true", help="report, do not write the index")
    a = ap.parse_args()
    cache, path = Path(a.cache), Path(a.index)
    idx = icon.load_index(path)
    if idx is None:
        sys.exit(f"no readable index at {path}")
    if tuple(idx.fields) != tuple(FIELDS):
        sys.exit(f"{path} has fields {idx.fields}; expected the extended index ({FIELDS})")
    rows, E, low = index_rows(idx), idx.embeddings.astype(np.float32), hf_ids()
    print(f"index: {len(rows):,} artworks ({len(low):,} from 256 x 256 images); robots.txt + {a.delay:g} s delay")
    fetch, enc = None, None
    for artist in a.artists:
        artist = artist.strip().strip("/").rsplit("/", 1)[-1]
        d = cache / artist
        fetch = fetch or Fetcher(a.delay)
        works = artist_works(artist, fetch.get, cache)
        print(f"{artist}: {len(works)} artworks listed on WikiArt")
        for w in works:
            html = cached(d / "pages" / f"{w['slug']}.html", lambda w=w: fetch.get(w["url"])).decode("utf-8", "replace")
            w["style"] = page_style(html)
            cached(d / "img" / f"{w['slug']}.jpg", lambda w=w: fetch.get(w["image"]))
        emb_f = d / "embeddings.npz"
        done = {}
        if emb_f.exists():
            with np.load(emb_f, allow_pickle=False) as z:
                done = dict(zip(z["slugs"].tolist(), z["emb"]))
        todo = [w for w in works if w["slug"] not in done]
        if todo:
            if enc is None:
                from build_wikiart_full_index import Encoder
                from build_wikiart_index import clip_id
                enc = Encoder(clip_id(), a.batch, 8)
            em, ok = enc([str(d / "img" / f"{w['slug']}.jpg") for w in todo])
            for j, k in enumerate(ok):
                done[todo[k]["slug"]] = em[j]
            tmp = emb_f.with_suffix(".tmp.npz")
            np.savez(tmp, slugs=np.array(list(done)), emb=np.stack(list(done.values())))
            tmp.replace(emb_f)
        works = [w for w in works if w["slug"] in done]
        embs = np.stack([done[w["slug"]].astype(np.float32) for w in works])
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        rows, E, rep = merge(rows, E, low, works, embs, artist, a.dup_sim)
        print(f"  {len(rep['added'])} added, {len(rep['upgraded'])} upgraded from 256 x 256, "
              f"{len(rep['skipped'])} already in the index ({fetch.requests} requests this run)")
        for s in rep["added"]:
            print(f"    + {s}")
        for s in rep["upgraded"]:
            print(f"    ^ {s}")
        (d / "merge.json").write_text(json.dumps(rep, indent=1))
    if a.dry_run:
        print("dry run: index not written")
        return
    backup = cache / f"{path.stem}.pre_artists.npz"  # outside app/assets: never packaged
    if not backup.exists():
        shutil.copy2(path, backup)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    tmp = path.with_suffix(".tmp.npz")
    icon.save_index(tmp, E, rows, idx.clip, dt.datetime.now(dt.timezone.utc).date().isoformat(), fields=FIELDS)
    tmp.replace(path)
    src = Counter(r["source"] for r in rows)
    print(f"wrote {path}: {len(rows):,} artworks ({src['artemis']:,} ArtEmis, {src['wikiart']:,} WikiArt only), "
          f"{path.stat().st_size / 1e6:.1f} MB; previous index: {backup.name}")


if __name__ == "__main__":
    main()
