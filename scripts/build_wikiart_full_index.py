"""Build the extended artwork index: every WikiArt image we can embed, not only the 49,011 ArtEmis artworks of the
balanced splits. Same encoder (CLIP ViT-L/14@336, the projected global embedding inference.encode computes for an
upload), same file format (iconography.save_index, float16), with more fields per artwork:

  artwork_id, artist, title, year, style, url   as before (url: the WikiArt page; exact for the local files)
  source          "artemis" (in the ArtEmis release: has viewer votes) or "wikiart" (WikiArt only: no votes)
  viewer_top, viewer_share, n_votes   the ArtEmis annotators' most chosen emotion, its share and the number of
                  annotations ("" for WikiArt-only works)

Sources, in this order (an artwork already taken is skipped):
  1. the existing index (app/assets/wikiart_index.npz, 49,011 ArtEmis works): embeddings reused, not recomputed
  2. the local WikiArt image set (--wikiart, default /workspace/wikiart_full/wikiart: 81,446 files
     "<Style>/<artist-slug>_<title-slug>.jpg", the public WikiArt dataset ArtEmis was built on; full resolution)
  3. optional (--hf): the public Hugging Face dataset Artificio/WikiArt (103,250 images at 256 x 256 with title,
     artist and date; pinned revision), for works not in 1-2: matched by artist and title, and also dropped when
     its embedding is >= --dup-sim to an entry already taken (the same picture in another size)

Resumable: every batch of --shard images is written to --cache as one .npz (ids + float16 embeddings); a rerun
skips the shards on disk. The GPU encodes in batches of --batch; images are decoded by --workers threads.

    /workspace/.venv/bin/python scripts/build_wikiart_full_index.py --hf          # all three sources
    /workspace/.venv/bin/python scripts/build_wikiart_full_index.py --check 20    # re-encode 20 reused entries

The output (default app/assets/wikiart_index.npz) is gitignored; the previous file is kept as *.artemis49k.npz.
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import io
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
import core  # noqa: E402  (torch-free)
import ui  # noqa: E402  (ui.artwork_parts: the slug rules the gallery uses)
import iconography as icon  # noqa: E402  (save_index: the file format the app reads)
from build_wikiart_index import clip_id  # noqa: E402

WIKIART = Path("/workspace/wikiart_full/wikiart")
ARTEMIS_CSV = ROOT / "data/raw/artemis/artemis_dataset_release_v0.csv"
CACHE = ROOT / "data/features/wikiart_index_ext"
HF_REPO, HF_REV = "Artificio/WikiArt", "b9190341f1939b12ce99c0b3120590e9d24033dc"
FIELDS = icon.FULL_FIELDS


def slug(s: str) -> str:
    """WikiArt-style slug: lower case, accents removed, every run of other characters one '-'."""
    return re.sub(r"[^a-z0-9]+", "-", icon._plain(s or "")).strip("-")


def work_key(artist_slug: str, title_slug: str) -> str:
    """Artist + title, without a trailing year or "(n)" (the same work under two file names)."""
    t = re.sub(r"(-\d{4})?(\(\d+\))?$", "", title_slug)
    return f"{artist_slug}_{t}"


# ---------------------------------------------------------------------------------------------- encoding
class Encoder:
    def __init__(self, clip: str, batch: int, workers: int):
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        model, rev = clip.split("@")
        self.torch, self.batch = torch, batch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = CLIPVisionModelWithProjection.from_pretrained(model, revision=rev, use_safetensors=False)
        self.m = self.m.to(self.dev).eval()
        self.proc = CLIPImageProcessor.from_pretrained(model, revision=rev)
        self.pool = cf.ThreadPoolExecutor(workers)
        print(f"CLIP {clip} on {self.dev}", flush=True)

    def _prep(self, src):
        from artfae_balance.extract_features import load_image  # the loader the existing index used
        try:
            img = load_image(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
            return self.proc(images=img, return_tensors="np")["pixel_values"][0]
        except Exception as e:  # noqa: BLE001  a broken file: skipped, reported
            print(f"  skipped an unreadable image ({type(e).__name__})", flush=True)
            return None

    def __call__(self, sources) -> tuple[np.ndarray, list]:
        """-> (L2-normalised float16 embeddings of the readable images, their positions in `sources`)."""
        px = list(self.pool.map(self._prep, sources))
        ok = [i for i, p in enumerate(px) if p is not None]
        out = []
        with self.torch.no_grad(), self.torch.autocast(self.dev, enabled=False):
            for s in range(0, len(ok), self.batch):
                x = self.torch.from_numpy(np.stack([px[i] for i in ok[s:s + self.batch]])).to(self.dev)
                g = self.m(pixel_values=x).image_embeds.float()
                out.append((g / g.norm(dim=-1, keepdim=True)).cpu().numpy())
        E = np.concatenate(out) if out else np.zeros((0, 768), np.float32)
        return E.astype(np.float16), ok


def encode_sharded(name: str, items: list, load, enc_factory, cache: Path, shard: int) -> dict:
    """items: [(id, ...)] in a fixed order; load(item) -> path or bytes. Shards cache/<name>_<k>.npz; returns
    {id: float16 embedding} for every readable item, resuming from the shards on disk."""
    cache.mkdir(parents=True, exist_ok=True)
    out, enc = {}, None
    n = (len(items) + shard - 1) // shard
    for k in range(n):
        f = cache / f"{name}_{k:05d}.npz"
        part = items[k * shard:(k + 1) * shard]
        if not f.exists():
            enc = enc or enc_factory()
            E, ok = enc([load(it) for it in part])
            ids = np.array([part[i][0] for i in ok])
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, ids=ids, emb=E)
            tmp.replace(f)  # a shard exists only when complete
            print(f"  {name}: shard {k + 1}/{n} encoded ({min((k + 1) * shard, len(items)):,}/{len(items):,})",
                  flush=True)
        with np.load(f, allow_pickle=False) as z:
            out.update(zip(z["ids"].tolist(), z["emb"]))
    return out


# ---------------------------------------------------------------------------------------------- metadata
def artemis_votes(path: Path) -> dict:
    """ArtEmis artwork ID ("<Style>/<painting>") -> (top emotion, its share, number of annotations)."""
    df = pd.read_csv(path, usecols=["art_style", "painting", "emotion"])
    counts: dict = defaultdict(Counter)
    for style, painting, emotion in zip(df["art_style"], df["painting"], df["emotion"]):
        counts[f"{style}/{painting}"][emotion.replace(" ", "_")] += 1
    out = {}
    for aid, c in counts.items():
        n = sum(c.values())
        top, k = sorted(c.items(), key=lambda x: (-x[1], x[0]))[0]
        out[aid] = (top, f"{k / n:.3f}", str(n))
    return out


def local_row(aid: str, titles: dict, artists: dict) -> dict:
    style, _, painting = aid.partition("/")
    a_slug, _, t_slug = painting.partition("_")
    artist, title, year = ui.artwork_parts(a_slug.replace("-", " "), t_slug.replace("-", " "), "")
    return {"artwork_id": aid, "artist": artists.get(a_slug, artist), "title": titles.get(aid, title), "year": year,
            "style": style.replace("_", " "), "url": icon.wikiart_url(aid)[0]}


def with_votes(row: dict, votes: dict) -> dict:
    v = votes.get(row["artwork_id"])
    return {**row, "source": "artemis" if v else "wikiart", "viewer_top": v[0] if v else "",
            "viewer_share": v[1] if v else "", "n_votes": v[2] if v else ""}


def hf_rows(cache: Path):
    """The Artificio/WikiArt rows (pinned revision): yields (position, title, artist, date, style, image bytes)."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download(HF_REPO, repo_type="dataset", revision=HF_REV, allow_patterns=["data/*.parquet"],
                               cache_dir=str(cache / "hf")))
    pos = 0
    for f in sorted((d / "data").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=2048, columns=["title", "artist", "date", "style", "image"]):
            for r in b.to_pylist():
                yield pos, r["title"] or "", r["artist"] or "", r["date"] or "", r["style"] or "", \
                    (r["image"] or {}).get("bytes")
                pos += 1


def year_of(date: str) -> str:
    m = re.search(r"\d{4}", str(date or ""))
    return m.group(0) if m else ""


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wikiart", default=str(WIKIART))
    ap.add_argument("--hf", action="store_true", help=f"also add {HF_REPO} works not in the local set")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default=str(icon.INDEX_FILE))
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--shard", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dup-sim", type=float, default=0.93, help="an HF image this similar to a taken one is a duplicate")
    ap.add_argument("--check", type=int, default=0, help="re-encode this many reused entries and compare")
    a = ap.parse_args()
    clip, cache = clip_id(), Path(a.cache)
    enc_holder: dict = {}

    def enc():
        if "e" not in enc_holder:
            enc_holder["e"] = Encoder(clip, a.batch, a.workers)
        return enc_holder["e"]

    titles, artists = core.display_titles(), core.display_artists()
    votes = artemis_votes(ARTEMIS_CSV)
    print(f"ArtEmis release: {len(votes):,} artworks with votes")

    # 1. the existing index: embeddings reused
    old_path = Path(a.out)
    keep = old_path.with_suffix(".artemis49k.npz")
    if old_path.exists() and not keep.exists():
        shutil.copy2(old_path, keep)
    old = icon.load_index(keep if keep.exists() else old_path, clip)
    emb: dict = {}
    rows: dict = {}
    if old is not None:
        for i in range(len(old)):
            aid = old.row(i)["artwork_id"]
            emb[aid] = old.embeddings[i]
            rows[aid] = local_row(aid, titles, artists)
        print(f"1. existing index: {len(emb):,} artworks reused")

    # 2. the local WikiArt files
    files = sorted(Path(a.wikiart).rglob("*.jpg"))
    by_id = {f"{f.parent.name}/{f.stem}": f for f in files}
    todo = [(aid, by_id[aid]) for aid in sorted(by_id) if aid not in emb]
    print(f"2. local WikiArt: {len(by_id):,} files, {len(todo):,} to encode")
    new = encode_sharded("local", todo, lambda it: str(it[1]), enc, cache, a.shard)
    for aid in sorted(new):
        emb[aid], rows[aid] = new[aid], local_row(aid, titles, artists)
    if a.check:
        sample = sorted(aid for aid in by_id if old is not None and aid in rows and aid not in new)[::997][:a.check]
        E, ok = enc()([str(by_id[aid]) for aid in sample])
        sims = [float(E[j].astype(np.float32) @ emb[sample[i]].astype(np.float32)) for j, i in enumerate(ok)]
        print(f"   check: {len(sims)} reused embeddings re-encoded, cosine min {min(sims):.4f} mean {np.mean(sims):.4f}")

    # 3. Artificio/WikiArt, works not taken yet
    if a.hf:
        taken = {work_key(*aid.split("/", 1)[1].partition("_")[::2]) for aid in rows}
        cand, meta = [], {}
        for pos, title, artist, date, style, img in hf_rows(cache):
            a_slug, t_slug = slug(artist), slug(title)
            if not (a_slug and t_slug and img) or work_key(a_slug, t_slug) in taken:
                continue
            y = year_of(date)
            aid = f"{re.sub(r'[^A-Za-z0-9]+', '_', style).strip('_') or 'Unknown'}/{a_slug}_{t_slug}" \
                  + (f"-{y}" if y and not t_slug.endswith(y) else "")
            if aid in rows or aid in meta:
                continue
            taken.add(work_key(a_slug, t_slug))
            cand.append((aid, pos))
            meta[aid] = {"artwork_id": aid, "artist": artist, "title": title, "year": y, "style": style,
                         "url": f"https://www.wikiart.org/en/{aid.split('/', 1)[1].replace('_', '/', 1)}"}
        print(f"3. {HF_REPO}: {len(cand):,} works not in 1-2 by artist and title")
        images = {}

        def load_hf(it):
            if not images:  # the images are read once, in one pass over the parquet files
                want = {p for _, p in cand}
                for pos, *_, img in hf_rows(cache):
                    if pos in want:
                        images[pos] = img
            return images[it[1]]
        hf = encode_sharded("hf", cand, load_hf, enc, cache, a.shard)
        ids = list(emb)
        E = np.stack([emb[i] for i in ids]).astype(np.float32)
        dup = 0
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        Et = torch.from_numpy(E).to(dev)
        for aid in sorted(hf):
            q = torch.from_numpy(hf[aid].astype(np.float32)).to(dev)
            if float((Et @ q).max()) >= a.dup_sim:
                dup += 1
                continue
            emb[aid], rows[aid] = hf[aid], meta[aid]
        print(f"   {len(hf) - dup:,} added, {dup:,} dropped as the same picture (cosine >= {a.dup_sim})")

    ids = sorted(rows)
    E = np.stack([emb[i] for i in ids]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    out_rows = [with_votes(rows[i], votes) for i in ids]
    icon.save_index(a.out, E, out_rows, clip, dt.datetime.now(dt.timezone.utc).date().isoformat(), fields=FIELDS)
    src = Counter(r["source"] for r in out_rows)
    print(f"wrote {a.out}: {len(ids):,} artworks ({src['artemis']:,} in ArtEmis with votes, {src['wikiart']:,} "
          f"WikiArt only), {Path(a.out).stat().st_size / 1e6:.1f} MB")
    (cache / "last_build.json").write_text(json.dumps({"n": len(ids), **src, "bytes": Path(a.out).stat().st_size,
                                                       "hf": a.hf, "hf_revision": HF_REV if a.hf else None}))


if __name__ == "__main__":
    main()
