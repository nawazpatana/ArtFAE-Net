"""Build app/assets/wikiart_index.npz: L2-normalised CLIP ViT-L/14@336 image embeddings of the ArtEmis (WikiArt)
artworks plus their metadata, for the iconological reading's artwork identification (app/iconography.py).

The embeddings are the projected global CLIP embeddings the app already computes for every image
(inference.encode -> "g"), so an upload is compared with the index by a single dot product.

Sources, per split (train, val, test of data/processed/artemis_balanced):
  data/features/clip-vit-l14-336/artemis_balanced/<split>/global.npy   reused when present (row i = row i of the split manifest), no CLIP run
  the manifest's image_path column  encoded with CLIP only for splits without features (needs torch + the cached
                                    checkpoint; same load_image as artfae_balance.extract_features_backbone)
Rows are de-duplicated by ArtEmis artwork ID (the balanced train split repeats artworks).

The output is gitignored (about 75 MB); build it locally:
    /workspace/.venv/bin/python scripts/build_wikiart_index.py
    /workspace/.venv/bin/python scripts/build_wikiart_index.py --calibrate   # also print the NN similarity table

File format: iconography.save_index (float16 embeddings, the metadata as JSON lines with offsets, the CLIP
model@revision string the app checks, the build date).
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT), str(ROOT / "src")]
import core  # noqa: E402  (torch-free)
import ui  # noqa: E402  (ui.artwork_parts: the slug rules the gallery uses)
import iconography as icon  # noqa: E402  (save_index: the file format the app reads)
from artfae_balance.paths import moved  # noqa: E402  (data layout of 2026-12-09)

SPLITS = ("train", "val", "test")
OUT = core.ASSETS / "wikiart_index.npz"


def clip_id() -> str:
    """The CLIP model@revision the app uses (recorded with the text embeddings; avoids importing torch)."""
    return str(np.load(core.ASSETS / "text_embeddings.npz")["clip"])


def encode_images(paths, clip: str, batch: int = 64) -> np.ndarray:
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    from artfae_balance.extract_features import load_image
    model, rev = clip.split("@")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = CLIPVisionModelWithProjection.from_pretrained(model, revision=rev, use_safetensors=False).to(dev).eval()
    proc = CLIPImageProcessor.from_pretrained(model, revision=rev)
    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch):
            px = proc(images=[load_image(p) for p in paths[s:s + batch]], return_tensors="pt")["pixel_values"]
            g = m(pixel_values=px.to(dev)).image_embeds
            out.append((g / g.norm(dim=-1, keepdim=True)).float().cpu().numpy())
            print(f"  encoded {min(s + batch, len(paths)):,}/{len(paths):,}", flush=True)
    return np.concatenate(out)


def metadata(df: pd.DataFrame) -> pd.DataFrame:
    titles, artists = core.display_titles(), core.display_artists()
    rows = []
    for aid, style, painting in zip(df["artwork_id"], df["art_style"], df["painting"]):
        a_slug, _, t_slug = painting.partition("_")
        artist, title, year = ui.artwork_parts(a_slug.replace("-", " "), t_slug.replace("-", " "), "")
        rows.append((aid, artists.get(a_slug, artist), titles.get(aid, title), year, style.replace("_", " ")))
    return pd.DataFrame(rows, columns=["artwork_id", "artist", "title", "year", "style"])


def nn_similarity(E: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Each row's highest cosine similarity to any other row."""
    E32 = E.astype(np.float32)
    best = np.empty(len(E32), np.float32)
    for s in range(0, len(E32), chunk):
        S = E32[s:s + chunk] @ E32.T
        S[np.arange(len(S)), np.arange(s, s + len(S))] = -1  # not itself
        best[s:s + chunk] = S.max(1)
    return best


def calibration_report(E: np.ndarray, ids) -> None:
    nn = nn_similarity(E)
    qs = [0, 1, 5, 25, 50, 75, 90, 95, 99, 99.5, 99.9, 100]
    print(f"\nnearest-neighbour cosine similarity between different index entries (n={len(nn):,})")
    for q, v in zip(qs, np.percentile(nn, qs)):
        print(f"  p{q:<5} {v:.4f}")
    for t in (0.85, 0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99):
        print(f"  share with a different artwork >= {t:.2f}: {np.mean(nn >= t) * 100:6.2f}%  ({int((nn >= t).sum()):,})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=str(ROOT / moved("features_l14")))
    ap.add_argument("--manifests", default=str(ROOT / moved("data/artemis_balanced")))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--calibrate", action="store_true", help="print the nearest-neighbour similarity distribution")
    a = ap.parse_args()

    clip = clip_id()
    frames, embs = [], []
    for split in SPLITS:
        man = Path(a.manifests) / f"{split}.csv"
        if not man.exists():
            print(f"{split}: no manifest {man}, skipped")
            continue
        df = pd.read_csv(man, usecols=["artwork_id", "art_style", "painting", "image_path"])
        feat = Path(a.features) / split / "global.npy"
        if feat.exists():
            G = np.load(feat, mmap_mode="r")
            if len(G) != len(df):
                sys.exit(f"{feat}: {len(G)} rows but {man} has {len(df)}")
            print(f"{split}: {len(df):,} rows, reusing {feat}")
        else:
            print(f"{split}: no {feat}; encoding {len(df):,} images with {clip}")
            G = encode_images([str(ROOT / moved(p)) for p in df["image_path"]], clip)
        keep = ~df["artwork_id"].duplicated().to_numpy()
        frames.append(df[keep]); embs.append(np.asarray(G[keep], np.float32))
    if not frames:
        sys.exit("no split found")
    df = pd.concat(frames, ignore_index=True)
    E = np.concatenate(embs)
    keep = ~df["artwork_id"].duplicated().to_numpy()  # an artwork in two splits: keep the first
    df, E = df[keep].reset_index(drop=True), E[keep]
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    meta = metadata(df)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    icon.save_index(a.out, E, meta.to_dict("records"), clip, dt.datetime.now(dt.timezone.utc).date().isoformat())
    print(f"wrote {a.out}: {len(df):,} artworks, {Path(a.out).stat().st_size / 1e6:.1f} MB")
    if a.calibrate:
        calibration_report(E.astype(np.float16), meta["artwork_id"].tolist())


if __name__ == "__main__":
    main()
