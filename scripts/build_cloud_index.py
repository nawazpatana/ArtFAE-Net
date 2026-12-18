"""Build the compact artwork index for Streamlit Cloud (from the extended index of
scripts/build_wikiart_full_index.py, its fields are kept as they are): the L2-normalised CLIP ViT-L/14@336 image embeddings
of app/assets/wikiart_index.npz (float16, no images) plus, per artwork, its ArtEmis ID, artist, title, year,
style and WikiArt URL.

    /workspace/.venv/bin/python scripts/build_cloud_index.py            # -> app/assets/wikiart_index_cloud.npz
    /workspace/.venv/bin/python scripts/build_cloud_index.py --check    # rebuild in memory, compare with the pin

The output is gitignored. It is published in the public Hugging Face dataset named in iconography.CLOUD_INDEX and
pinned there by commit and SHA-256; the app downloads it at startup (cloud_live; full mode when the local index is
missing). The file is deterministic (fixed zip timestamps, fixed member order), so a rebuild from the same local
index gives the same bytes and the same SHA-256.

File format: iconography.save_index with fields=CLOUD_FIELDS (the field names are stored in the file).
"""
import argparse
import hashlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app")]
import core  # noqa: E402  (torch-free)
import iconography as icon  # noqa: E402

OUT = core.ASSETS / "wikiart_index_cloud.npz"


def default_src() -> Path:
    """The published Cloud copy is built from the 49,011-work index: its backup once the extended index replaced it."""
    return icon.INDEX_49K_FILE if icon.INDEX_49K_FILE.exists() else icon.INDEX_FILE


def build(src=None) -> bytes:
    src = src or default_src()
    idx = icon.load_index(src)
    if idx is None:
        raise SystemExit(f"no readable index at {src} (scripts/build_wikiart_index.py builds it)")
    fields = idx.fields if "url" in idx.fields else icon.CLOUD_FIELDS  # the extended index: all its fields
    rows = []
    for i in range(len(idx)):
        r = idx.row(i)
        rows.append({**r, "url": r.get("url") or icon.wikiart_url(r["artwork_id"])[0]})
    buf = io.BytesIO()
    icon.save_index(buf, idx.embeddings, rows, idx.clip, built=idx.built, fields=fields)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="compare a rebuild with iconography.CLOUD_INDEX['sha256']")
    ap.add_argument("--src", type=Path, default=None, help="index to copy (default: the 49k file, see default_src)")
    a = ap.parse_args()
    data = build(a.src)
    sha = hashlib.sha256(data).hexdigest()
    if a.check:
        want = icon.CLOUD_INDEX["sha256"]
        print(f"rebuild {sha}\npinned  {want}\n{'MATCH' if sha == want else 'DIFFERENT'}")
        raise SystemExit(0 if sha == want else 1)
    a.out.write_bytes(data)
    print(f"{a.out}: {len(data):,} bytes, sha256 {sha}")


if __name__ == "__main__":
    main()
