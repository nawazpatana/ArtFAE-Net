"""Score images against artwork indexes exactly as the app does for an upload (inference.encode -> "g", then
iconography.match with the app's threshold and margin), and print the top matches per index.

    /workspace/.venv/bin/python scripts/index_match_report.py IMAGE [IMAGE ...] \
        [--index app/assets/wikiart_index.npz] [--index app/assets/wikiart_index.artemis49k.npz]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT), str(ROOT / "src")]
import iconography as icon  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--index", action="append", default=None)
    ap.add_argument("-k", type=int, default=3)
    a = ap.parse_args()
    from PIL import Image, ImageOps
    import inference as inf
    eng = inf.load_engine(vision_only=True)
    indexes = [(p, icon.load_index(p)) for p in (a.index or [str(icon.INDEX_FILE)])]
    for img_path in a.images:
        with Image.open(img_path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        g = inf.encode(eng, img)["g"][0].cpu().numpy()
        print(f"\n{img_path}")
        for p, idx in indexes:
            if idx is None:
                print(f"  {p}: not readable")
                continue
            m = icon.match(idx, g, icon.DEFAULT_THRESHOLD, icon.DEFAULT_MARGIN, k=a.k)
            verdict = "identified" if m["recognised"] else f"not identified ({m['reason']})"
            print(f"  {Path(p).name} ({len(idx):,} works): best {m['score']:.4f}, gap {m['gap']:.4f} -> {verdict}")
            if m.get("artist_guess"):
                g = m["artist_guess"]
                print(f"    artist guess: probably by {g['artist']} ({g['n']} of the top {g['of']} at >= {icon.ARTIST_MIN})")
            for n in m["neighbours"]:
                print(f"    {n['score']:.4f}  {n['artist']} - {n['title']} ({n.get('year', '')})"
                      f"  [{n.get('source', 'artemis?')}]  {n['artwork_id']}")


if __name__ == "__main__":
    main()
