#!/usr/bin/env python3
"""Build a view of the repository in its layout before 2026-12-09, to run the archived code unchanged.

The code pinned by the frozen selection files (results/final_selection_v3.txt and the earlier ones) and the rest of
the archived code (experiments/runs/*/code/, experiments/remaining_experiments/) is kept byte-identical to what was
registered, so it still expects runs/, remaining_experiments/, artfae_balance/ and build_balanced_artemis.py at the
repository root. This script makes a folder with that layout:

  * symlinks to the data and results (runs/<run>/, features, data/, results/, ...), so nothing large is copied;
  * the datasets and features moved into data/ (data/raw, data/processed, data/features) also under their old
    names (features_l14/, archive/images/, clean_artemis/, data/artemis_balanced/, ...), from DATA_MOVES;
  * real copies of the code folders (scripts/, runs/*/code/, remaining_experiments/*.py|*.sh), because the scripts
    find the repository root with Path(__file__).resolve().parents[N], and resolve() follows symlinks.

usage:  python scripts/old_layout_view.py /tmp/artfae_old_layout
        cd /tmp/artfae_old_layout && /workspace/.venv/bin/python runs/revision_A/code/verify_untouched.py

Outputs: the data and results are symlinks, so a script that writes an output that already exists (e.g.
remaining_experiments/VERIFICATION.json, runs/revision_B/*.csv) or writes into a symlinked folder (runs/final_eval/,
data/) changes the repository, exactly as running it in the old layout did. A new file in a copied folder (a new
runs/<name>/, a new file next to copied code) stays in the view; copy what you want to keep into experiments/runs/.
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from artfae_balance.paths import DATA_MOVES  # noqa: E402
CODE_SUFFIXES = {".py", ".sh"}


def link(dst: Path, src: Path):
    dst.symlink_to(src, target_is_directory=src.is_dir())


def copy_code_dir(src: Path, dst: Path):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))


def mixed_dir(src: Path, dst: Path, copy):
    """dst is a real folder: copy(child) children are copied, the rest are symlinks."""
    dst.mkdir()
    for child in sorted(src.iterdir()):
        if child.name == "__pycache__":
            continue
        if copy(child):
            (copy_code_dir if child.is_dir() else shutil.copy2)(child, dst / child.name)
        else:
            link(dst / child.name, child)


def build(view: Path):
    runs = ROOT / "experiments/runs"
    view.mkdir(parents=True)
    skip = {".git", "experiments", "scripts", "artfae_demo"}
    for entry in sorted(ROOT.iterdir()):
        if entry.name not in skip:
            link(view / entry.name, entry)
    # code at the root as it was
    link(view / "artfae_balance", ROOT / "src/artfae_balance")
    link(view / "build_balanced_artemis.py", ROOT / "scripts/build_balanced_artemis.py")
    mixed_dir(ROOT / "scripts", view / "scripts", lambda c: c.suffix in CODE_SUFFIXES or c.is_dir())
    mixed_dir(ROOT / "experiments/remaining_experiments", view / "remaining_experiments",
              lambda c: c.is_file() and c.suffix in CODE_SUFFIXES)
    # runs/: every run, with real copies of the code folders
    (view / "runs").mkdir()
    for run in sorted(runs.iterdir()):
        if run.is_dir() and (run / "code").is_dir():
            mixed_dir(run, view / "runs" / run.name, lambda c: c.name == "code")
        else:
            link(view / "runs" / run.name, run)
    # what moved out of runs/
    for name in ("final_eval_v3", "final_eval_v3_posthoc", "final_eval_v2", "final_selection_v3.txt"):
        link(view / "runs" / name, ROOT / "results" / name)
    for draft in sorted((ROOT / "docs/archive").glob("final_selection_v3_DRAFT*.txt")):
        link(view / "runs" / draft.name, draft)
    # datasets and features under their names before the data layout change (features_l14/, archive/images/,
    # clean_artemis/, data/artemis_balanced/, ...), next to the new data/raw, data/processed, data/features
    for old, new in DATA_MOVES:
        if (ROOT / new).exists():
            real_dir(view, Path(old).parent)
            link(view / old, ROOT / new)


def real_dir(view: Path, rel: Path):
    """Make view/rel a real folder; a symlinked folder on the way becomes a folder of symlinks to its children."""
    cur = view
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            target = cur.resolve()
            cur.unlink()
            mixed_dir(target, cur, lambda c: False)
        elif not cur.exists():
            cur.mkdir()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("view", type=Path, help="folder to create (must not exist; outside the repository)")
    view = ap.parse_args().view.resolve()
    if view.exists():
        sys.exit(f"{view} exists")
    if view == ROOT or ROOT in view.parents:
        sys.exit("build the view outside the repository")
    build(view)
    print(f"old-layout view at {view}; run archived code from there, e.g.\n"
          f"  cd {view} && python runs/revision_A/code/verify_untouched.py")


if __name__ == "__main__":
    main()
