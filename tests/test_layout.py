"""The 2026-12-09 repository layout: old paths resolve to the new ones, the pre-registered selection file is
unchanged, and data stays out of git.   pytest tests/test_layout.py -v   (stdlib only)
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from artfae_balance.paths import DATA_MOVES, moved, registry_key  # noqa: E402

SELECTION = ROOT / "results/final_selection_v3.txt"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


@pytest.mark.parametrize("old,new", [
    ("runs/final_eval_v3/per_seed.csv", "results/final_eval_v3/per_seed.csv"),
    ("runs/final_eval_v3_posthoc/posthoc_per_seed.csv", "results/final_eval_v3_posthoc/posthoc_per_seed.csv"),
    ("runs/final_eval_v2/bootstrap.json", "results/final_eval_v2/bootstrap.json"),
    ("runs/final_selection_v3.txt", "results/final_selection_v3.txt"),
    ("runs/final_selection_v3_DRAFT2.txt", "docs/archive/final_selection_v3_DRAFT2.txt"),
    ("runs/final_eval/analysis", "experiments/runs/final_eval/analysis"),
    ("runs/revision_B/step1/R1_s42/best.pt", "experiments/runs/revision_B/step1/R1_s42/best.pt"),
    ("runs", "experiments/runs"),
    ("remaining_experiments/protocol.json", "experiments/remaining_experiments/protocol.json"),
    ("features_l14_fresh_holdout/global.npy", "data/features/clip-vit-l14-336/fresh_holdout/global.npy"),
    ("features_l14/train/attributes.npy", "data/features/clip-vit-l14-336/artemis_balanced/train/attributes.npy"),
    ("features/val/global.npy", "data/features/clip-vit-b32/artemis_balanced/val/global.npy"),
    ("features_paper14k/train", "data/features/clip-vit-b32/paper14k/train"),
    ("results/features_clip_v1_20261022/metadata.json", "data/features/clip-vit-b32/v1_20261022/metadata.json"),
    ("archive/images/a.jpg", "data/raw/wikiart/images/a.jpg"),
    ("clean_artemis/images/a.jpg", "data/processed/clean_artemis/images/a.jpg"),
    ("artemis_official_data/official_data/artemis_dataset_release_v0.csv", "data/raw/artemis/artemis_dataset_release_v0.csv"),
    ("data/artemis_balanced/val.csv", "data/processed/artemis_balanced/val.csv"),
    ("data/artemis_balanced_30k/val.csv", "data/processed/artemis_balanced_30k/val.csv"),
    ("data/artworks_20k.csv", "data/processed/artworks_20k.csv"),
    ("data/manifests/v1_20261031/quarantine_manifest.csv", "data/manifests/v1_20261031/quarantine_manifest.csv"),
    ("docs/archive/CONTINUATION_20261022.md", "docs/archive/CONTINUATION_20261022.md"),  # not the old archive/
    ("/workspace/wikiart_full/wikiart/a.jpg", "/workspace/wikiart_full/wikiart/a.jpg"),  # outside the repo
    ("runsX/a", "runsX/a"),                                              # only whole path components
    ("artfae_balance/train.py", "src/artfae_balance/train.py"),
    ("build_balanced_artemis.py", "scripts/build_balanced_artemis.py"),
])
def test_moved_and_registry_key_are_inverse(old, new):
    assert moved(old) == new and registry_key(new) == old
    assert moved(new) == new  # idempotent: a current path is left alone


def test_pre_registered_selection_is_byte_identical():
    """Its hash is recorded in results.json and preservation_before.json (and the paper's checksums)."""
    h = sha(SELECTION)
    assert json.loads((ROOT / "results/final_eval_v3/results.json").read_text())["selection_sha256"] == h
    pres = (ROOT / "experiments/remaining_experiments/preservation_before.json").read_text()
    assert h in pres


def test_every_path_in_the_selection_resolves():
    """Every registered file matches its hash at its new place; the checkpoints themselves stay out of git."""
    sel = json.loads(SELECTION.read_text())
    tracked = set(git("ls-files").stdout.split())
    checked = 0
    for key, h in sel["checkpoint_sha256"].items():
        p = ROOT / moved(key)
        if key.endswith(".pt"):
            assert moved(key) not in tracked, f"{key}: checkpoints stay out of git"
        if p.exists():
            assert sha(p) == h, key
            checked += 1
    for runs in (m["runs"] for m in sel["models"].values()):
        for r in runs:
            assert moved(r).startswith("experiments/runs/"), r
    assert moved(sel["HOLDOUT"]["output_dir"]) == "results/final_eval_v3" and (ROOT / "results/final_eval_v3").is_dir()
    if not checked:
        pytest.skip("the local checkpoints are not on this machine")


def test_old_top_level_paths_are_gone_and_data_stays_ignored():
    tracked = git("ls-files").stdout.split()
    for old in ("runs/", "remaining_experiments/", "artfae_balance/", "artfae_demo/", "build_balanced_artemis.py"):
        assert not any(f.startswith(old) for f in tracked), old
    for f in ("experiments/runs/revision_B/fresh_holdout/holdout.csv",
              "experiments/runs/revision_B/fresh_holdout/holdout_candidates.csv",
              "data/processed/artemis_balanced/train.csv", "data/raw/wikiart/images/x.jpg", "data/raw/ArtEmis-20k.zip",
              "data/features/clip-vit-b32/artemis_balanced/val/global.npy", "results/clip_b32_full/x",
              "artfae_demo/app/core.py",
              "experiments/runs/revision_B/step1/R1_s42/best.pt"):
        assert git("check-ignore", "-q", f).returncode == 0, f"{f} must be ignored"
    for f in ("data/README.md", "data/raw/README.md", "data/processed/README.md", "data/features/README.md",
              "data/manifests/v1_20261031/quarantine_manifest.csv", "results/README.md", "results/final_selection_v3.txt"):
        assert git("check-ignore", "-q", f).returncode == 1, f"{f} must not be ignored"


LOCAL_DATA = pytest.mark.skipif(not (ROOT / "data/processed").is_dir(), reason="the datasets are not on this machine")


@LOCAL_DATA
def test_datasets_and_features_are_in_data():
    """Data layout of 2026-12-09: raw downloads, processed tables, features by CLIP model; nothing at the old places."""
    for old, new in DATA_MOVES:
        assert (ROOT / new).exists(), new
        assert not (ROOT / old).exists() and not (ROOT / old).is_symlink(), f"{old} is back"
    for gone in ("features", "features_l14", "features_l14_fresh_holdout", "features_paper14k", "archive",
                 "clean_artemis", "artemis_official_data", "uploads"):
        assert not (ROOT / gone).exists(), gone
    assert (ROOT / "data/processed/clean_artemis/images").resolve() == (ROOT / "data/raw/wikiart/images").resolve()
    # links into the moved folders were re-pointed (revision_B's crop336 copy shares the L/14 global and patch arrays)
    crop = ROOT / "experiments/runs/revision_B/features_l14_crop336"
    for link in sorted(crop.glob("*/*.npy")):
        assert link.exists(), f"{link} dangles"
    for s in ("train", "val"):
        for a in ("global", "patches"):
            assert (crop / s / f"{a}.npy").resolve() == (ROOT / moved(f"features_l14/{s}/{a}.npy")).resolve()


@LOCAL_DATA
def test_manifest_image_paths_resolve_through_moved():
    """The manifests keep their image paths (they are hashed); moved() finds the images."""
    import csv
    for split in ("train", "val", "test"):
        with open(ROOT / moved(f"data/artemis_balanced/{split}.csv"), newline="") as fh:
            rows = csv.DictReader(fh)
            for i, row in zip(range(25), rows):
                assert row["image_path"].startswith("clean_artemis/images/")
                assert (ROOT / moved(row["image_path"])).is_file(), row["image_path"]


@LOCAL_DATA
def test_old_layout_view_shows_the_old_data_names(tmp_path):
    """Pinned code runs unchanged in the view: every old data name points at the same file as the new one."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("old_layout_view", ROOT / "scripts/old_layout_view.py")
    olv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(olv)
    view = tmp_path / "view"
    olv.build(view)
    for old, new in DATA_MOVES:
        assert (view / old).resolve() == (ROOT / new).resolve(), old
    import csv
    with open(ROOT / "data/processed/artemis_balanced/val.csv", newline="") as fh:
        first_image = next(csv.DictReader(fh))["image_path"]  # clean_artemis/images/<file>.jpg
    for rel in ("data/manifests", "data/processed", "results/final_eval_v3/per_seed.csv", first_image):
        assert (view / rel).is_file() or (view / rel).is_dir(), rel
    # the archived code finds the view as its repository root
    common = (view / "runs/revision_B/code/common.py").read_text()
    assert "parents[3]" in common and not (view / "runs/revision_B/code").is_symlink()
