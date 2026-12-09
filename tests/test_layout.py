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
from artfae_balance.paths import moved, registry_key  # noqa: E402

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
    ("features_l14_fresh_holdout", "features_l14_fresh_holdout"),        # not moved
    ("data/artemis_balanced/val.csv", "data/artemis_balanced/val.csv"),  # not moved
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
              "data/artemis_balanced/train.csv", "results/clip_b32_full/x", "artfae_demo/app/core.py",
              "experiments/runs/revision_B/step1/R1_s42/best.pt"):
        assert git("check-ignore", "-q", f).returncode == 0, f"{f} must be ignored"
    for f in ("data/README.md", "results/README.md", "results/final_selection_v3.txt"):
        assert git("check-ignore", "-q", f).returncode == 1, f"{f} must not be ignored"
