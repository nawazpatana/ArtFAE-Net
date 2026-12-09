"""Every file pinned by the frozen selection files matches its registered SHA-256 at its current place.

experiments/runs/final_selection.txt, experiments/runs/final_selection_v2.txt and results/final_selection_v3.txt
(the pre-registration) record the SHA-256 of the code, checkpoints, logits, manifests and features they used, under
the paths of the time (runs/..., artfae_balance/...). artfae_balance.paths.moved() gives the current place.
Code must match 100% (it is restored byte for byte; run it through scripts/old_layout_view.py). Data files that are
not on this machine (checkpoints, features, the missing Data/artemis_full_v1_20261031/) are skipped; a tracked file
that is missing fails.                                       pytest tests/test_prereg_hashes.py -v   (stdlib only)
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from artfae_balance.paths import moved  # noqa: E402

SELECTIONS = ["experiments/runs/final_selection.txt", "experiments/runs/final_selection_v2.txt",
              "results/final_selection_v3.txt"]
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def pinned(obj, out=None):
    """All (path, sha256) pairs anywhere in a selection file: dicts whose values are SHA-256 hex digests."""
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and HEX64.match(v) and ("/" in k or "." in k):
                out.append((k, v))
            else:
                pinned(v, out)
    elif isinstance(obj, list):
        for v in obj:
            pinned(v, out)
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


TRACKED = set(subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True).stdout.split())


@pytest.mark.parametrize("selection", SELECTIONS)
def test_every_pinned_code_file_matches(selection):
    code = json.loads((ROOT / selection).read_text())["code_sha256"]
    bad = {k: moved(k) for k, h in code.items() if not (ROOT / moved(k)).is_file() or sha(ROOT / moved(k)) != h}
    assert not bad, f"{len(bad)} of {len(code)} pinned code files differ or are missing: {bad}"


@pytest.mark.parametrize("selection", SELECTIONS)
def test_every_other_pinned_file_that_is_here_matches(selection):
    pairs = pinned(json.loads((ROOT / selection).read_text()))
    checked, absent, bad = 0, [], []
    for k, h in pairs:
        p = ROOT / moved(k)
        if not p.is_file():
            assert moved(k) not in TRACKED, f"{k}: tracked but missing"
            absent.append(k)
            continue
        checked += 1
        if sha(p) != h:
            bad.append(k)
    assert not bad, f"{selection}: {len(bad)} of {checked} present files differ: {bad[:10]}"
    print(f"{selection}: {checked} present files match; {len(absent)} not on this machine")
    if not checked:
        pytest.skip("no pinned file on this machine")


def test_prereg_code_tag_has_the_pinned_code():
    """The tag prereg-code (= 45ee5a8, the commit before the 2026-12-09 layout change) holds the same bytes."""
    if subprocess.run(["git", "-C", str(ROOT), "rev-parse", "-q", "--verify", "prereg-code^{commit}"],
                      capture_output=True).returncode:
        pytest.skip("tag prereg-code not fetched")
    for selection in SELECTIONS:
        for k, h in json.loads((ROOT / selection).read_text())["code_sha256"].items():
            blob = subprocess.run(["git", "-C", str(ROOT), "show", f"prereg-code:{k}"], capture_output=True).stdout
            assert hashlib.sha256(blob).hexdigest() == h, k
