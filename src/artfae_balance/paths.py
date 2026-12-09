"""Where files moved in the 2026-12-09 repository layout change.

Records written before it keep the old paths. The pre-registered results/final_selection_v3.txt in particular is
left byte-identical (its SHA-256 is recorded in results/final_eval_v3/results.json, in
experiments/remaining_experiments/preservation_before.json and in the paper's checksums), so its "runs" lists and
"checkpoint_sha256" keys still read "runs/...". Code that reads such a record resolves its paths with moved(), and
looks up its keys with registry_key().
"""
from pathlib import PurePosixPath

# old repository-relative path (prefix) -> new; the first match wins, so the longer prefixes come first
MOVES = (
    ("runs/final_eval_v3_posthoc", "results/final_eval_v3_posthoc"),
    ("runs/final_eval_v3", "results/final_eval_v3"),
    ("runs/final_eval_v2", "results/final_eval_v2"),
    ("runs/final_selection_v3.txt", "results/final_selection_v3.txt"),
    ("runs/final_selection_v3_DRAFT.txt", "docs/archive/final_selection_v3_DRAFT.txt"),
    ("runs/final_selection_v3_DRAFT2.txt", "docs/archive/final_selection_v3_DRAFT2.txt"),
    ("runs/final_selection_v3_DRAFT3.txt", "docs/archive/final_selection_v3_DRAFT3.txt"),
    ("runs", "experiments/runs"),
    ("remaining_experiments", "experiments/remaining_experiments"),
    ("artfae_balance", "src/artfae_balance"),
    ("build_balanced_artemis.py", "scripts/build_balanced_artemis.py"),
)


def _swap(path: str, table) -> str:
    p = str(PurePosixPath(path))
    for old, new in table:
        if p == old or p.startswith(old + "/"):
            return new + p[len(old):]
    return p


def moved(path) -> str:
    """The current location of a repository-relative path written before the layout change (unchanged otherwise)."""
    return _swap(str(path), MOVES)


def registry_key(path) -> str:
    """The pre-change spelling of a current repository-relative path, as used in the frozen records' keys."""
    return _swap(str(path), tuple((new, old) for old, new in MOVES))
