"""Where files moved in the 2026-12-09 repository layout change.

Records written before it keep the old paths. The pre-registered results/final_selection_v3.txt in particular is
left byte-identical (its SHA-256 is recorded in results/final_eval_v3/results.json, in
experiments/remaining_experiments/preservation_before.json and in the paper's checksums), so its "runs" lists and
"checkpoint_sha256" keys still read "runs/...". Code that reads such a record resolves its paths with moved(), and
looks up its keys with registry_key().

DATA_MOVES (2026-12-09, branch refactor/data-layout) moved the gitignored datasets and feature caches into data/:
data/raw/ (downloads as received), data/processed/ (manifests and tables built from them) and
data/features/<model>/<dataset>/ (cached CLIP embeddings). Manifests keep the image paths they were written with
(e.g. clean_artemis/images/<file>.jpg); resolve those with moved() as well.
"""
from pathlib import PurePosixPath

# datasets and feature caches (all gitignored): old repository-relative path (prefix) -> new
DATA_MOVES = (
    ("features_l14_fresh_holdout", "data/features/clip-vit-l14-336/fresh_holdout"),
    ("features_l14", "data/features/clip-vit-l14-336/artemis_balanced"),
    ("features_paper14k", "data/features/clip-vit-b32/paper14k"),
    ("features", "data/features/clip-vit-b32/artemis_balanced"),
    ("results/features_clip_v1_20261022", "data/features/clip-vit-b32/v1_20261022"),
    ("archive/images", "data/raw/wikiart/images"),
    ("artemis_official_data/official_data", "data/raw/artemis"),
    ("uploads/ArtEmis-20k.zip", "data/raw/ArtEmis-20k.zip"),
    ("data/images_unique_backup", "data/raw/images_unique_backup"),
    ("clean_artemis", "data/processed/clean_artemis"),
    ("data/artemis_balanced", "data/processed/artemis_balanced"),
    ("data/artemis_balanced_30k", "data/processed/artemis_balanced_30k"),
    ("data/artemis_balanced_locked20k", "data/processed/artemis_balanced_locked20k"),
    ("data/paper14k", "data/processed/paper14k"),
    ("data/paper_split", "data/processed/paper_split"),
    ("data/art_style_disagreements.csv", "data/processed/art_style_disagreements.csv"),
    ("data/artemis_matches_without_kaggle_metadata.csv", "data/processed/artemis_matches_without_kaggle_metadata.csv"),
    ("data/artworks_20k.csv", "data/processed/artworks_20k.csv"),
    ("data/kaggle_metadata_without_artemis_match.csv", "data/processed/kaggle_metadata_without_artemis_match.csv"),
    ("data/selected_human_annotations.csv", "data/processed/selected_human_annotations.csv"),
    ("data/selection_report.json", "data/processed/selection_report.json"),
    ("data/test_artworks.csv", "data/processed/test_artworks.csv"),
    ("data/train_artworks.csv", "data/processed/train_artworks.csv"),
    ("data/val_artworks.csv", "data/processed/val_artworks.csv"),
)

# old repository-relative path (prefix) -> new; the first match wins, so the longer prefixes come first
MOVES = DATA_MOVES + (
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
