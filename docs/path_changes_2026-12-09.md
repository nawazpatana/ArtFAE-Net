# Path changes on 2026-12-09

The repository was reorganised into a standard research layout (branch `refactor/structure`). Every move was done
with `git mv`, so `git log --follow <new path>` shows a file's earlier history.

## Rules

Apply the first rule that matches. Paths are relative to the repository root.

| Old | New |
|---|---|
| `runs/final_eval_v3_posthoc/…` | `results/final_eval_v3_posthoc/…` |
| `runs/final_eval_v3/…` | `results/final_eval_v3/…` |
| `runs/final_eval_v2/…` | `results/final_eval_v2/…` |
| `runs/final_selection_v3.txt` | `results/final_selection_v3.txt` |
| `runs/final_selection_v3_DRAFT.txt`, `_DRAFT2.txt`, `_DRAFT3.txt` | `docs/archive/final_selection_v3_DRAFT*.txt` |
| `runs/…` (everything else, e.g. `runs/final_eval/`, `runs/final_selection.txt`, `runs/revision_B/`) | `experiments/runs/…` |
| `remaining_experiments/…` | `experiments/remaining_experiments/…` |
| `artfae_balance/…` | `src/artfae_balance/…` |
| `build_balanced_artemis.py` | `scripts/build_balanced_artemis.py` |
| `scripts/artfae.py` | `scripts/artfae_cli.py` (or the `artfae` command after `pip install -e .`) |
| `configs/shoal_booking.yaml` | `docs/archive/shoal_booking.yaml` |
| `notebooks/B1_ResNet50.ipynb` … `M1_ArtFAE_Net.ipynb` | `notebooks/01_B1_ResNet50.ipynb` … `06_M1_ArtFAE_Net.ipynb` |
| `notebooks/ArtFAE_Training_and_Improvement.ipynb` | `notebooks/07_ArtFAE_Training_and_Improvement.ipynb` |
| `EXPERIMENTS.md`, `MODEL_ARCHITECTURE.md`, `TRAINING_GUIDE.md`, `RESEARCH_REPORT.md`, `COLLABORATION_GUIDE.md`, `PROJECT_INDEX.md` | `docs/…` |
| `docs/CONTINUATION_20261022.md`, `docs/PHASE_STATUS.md`, `docs/phase0/`, `docs/environment_current.txt`, `docs/notebook_environment.json`, `docs/verification.json`, `docs/explanation_attribute_verification.json` | `docs/archive/…` |
| `clean_artemis/prepared/v1_20261031/quarantine_manifest.csv` | `data/manifests/v1_20261031/quarantine_manifest.csv` |
| `artfae_demo/` | not in git any more (built by `app/package.sh`) |

Unchanged: `app/`, `streamlit_cloud/`, `study/`, `src/artfae/`, `configs/` (other files), `scripts/` (other files),
`tests/`, and the local data folders (`data/artemis_balanced/`, `features_l14/`, `archive/images/`, …).

Watch out for globs that span both new places: `runs/final_eval*` is now `experiments/runs/final_eval/` plus
`results/final_eval_v2/`, `results/final_eval_v3/` and `results/final_eval_v3_posthoc/`.

## Frozen records keep the old paths

Files written before the change were not edited, so they still say `runs/…`. Most important: the pre-registered
`results/final_selection_v3.txt` is byte-identical (SHA-256 `9de09f23ba771fbc154ed4d137468da42bdee66079b86dfbdec8ea9b871a4642`,
as recorded in `results/final_eval_v3/results.json`, `experiments/remaining_experiments/preservation_before.json`
and the paper's `SOURCE_SHA256SUMS`). Its `models.*.runs` lists, `checkpoint_sha256` keys and `HOLDOUT` paths use the
old spelling. Code resolves them with `artfae_balance.paths.moved()` (old → new) and `registry_key()` (new → old);
`tests/test_layout.py` checks that every registered checkpoint matches its hash at its new place. The same holds
for logs, CSV/JSON outputs and generated reports under `experiments/` and `results/`.

## Archived and pre-registered code is unchanged

The code pinned by the selection files (40 files, e.g. `experiments/runs/revision_B/code/eval_holdout.py`,
`src/artfae_balance/train.py`, `scripts/final_eval_v2.py`, `scripts/build_balanced_artemis.py`) and the rest of the
archived code (`experiments/runs/*/code/`, `experiments/remaining_experiments/*.py|*.sh`) are byte-identical to the
registered versions, so their paths inside still read `runs/…`. Run them in the view built by
`scripts/old_layout_view.py`. `tests/test_prereg_hashes.py` checks the hashes; the tag `prereg-code` (= `45ee5a8`) holds
the same files at their old paths.

## Data layout (branch refactor/data-layout)

The gitignored datasets and feature caches moved into `data/`: `data/raw/` (downloads as received),
`data/processed/` (tables built from them) and `data/features/<model>/<dataset>/` (cached CLIP embeddings).
Nothing here is in git; the moves were renames on the same file system (`/workspace/MOVES_2026-12-09_data-layout.log`),
and file counts and sizes were checked before and after. `artfae_balance.paths.DATA_MOVES` holds the same list.

| Old | New | Size |
|---|---|---|
| `features_l14_fresh_holdout` | `data/features/clip-vit-l14-336/fresh_holdout` | 3.2 GB |
| `features_l14` | `data/features/clip-vit-l14-336/artemis_balanced` | 5.2 GB |
| `features_paper14k` | `data/features/clip-vit-b32/paper14k` | 1.1 GB |
| `features` | `data/features/clip-vit-b32/artemis_balanced` | 3.9 GB |
| `results/features_clip_v1_20261022` | `data/features/clip-vit-b32/v1_20261022` | 2.7 GB |
| `archive/images` | `data/raw/wikiart/images` | 19.3 GB |
| `artemis_official_data/official_data` | `data/raw/artemis` | 69.7 MB |
| `uploads/ArtEmis-20k.zip` | `data/raw/ArtEmis-20k.zip` | 8.1 GB |
| `data/images_unique_backup` | `data/raw/images_unique_backup` | 9.0 MB |
| `clean_artemis` | `data/processed/clean_artemis` | link + empty folder |
| `data/artemis_balanced` | `data/processed/artemis_balanced` | 15.0 MB |
| `data/artemis_balanced_30k` | `data/processed/artemis_balanced_30k` | 10.9 MB |
| `data/artemis_balanced_locked20k` | `data/processed/artemis_balanced_locked20k` | 15.0 MB |
| `data/paper14k` | `data/processed/paper14k` | 4.1 MB |
| `data/paper_split` | `data/processed/paper_split` | 2.2 MB |
| `data/art_style_disagreements.csv` | `data/processed/art_style_disagreements.csv` | 78 KB |
| `data/artemis_matches_without_kaggle_metadata.csv` | `data/processed/artemis_matches_without_kaggle_metadata.csv` | 1 KB |
| `data/artworks_20k.csv` | `data/processed/artworks_20k.csv` | 5.9 MB |
| `data/kaggle_metadata_without_artemis_match.csv` | `data/processed/kaggle_metadata_without_artemis_match.csv` | 4 KB |
| `data/selected_human_annotations.csv` | `data/processed/selected_human_annotations.csv` | 28.4 MB |
| `data/selection_report.json` | `data/processed/selection_report.json` | 1 KB |
| `data/test_artworks.csv` | `data/processed/test_artworks.csv` | 889 KB |
| `data/train_artworks.csv` | `data/processed/train_artworks.csv` | 4.1 MB |
| `data/val_artworks.csv` | `data/processed/val_artworks.csv` | 883 KB |

- `data/processed/clean_artemis/images` is a symlink, re-pointed from `../archive/images` to `../../raw/wikiart/images`.
- `experiments/runs/revision_B/features_l14_crop336/{train,val}/{global,patches}.npy` are absolute symlinks to the
  L/14 arrays; re-pointed from `/workspace/ArtFAE-Net/features_l14/...` to `data/features/clip-vit-l14-336/artemis_balanced/...`.
- Not moved: `data/manifests/` (tracked), per-run feature copies such as
  `experiments/runs/revision_B/features_l14_crop336/`, and the full WikiArt copy at `/workspace/wikiart_full/`
  (outside the repository; the pinned holdout manifest stores absolute paths into it, see `data/README.md`).
- The manifests keep the image paths they were written with (`clean_artemis/images/<file>.jpg` in the balanced
  splits); they are hashed in the frozen records. Current code opens them with `ROOT / moved(image_path)`.
- The `--data-dir` default of `src/artfae/cli.py` and of the October scripts in `scripts/` is now `data/processed`.
- Pinned and archived code is unchanged; `scripts/old_layout_view.py` shows the data under the old names as well,
  so it runs there as before.
- The paper text cites none of these paths; its posthoc scripts read them through `moved()`.

## Paths the paper cites

Found in `paper/` (sections, tables, figures, `posthoc/`, `syscom2026_camera_ready/`) on 2026-12-09. The paper
also builds some paths from parts (`runs/revision_…`, `runs/final_…`, `runs/revision_B/step1/R1_s{seed}`,
`runs/final_eval_v3/R1_R1_s{seed}_holdout_logits.npy`); apply the rules above to those.

| Old | New |
|---|---|
| `runs/final_eval/analysis/anger_analysis.md` | `experiments/runs/final_eval/analysis/anger_analysis.md` |
| `runs/final_eval/baseline_test/bootstrap.json` | `experiments/runs/final_eval/baseline_test/bootstrap.json` |
| `runs/final_eval/baseline_test/per_seed.csv` | `experiments/runs/final_eval/baseline_test/per_seed.csv` |
| `runs/final_eval/test_per_seed.csv` | `experiments/runs/final_eval/test_per_seed.csv` |
| `runs/final_eval_v2/bootstrap.json` | `results/final_eval_v2/bootstrap.json` |
| `runs/final_eval_v2/test_per_seed.csv` | `results/final_eval_v2/test_per_seed.csv` |
| `runs/final_eval_v3` | `results/final_eval_v3` |
| `runs/final_eval_v3/R1_R1_s{seed}_holdout_logits.npy` | `results/final_eval_v3/R1_R1_s{seed}_holdout_logits.npy` |
| `runs/final_eval_v3/per_seed.csv` | `results/final_eval_v3/per_seed.csv` |
| `runs/final_eval_v3/results.json` | `results/final_eval_v3/results.json` |
| `runs/final_eval_v3_posthoc/baselines` | `results/final_eval_v3_posthoc/baselines` |
| `runs/final_eval_v3_posthoc/baselines/baselines_per_seed.csv` | `results/final_eval_v3_posthoc/baselines/baselines_per_seed.csv` |
| `runs/final_eval_v3_posthoc/baselines/summary.json` | `results/final_eval_v3_posthoc/baselines/summary.json` |
| `runs/final_eval_v3_posthoc/posthoc_per_seed.csv` | `results/final_eval_v3_posthoc/posthoc_per_seed.csv` |
| `runs/final_selection_v3.txt` | `results/final_selection_v3.txt` |
| `artfae_balance/extract_features_backbone.py` | `src/artfae_balance/extract_features_backbone.py` |
| `artfae_balance/train.py` | `src/artfae_balance/train.py` |
| `remaining_experiments/STATUS_REPORT.md` | `experiments/remaining_experiments/STATUS_REPORT.md` |
| `remaining_experiments/VERIFICATION.json` | `experiments/remaining_experiments/VERIFICATION.json` |
| `remaining_experiments/descriptive_summary.csv` | `experiments/remaining_experiments/descriptive_summary.csv` |
| `remaining_experiments/faithfulness_curves.pdf` | `experiments/remaining_experiments/faithfulness_curves.pdf` |
| `remaining_experiments/faithfulness_summary.json` | `experiments/remaining_experiments/faithfulness_summary.json` |
| `remaining_experiments/permutation` | `experiments/remaining_experiments/permutation` |
| `remaining_experiments/permutation/summary.json` | `experiments/remaining_experiments/permutation/summary.json` |
| `remaining_experiments/protocol.json` | `experiments/remaining_experiments/protocol.json` |
| `remaining_experiments/resources` | `experiments/remaining_experiments/resources` |
| `runs/app_diagnosis` | `experiments/runs/app_diagnosis` |
| `runs/app_diagnosis/code/s6_groups_presence.py` | `experiments/runs/app_diagnosis/code/s6_groups_presence.py` |
| `runs/app_diagnosis/s6_groups.json` | `experiments/runs/app_diagnosis/s6_groups.json` |
| `runs/app_diagnosis/s8_correction_variants.txt` | `experiments/runs/app_diagnosis/s8_correction_variants.txt` |
| `runs/app_diagnosis/val_probs_a_to_e.npz` | `experiments/runs/app_diagnosis/val_probs_a_to_e.npz` |
| `runs/revision_A` | `experiments/runs/revision_A` |
| `runs/revision_A/feature_spec.md` | `experiments/runs/revision_A/feature_spec.md` |
| `runs/revision_A/subset_construction.md` | `experiments/runs/revision_A/subset_construction.md` |
| `runs/revision_A/t1_baselines.csv` | `experiments/runs/revision_A/t1_baselines.csv` |
| `runs/revision_A/t5_params.md` | `experiments/runs/revision_A/t5_params.md` |
| `runs/revision_A/t5_params_all_checkpoints.csv` | `experiments/runs/revision_A/t5_params_all_checkpoints.csv` |
| `runs/revision_A/t6_class_distributions.csv` | `experiments/runs/revision_A/t6_class_distributions.csv` |
| `runs/revision_A/t6_near_duplicate_cross_split.csv` | `experiments/runs/revision_A/t6_near_duplicate_cross_split.csv` |
| `runs/revision_A/t7_sentence_counts.csv` | `experiments/runs/revision_A/t7_sentence_counts.csv` |
| `runs/revision_B` | `experiments/runs/revision_B` |
| `runs/revision_B/code` | `experiments/runs/revision_B/code` |
| `runs/revision_B/code/eval_holdout.py` | `experiments/runs/revision_B/code/eval_holdout.py` |
| `runs/revision_B/code/train_abl.py` | `experiments/runs/revision_B/code/train_abl.py` |
| `runs/revision_B/duplicates/classification.csv` | `experiments/runs/revision_B/duplicates/classification.csv` |
| `runs/revision_B/fresh_holdout/composition.json` | `experiments/runs/revision_B/fresh_holdout/composition.json` |
| `runs/revision_B/fresh_holdout/duplicates/classification.csv` | `experiments/runs/revision_B/fresh_holdout/duplicates/classification.csv` |
| `runs/revision_B/fresh_holdout/excluded.csv` | `experiments/runs/revision_B/fresh_holdout/excluded.csv` |
| `runs/revision_B/fresh_holdout/holdout.csv` | `experiments/runs/revision_B/fresh_holdout/holdout.csv` |
| `runs/revision_B/s0_dedup_per_seed.csv` | `experiments/runs/revision_B/s0_dedup_per_seed.csv` |
| `runs/revision_B/s1_paired_diff.csv` | `experiments/runs/revision_B/s1_paired_diff.csv` |
| `runs/revision_B/s1_val_per_seed.csv` | `experiments/runs/revision_B/s1_val_per_seed.csv` |
| `runs/revision_B/s1b_val_per_seed.csv` | `experiments/runs/revision_B/s1b_val_per_seed.csv` |
| `runs/revision_B/s2_artist_holdout.md` | `experiments/runs/revision_B/s2_artist_holdout.md` |
| `runs/revision_B/s2_gap.csv` | `experiments/runs/revision_B/s2_gap.csv` |
| `runs/revision_B/s2_per_seed.csv` | `experiments/runs/revision_B/s2_per_seed.csv` |
| `runs/revision_B/step1/B5_s42..46` | `experiments/runs/revision_B/step1/B5_s42..46` |
| `runs/revision_B/step1/B5_s{s}` | `experiments/runs/revision_B/step1/B5_s{s}` |
| `runs/revision_B/step1/R1_s42` | `experiments/runs/revision_B/step1/R1_s42` |
| `runs/revision_B/step1/R1_s42..46` | `experiments/runs/revision_B/step1/R1_s42..46` |
| `runs/revision_B/step1/R1_s42/config.json` | `experiments/runs/revision_B/step1/R1_s42/config.json` |
| `runs/revision_B/step1/R1_s{42..46}` | `experiments/runs/revision_B/step1/R1_s{42..46}` |
| `runs/revision_B/step1/R1_s{seed}` | `experiments/runs/revision_B/step1/R1_s{seed}` |
| `runs/revision_B/step1/R1_s{s}/val_logits.npy` | `experiments/runs/revision_B/step1/R1_s{s}/val_logits.npy` |
| `runs/revision_B/step1/R3_s42/config.json` | `experiments/runs/revision_B/step1/R3_s42/config.json` |
| `runs/revision_B/step1/probe100_lr1e-3_s42/config.json` | `experiments/runs/revision_B/step1/probe100_lr1e-3_s42/config.json` |
| `runs/revision_B/step1/weighted_s42/config.json` | `experiments/runs/revision_B/step1/weighted_s42/config.json` |
| `runs/revision_B/step1/weighted_s{s}/config.json` | `experiments/runs/revision_B/step1/weighted_s{s}/config.json` |
| `runs/revision_B/step1/weighted_s{s}/val_logits.npy` | `experiments/runs/revision_B/step1/weighted_s{s}/val_logits.npy` |
| `runs/revision_B/step1/{weighted` | `experiments/runs/revision_B/step1/{weighted` |
| `runs/revision_B/v2_inclusion_rates.csv` | `experiments/runs/revision_B/v2_inclusion_rates.csv` |
