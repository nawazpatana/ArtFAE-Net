# Data (not in git)

This repository holds no images, no ArtEmis annotations and no derived label files. Obtain them yourself and accept
their terms. Neither dataset is covered by the repository's MIT licence.

- **ArtEmis** (Achlioptas et al., CVPR 2021): emotion labels for WikiArt artworks. Download
  `artemis_dataset_release_v0.csv` from <https://www.artemisdataset.org/> after accepting its terms of use
  (non-commercial research use).
- **WikiArt images**: the artworks referenced by ArtEmis. Many are still under copyright; WikiArt's terms of use
  apply. Use the image collection referenced by the ArtEmis instructions.

## Layout

Everything under `data/` is ignored by git except the READMEs and `manifests/`.

| Folder | Contents |
|---|---|
| `raw/` | downloads as received: the ArtEmis release, the WikiArt images, the ArtEmis-20k archive ([raw/README.md](raw/README.md)) |
| `processed/` | tables built from them: the cleaned and balanced splits, the artwork lists ([processed/README.md](processed/README.md)) |
| `features/<model>/<dataset>/` | cached frozen CLIP features ([features/README.md](features/README.md)) |
| `manifests/` | tracked: the images set aside during cleaning (below) |

| Path | Contents | Made by |
|---|---|---|
| `raw/artemis/artemis_dataset_release_v0.csv` | the ArtEmis release | download |
| `raw/wikiart/images/` (`processed/clean_artemis/images` is a symlink to it) | the WikiArt images | download |
| `processed/artemis_balanced/{train,val,test}.csv` | the cleaned and balanced splits | `scripts/build_balanced_artemis.py`* |
| `features/clip-vit-l14-336/{artemis_balanced,fresh_holdout}/` | frozen CLIP ViT-L/14@336 features | `scripts/run_extract_l14.sh`*, `experiments/runs/revision_B/code/extract_holdout_features.sh`* |
| `features/clip-vit-b32/{artemis_balanced,paper14k,v1_20261022}/` | frozen CLIP ViT-B/32 features | `scripts/run_extract_all.sh`, the October pipeline |
| `experiments/runs/**/best.pt`, `*.npy` (outside `data/`) | training checkpoints and logits | the training scripts* (to be released on Hugging Face) |

\* Pre-registered code: run it in the old-layout view (`scripts/old_layout_view.py`), see the README section
[Running the archived code](../README.md#running-the-archived-code).

## Paths written before 2026-12-09

Until 2026-12-09 these folders sat at the repository root (`features_l14/`, `archive/images/`, `clean_artemis/`,
`artemis_official_data/`, `uploads/`) or at the top of `data/` (`data/artemis_balanced/`, ...). The frozen records,
the pinned code and the manifests still use those paths; for example the balanced splits store their images as
`clean_artemis/images/<file>.jpg`. `artfae_balance.paths.moved()` gives the current place of any such path, and
the old-layout view shows the data under the old names as well. The full list is `DATA_MOVES` in
`src/artfae_balance/paths.py` and in `docs/path_changes_2026-12-09.md`.

## Outside the repository: the full WikiArt copy

The fresh holdout (`experiments/runs/revision_B/fresh_holdout/holdout.csv`, 30,280 images) was drawn from a full
WikiArt copy at `/workspace/wikiart_full/wikiart/` (26 GB), outside this repository. The holdout manifest is pinned by
`results/final_selection_v3.txt` and stores absolute paths into that folder, so it stays there; it is not moved into
`data/raw/`. On another machine, put the copy at the same absolute path (or a symlink there).

Image file names, SHA-256 hashes and perceptual hashes in `experiments/runs/` and `results/final_selection_v3.txt` let
you check that your copy matches ours.

## Tracked here

- `manifests/v1_20261031/quarantine_manifest.csv`: the images set aside during cleaning, with their size, format,
  SHA-256, perceptual hash and the issue found (no emotion labels).
