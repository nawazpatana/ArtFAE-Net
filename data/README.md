# Data (not in git)

This repository holds no images, no ArtEmis annotations and no derived label files. Obtain them yourself and accept
their terms. Neither dataset is covered by the repository's MIT licence.

- **ArtEmis** (Achlioptas et al., CVPR 2021): emotion labels for WikiArt artworks. Download
  `artemis_dataset_release_v0.csv` from <https://www.artemisdataset.org/> after accepting its terms of use
  (non-commercial research use).
- **WikiArt images**: the artworks referenced by ArtEmis. Many are still under copyright; WikiArt's terms of use
  apply. Use the image collection referenced by the ArtEmis instructions.

## Where the code expects them

All paths are relative to the repository root and are ignored by git.

| Path | Contents | Made by |
|---|---|---|
| `artemis_official_data/official_data/artemis_dataset_release_v0.csv` | the ArtEmis release | download |
| `archive/images/` (`clean_artemis/images` is a symlink to it) | the WikiArt images | download |
| `data/artemis_balanced/{train,val,test}.csv` | the cleaned and balanced splits | `scripts/build_balanced_artemis.py`* |
| `features_l14/`, `features_l14_fresh_holdout/` | cached frozen CLIP ViT-L/14@336 features | `scripts/run_extract_l14.sh`*, `experiments/runs/revision_B/code/extract_holdout_features.sh`* |
| `experiments/runs/**/best.pt`, `*.npy` | training checkpoints and logits | the training scripts* (to be released on Hugging Face) |

\* Pre-registered code: run it in the old-layout view (`scripts/old_layout_view.py`), see the README section
[Running the archived code](../README.md#running-the-archived-code).

Image file names, SHA-256 hashes and perceptual hashes in `experiments/runs/` and `results/final_selection_v3.txt` let
you check that your copy matches ours.

## Tracked here

- `manifests/v1_20261031/quarantine_manifest.csv`: the images set aside during cleaning, with their size, format,
  SHA-256, perceptual hash and the issue found (no emotion labels).
