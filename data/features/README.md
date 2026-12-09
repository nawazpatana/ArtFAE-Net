# data/features: cached frozen CLIP features (not in git)

Layout: `<model>/<dataset>/[<split>/]`. Row *i* of every array belongs to row *i* of the dataset's manifest.

| Path | Model | Arrays | Before 2026-12-09 |
|---|---|---|---|
| `clip-vit-l14-336/artemis_balanced/{train,val,test}/` | `openai/clip-vit-large-patch14-336` | `global.npy` (N, 768), `patches.npy` (N, 49, 1024), `attributes.npy`, `attr_text.npy` | `features_l14/` |
| `clip-vit-l14-336/fresh_holdout/` | same | same, 30,280 rows | `features_l14_fresh_holdout/` |
| `clip-vit-b32/artemis_balanced/{train,val,test}/` | `openai/clip-vit-base-patch32` | `global.npy` (N, 512), `patches.npy` (N, 49, 768), ... | `features/` |
| `clip-vit-b32/paper14k/train/` | same | same, 14,000 rows | `features_paper14k/` |
| `clip-vit-b32/v1_20261022/` | same | `.pt` chunks and `metadata.json` (the October notebooks) | `results/features_clip_v1_20261022/` |

The fresh-holdout features are pinned by `results/final_selection_v3.txt` (SHA-256 per file). Per-run feature copies
stay with their run, e.g. `experiments/runs/revision_B/features_l14_crop336/`.
