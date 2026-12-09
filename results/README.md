# Results

The final tables behind the paper. Only small text files (CSV, JSON, Markdown) are tracked. Logits (`*.npy`) are kept
locally and are not in git. Everything else in this folder on a working machine (October 2026 first-phase results such
as `clip_b32_full/` and `leakage_audit_20261102/`) is local and ignored.

| Path | Contents | Paper |
|---|---|---|
| `final_selection_v3.txt` | the pre-registered plan: models, seeds, the fresh holdout and the SHA-256 of every checkpoint, manifest and script | §5.3 pre-registration |
| `final_eval_v3/` | the single pre-registered evaluation on the fresh holdout (30,280 artworks): `report.md`, `results.json`, `per_seed.csv` | §6.3 holdout |
| `final_eval_v3_posthoc/` | post-hoc analyses on the same holdout (`posthoc_per_seed.csv`, `posthoc_mean_sd.csv`, `baselines/`) | §6.4 ties, §6.5 per-class and anger |
| `final_eval_v2/` | the earlier evaluation on the reused test split (superseded; used for the demo's About page) | §5.2 prior exposure, §6.1 history |

`final_selection_v3.txt` is frozen: it is byte-identical to the file that was registered, and its hash is recorded in
`final_eval_v3/results.json`. It was written before the 2026-12-09 layout change, so its paths read `runs/…`; see
[`docs/path_changes_2026-12-09.md`](../docs/path_changes_2026-12-09.md). The training runs, ablations and earlier
evaluations are in [`experiments/runs/`](../experiments/runs/).
