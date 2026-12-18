# ArtFAE-Net

**Do measurable attributes and spatial attention help? A pre-registered study of artwork emotion distribution prediction with frozen CLIP.**

ArtFAE-Net predicts the distribution of emotions that viewers report for a visual artwork (the nine ArtEmis classes: amusement, awe, contentment, excitement, anger, disgust, fear, sadness, something else). It combines a frozen CLIP ViT-L/14@336 image embedding with numerical visual attributes and label-free attribute text through Attribute-Guided Fusion (AGF), and adds class-specific regional evidence with Emotion-Conditioned Spatial Attention (ECSA).

The main question was whether these components help. All architecture choices were made on validation data, then five hypotheses (H1–H5) were pre-registered (`results/final_selection_v3.txt`, with SHA-256 hashes of every checkpoint, manifest and script) and tested once on a fresh holdout that no model had seen.

## Results: pre-registered holdout

Fresh holdout: 30,280 artworks (22,351 with a unique top emotion). Five seeds (42–46) per model; the primary contrast uses the per-seed mean. Metric: soft cross-entropy (softCE) against the human vote distribution, lower is better. Equivalence margin ±0.005. 95% bootstrap intervals; Holm-corrected p-values. Source: `results/final_eval_v3/report.md`.

| Hypothesis | Contrast (A − B) | Δ softCE | 95% CI | Holm p | Supported |
|---|---|---|---|---|---|
| H1: the attribute inputs are redundant (equivalence) | NO_ATTR − R1 | +0.0017 | [+0.0012, +0.0021] | 0.0025 | yes |
| H2: AGF-only is better than R1 | AGF_ONLY − R1 | +0.0036 | [+0.0024, +0.0047] | 1.0000 | no |
| H3: ECSA trades softCE for macro-F1 | R1 − NO_ECSA | −0.0023 | [−0.0034, −0.0013] | 1.0000 | no |
| H4: class weighting trades fidelity for minority recognition | WEIGHTED − R1 | +0.0019 (Δ macro-F1 +0.0176) | [+0.0011, +0.0027] | 0.0025 | yes |
| H5: a linear probe matches the full model (equivalence) | PROBE − R1 | +0.0002 | [−0.0009, +0.0013] | 0.0025 | yes |

H1 and H5 also use 90% intervals for equivalence: H1 [+0.0013, +0.0021], H5 [−0.0007, +0.0011].

Per-seed means on the full holdout:

| Model | softCE | KL | Brier | macro-F1 | mean anger+fear AP | neg-sentiment F1 |
|---|---|---|---|---|---|---|
| R1 (ArtFAE-Net, 762,249 parameters) | 1.8357 | 0.7249 | 0.1702 | 0.3607 | 0.4522 | 0.6072 |
| NO_ATTR | 1.8374 | 0.7266 | 0.1707 | 0.3620 | 0.4538 | 0.6030 |
| AGF_ONLY | 1.8393 | 0.7285 | 0.1706 | 0.3624 | 0.4512 | 0.6052 |
| NO_ECSA | 1.8380 | 0.7273 | 0.1707 | 0.3633 | 0.4530 | 0.6077 |
| WEIGHTED | 1.8376 | 0.7268 | 0.1703 | 0.3783 | 0.4517 | 0.6362 |
| PROBE (linear, 6,921 parameters) | 1.8359 | 0.7252 | 0.1704 | 0.3558 | 0.4522 | 0.5861 |
| MLP | 1.8363 | 0.7255 | 0.1704 | 0.3599 | 0.4522 | 0.6014 |
| R3 (balanced sampler + presence head) | 1.8449 | 0.7342 | 0.1731 | 0.3695 | 0.4495 | 0.6366 |

In short: a linear probe on the frozen CLIP embedding predicts the emotion distribution as well as the full model, the attribute inputs add almost nothing, and the two architecture effects that looked beneficial on validation (H2, H3) reversed on the holdout. Class weighting buys macro-F1 at a measurable softCE cost. Ensemble results, the artist-holdout subset (1,245 artworks by artists absent from training) and seed variability are in the same report; post-hoc analyses are in `results/final_eval_v3_posthoc/`.

## Repository layout

```
README.md  LICENSE  CITATION.cff  pyproject.toml
configs/             experiment configs (first-phase B1–B5, M1, ablations)
src/artfae/          first-phase package: model (AGF, ECSA), features, training, metrics, explanations
src/artfae_balance/  the L/14 R1/R3 pipeline: data, losses, heads, training, evaluation (used by the app)
scripts/             entry points: preprocessing, feature extraction, training ladders, evaluation, tables
notebooks/           exploration notebooks, 01_B1_ResNet50 to 07_ArtFAE_Training_and_Improvement
data/                raw/, processed/, features/<model>/ (all ignored), READMEs and small manifests
results/             the paper-final tables: pre-registered selection, holdout evaluation, post-hoc analyses
experiments/runs/    every training run, ablation and earlier evaluation; revision code (revision_A/, revision_B/)
experiments/remaining_experiments/   reviewer follow-up experiments (faithfulness, permutation, resources)
docs/                guides, the project index (folder → paper section), archive of first-phase notes
app/                 Streamlit demo (English / 繁體中文)
streamlit_cloud/     Streamlit Community Cloud entry point
study/               human study app (code only)
tests/               unit and app tests
```

[`docs/PROJECT_INDEX.md`](docs/PROJECT_INDEX.md) maps each folder to the claim it supports. The layout changed on
2026-12-09; [`docs/path_changes_2026-12-09.md`](docs/path_changes_2026-12-09.md) lists every old path and its new
place.

## Setup

Python 3.12. Use `HF_HUB_OFFLINE=1` after the first CLIP download (`openai/clip-vit-large-patch14-336`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .        # installs src/artfae and src/artfae_balance (torch, transformers, scikit-learn, pandas, …)
pip install pytest      # for the app tests
```

Without `pip install -e .`, put `src/` on the path (`export PYTHONPATH=src`). The archived and pre-registered code
expects the layout from before 2026-12-09; run it as described in [Running the archived code](#running-the-archived-code).

## Data

No data is in this repository. Get ArtEmis and the WikiArt images yourself, under their own terms; neither is
covered by the MIT licence. Where to put them, and what the code builds from them: [`data/README.md`](data/README.md).

## How to reproduce

The pipeline below is the code that produced the paper's results. It is kept byte-identical to what the
pre-registration pins (see [below](#running-the-archived-code)), so it runs in an old-layout view of the repository:

```bash
python scripts/old_layout_view.py /tmp/artfae_old_layout && cd /tmp/artfae_old_layout
```

Then, from that folder (paths as they were before 2026-12-09; the view also shows the data under its old names, e.g.
`features_l14/` for `data/features/clip-vit-l14-336/artemis_balanced/` and `data/artemis_balanced/` for
`data/processed/artemis_balanced/`):

1. **Dataset cleaning and balancing**: `python build_balanced_artemis.py …` writes
   `data/artemis_balanced/{train,val,test}.csv` (`artfae_balance/data.py` reads them).
2. **Frozen CLIP features**: `scripts/run_extract_l14.sh` (L/14@336), and
   `runs/revision_B/code/extract_holdout_features.sh` for the holdout.
3. **Controlled ablations on validation**: `python runs/revision_B/code/train_abl.py --step 1 --conditions R1
   probe … --seeds 42 43 44 45 46`. Checkpoints are selected by validation softCE.
4. **Fresh holdout**: `python runs/revision_B/code/build_fresh_holdout.py` (deduplicated against every previously
   used artwork with `phash.py`).
5. **Pre-registered evaluation**: `python runs/revision_B/code/eval_holdout.py --selection runs/final_selection_v3.txt
   …`, then `posthoc_holdout_metrics.py`. Outputs: `runs/final_eval_v3/` and `runs/final_eval_v3_posthoc/`, which
   are `results/final_eval_v3/` and `results/final_eval_v3_posthoc/` in the repository.

Checkpoints (`*.pt`), features (`*.npy`/`*.npz`) and logits are not in the repository. **Training checkpoints will be
released on Hugging Face.** The exception is the demo's ten small heads (R1 and R3, seeds 42–46, 30.6 MB in
`app/assets/models/`), which the online demo needs.

### Running the archived code

`results/final_selection_v3.txt` (the pre-registration) and the earlier `experiments/runs/final_selection*.txt` record
the SHA-256 of the code, checkpoints, manifests and features they used, under the paths of the time (`runs/…`,
`artfae_balance/…`, `build_balanced_artemis.py`). To keep those hashes valid after the layout change of 2026-12-09:

- The pinned code (40 files) and the rest of the archived code (`experiments/runs/*/code/`,
  `experiments/remaining_experiments/*.py|*.sh`) are byte-identical to what was registered.
  `tests/test_prereg_hashes.py` checks that every pinned file present matches (code: all of it), and the git tag
  `prereg-code` (commit `45ee5a8`) holds the same files at their old paths.
- That code still expects the old layout. `scripts/old_layout_view.py <folder>` builds it outside the repository:
  symlinks to the data and results, and real copies of the code folders (the scripts locate the repository root
  through `Path(__file__).resolve()`, which follows symlinks). Run the archived code from inside that folder, e.g.

  ```bash
  python scripts/old_layout_view.py /tmp/artfae_old_layout
  cd /tmp/artfae_old_layout && python runs/revision_A/code/verify_untouched.py
  ```

  Data and results are symlinked, so a script that rewrites an existing output changes the repository, as it did
  in the old layout. New files written next to copied code stay in the view.
- Code outside the archive (the app, `src/artfae_balance/paths.py`, the tests) reads the frozen records through
  `artfae_balance.paths.moved()`, which maps an old path to its current place. The full list of moves:
  [`docs/path_changes_2026-12-09.md`](docs/path_changes_2026-12-09.md).

## How to run the app

`app/` is a bilingual (English / 繁體中文) Streamlit app. It shows the predicted emotion distribution, the measured
attributes and ECSA attention maps for an uploaded image, and an iconography panel (Panofsky levels). The
default model is “Emotion distribution” (R1); “Rare-emotion sensitivity” (R3) is the alternative. Each model runs as
a five-seed ensemble. Uploaded images are not stored.

```bash
pip install -r app/requirements.txt                      # CPU-only torch; with a CUDA GPU: app/requirements-gpu.txt
streamlit run app/streamlit_app.py                       # full mode: CLIP ViT-L/14@336 is downloaded on first use
APP_MODE=cloud_live streamlit run app/streamlit_app.py   # as on Streamlit Cloud: vision tower only, CPU
APP_MODE=gallery streamlit run app/streamlit_app.py      # torch-free: the 12 examples, precomputed
```

Streamlit Community Cloud runs `streamlit_cloud/streamlit_app.py` with `streamlit_cloud/requirements.txt`
(CPU-only torch, about 1.7 GB of memory). A deployment with main file `app/streamlit_app.py` works the same way: Cloud
then installs `app/requirements.txt` (also CPU-only), and `app/cloud_env.py` recognises Cloud and switches to
`cloud_live`. When deploying, select **Python 3.12** under "Advanced settings" (3.13 also
works; **not 3.14**, which Cloud may preselect: transformers 4.57.6 cannot load CLIP there, so the app falls back to
the example gallery and says so in its log). Python cannot be changed after deployment (delete the app and deploy it
again). `tests/test_cloud_requirements.py` checks
that Cloud picks that file and that it resolves on Linux. `app/package.sh` builds a standalone bundle (`app_bundle.tar.gz`, folder `artfae_demo/`);
it is not kept in git. Setup details, laptops without a GPU and the settings: [`app/README.md`](app/README.md).

### Tests

```bash
python -m pytest -c pytest-demo.ini                # the app, Cloud entry point and layout tests
python -m unittest discover -s tests               # the research tests (synthetic, CPU, no data needed)
```

## Study app (code only)

`study/` holds a Streamlit app for a human pilot study that compares viewers' feelings with the model's predictions.
The participant information and consent texts are in English and Chinese. **No participant data, stimulus images or
precomputed outputs are included.** `study/frozen.py` verifies the frozen stimulus set by SHA-256 and refuses to start
on any difference. Details: [`study/README.md`](study/README.md).

## Licence

The code is released under the [MIT licence](LICENSE).

The licence does **not** cover the data: the WikiArt images and the ArtEmis annotations belong to their rights
holders and are used under their own terms (see [`data/README.md`](data/README.md)). The same applies to the example
artworks in `app/assets/examples/`: they are WikiArt images, and their copyright status must be checked before this
repository is made public. The CLIP weights are OpenAI's and are downloaded from Hugging Face under their licence.

## Citation

See [`CITATION.cff`](CITATION.cff).

## Authors

- **Nawazish Hussain**, AI New Media Lab, Department of Digital Content and Technology, National Taichung University of Education (NTCU), Taiwan
- **Assoc. Prof. Shih-Yun Lu** (supervisor), AI New Media Lab, Department of Digital Content and Technology, NTCU
