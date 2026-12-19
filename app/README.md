# ArtFAE-Net demo (English / 繁體中文)

A local Streamlit app that estimates how viewers might feel about an artwork, from CLIP ViT-L/14@336
features. The sidebar offers two models, both selected by validation soft cross-entropy:

- **Emotion distribution (L/14 R1, recommended)**, the default and the paper's recommended model: predicts how
  ArtEmis annotators' votes were distributed, with the lowest soft cross-entropy on a fresh set of 30,280 ArtEmis
  paintings. An optional prior correction ("Match validation class frequencies") is off by default.
- **Rare-emotion sensitivity (L/14 R3)**: balanced sampler + presence head (λ = 0.3), raw outputs, no prior
  correction. It notices rarer emotions such as anger and fear but overstates them and is less faithful to the
  overall distribution. Only this mode shows "Other emotions annotators may name": the estimated chance that at
  least one annotator names an emotion (a separate output, not part of the distribution).

All five trained seeds (42–46) of the chosen model run on every image and their probabilities are
averaged (a seed ensemble).

Everything runs on your computer. Uploaded images are not stored or sent anywhere. The only network
access is the one-time CLIP download and the web fonts.

## Setup

You need Python 3.12; 3.10 and 3.11 should also work. Unpack the bundle and work from its top folder.

**macOS / Linux**

```bash
tar -xzf app_bundle.tar.gz
cd artfae_demo
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

**Windows (PowerShell)**

```powershell
tar -xzf app_bundle.tar.gz
cd artfae_demo
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The app opens at <http://localhost:8501>. Always start it from the `artfae_demo` folder, so that
Streamlit finds `.streamlit/config.toml`, which holds the theme.

**Which requirements file.** `requirements.txt` installs the CPU-only torch (on Linux x86_64 the CPU wheel from
download.pytorch.org, for Python 3.12 and 3.13; on macOS and Windows PyPI's torch, which is CPU-only there). It is
also what Streamlit Cloud installs when the app's main file is `app/streamlit_app.py`. **With an NVIDIA GPU** use
`requirements-gpu.txt` instead (PyPI's CUDA build of torch 2.13.0, about 2 GB of nvidia packages):

```bash
pip install -r requirements-gpu.txt
```

On Linux x86_64 with a Python other than 3.12 or 3.13, `requirements.txt` installs no torch; the app then runs only
with `APP_MODE=gallery`.

## First run

- **CLIP download.** The first analysis downloads the image/text encoder
  `openai/clip-vit-large-patch14-336`, pinned to revision `ce19dc91`. It's about **1.7 GB**
  (1.6 GiB, the `pytorch_model.bin` plus tokenizer files) and is saved in the Hugging Face cache
  (`~/.cache/huggingface`). Later runs start offline.
- **Model loading** takes a few seconds and happens once per app session.
- **Time per image** is reported under each result. Measured with 8 CPU threads on a desktop
  Ryzen 9 9900X, the full pipeline (CLIP plus 5 seeds) takes about 0.6 s per image; with 4 threads
  it's about 1.1 s. On a typical laptop CPU, expect about **1–3 s per image**. On an NVIDIA GPU it
  takes under 0.05 s.
- The app uses the GPU automatically if PyTorch can see one; otherwise it uses the CPU.

## App modes (`APP_MODE`)

`APP_MODE` is read from the environment, then from Streamlit secrets; the default is `full`, and `cloud_live` on
Streamlit Community Cloud (`app/cloud_env.py`, below).

| mode | examples | uploads | needs |
|---|---|---|---|
| `full` (default) | live | live, full CLIP (GPU if available) | `requirements-gpu.txt` (or `requirements.txt` on the CPU), weights |
| `cloud_live` (Streamlit Cloud) | precomputed | live on the CPU, CLIP **vision tower only** | `streamlit_cloud/requirements.txt` or `requirements.txt` (CPU-only torch), weights |
| `gallery` | precomputed | disabled | streamlit, numpy, pandas, pillow, plotly (no torch) |

- **Precomputed examples** (`assets/precomputed/gallery.json`, built and verified against live inference by
  `app/precompute_gallery.py`): both models, the R1 prior correction, the 10-viewer counts, R3 presence chips,
  attention maps for all nine emotions, attributes, description and sentiment.
- **cloud_live** loads `CLIPVisionModelWithProjection` (the same image weights and projection, fp32, CPU) instead of the
  full CLIP, and looks the description's text embedding up in `assets/text_embeddings.npz` (all 27 possible
  sentences, `app/build_text_embeddings.py`). Its outputs equal the full pipeline on the CPU bit for bit
  (`app/verify_cloud_live.py`, 20 validation images). Peak memory is about 1.7 GB.
- Streamlit Community Cloud runs `streamlit_cloud/streamlit_app.py` (sets `APP_MODE=cloud_live`) with
  `streamlit_cloud/requirements.txt` (deploy with Python 3.12, chosen under "Advanced settings"; 3.13 also works, 3.14 runs the gallery only); `APP_MODE=gallery` in the environment switches it to the torch-free version.
- **Deployed with main file `app/streamlit_app.py` instead** (1.13.2): Cloud then installs `app/requirements.txt`
  (the dependency file next to the main file; CPU-only torch, no nvidia packages; it may log that the repository
  also has a `pyproject.toml`, which it does not use) and sets no `APP_MODE`. `app/cloud_env.py` recognises Cloud
  (the checkout under `/mount/src/`, or host name `streamlit`) before anything imports `huggingface_hub`, and then
  sets `HF_HUB_DISABLE_XET=1` and makes `cloud_live` the default mode (`gallery` on a Python other than 3.12/3.13,
  with a line in the log). An `APP_MODE` in the environment or the app's secrets still wins. The server log
  then shows `artwork index: ... (app_mode=cloud_live ICON_INDEX=auto ...)`.

```bash
APP_MODE=cloud_live streamlit run app/streamlit_app.py
APP_MODE=gallery streamlit run app/streamlit_app.py
```

**Uploads** (full and cloud_live): JPG, PNG, WebP, and HEIC/HEIF from iPhones when `pillow-heif` is installed; at
most 10 MB and 50 megapixels. They are decoded in memory, downscaled by the same power-of-two rule the pipeline's
JPEG decoding uses (both sides stay at least 512 px), never written to disk, and their file names are not logged.

## Pages

- **Analyse:** the upload control ("Upload or change artwork") is at the top, with a note on what the model can
  and cannot judge; click one of the 12 example artworks or upload a JPG, PNG, WebP or HEIC to see:
  - the highest predicted proportion, or, when the top two emotions are within 5 percentage points
    (`core.DISPERSED_MAX_GAP`), a note that the predicted distribution is dispersed;
  - the category of the top emotion and the summed proportions per sentiment;
  - the full 9-emotion distribution, next to the artwork;
  - the active settings (model, prior correction, app version) and "Download result (JSON)" (image SHA-256 or
    artwork ID, model, mode, calibration, the 9-emotion output, the colour palette, timestamp; never the image);
  - "About the emotion categories": the nine ArtEmis categories, their sentiment groups and a one-line
    definition of each;
  - an illustrative ten-person graphic with every emotion's exact percentage;
  - the R3 presence estimates (rare-emotion-sensitivity model only);
  - the model's attention map, labelled as attention and not as an explanation, with what the map shows (one query
    per emotion over a 7 × 7 grid of the centre square, weights summing to 100%) and an optional grid overlay;
    a side-by-side comparison of two emotions with the maps' similarity (Pearson r of the 49 weights) and an
    A − B difference map;
  - Visual Attributes: the 6 dominant colours (k-means in CIELAB, deterministic; hex codes with a copy button and
    their share of the image), brightness, saturation and warm/cool colour share in plain words, descriptive
    aesthetic properties (colour harmony, visual balance, visual complexity, contrast; not a quality score) with
    percentiles against the 43,012 training paintings, and the other measurements under "View detailed
    measurements";
  - an iconological reading after Panofsky (1939): an automatic pre-iconographic description (Level 1); the
    title, artist, date, style and genre of gallery examples (WikiArt metadata), or for an upload the identified
    ArtEmis artwork and its similarity, or "Artwork not recognised", and for an upload three possible Iconclass
    subjects (not verified) from CLIP (Level 2); an optional source lookup, off by default, after which Level 2
    states what the sources record in cited sentences (no AI model; see "Iconography: Levels 2 and 3" below);
    questions suited to the subject to guide the viewer's own interpretation (Level 3), each answered by choosing
    (with "Not sure" and "Other…"); and a box for that interpretation. Nothing of Level 3 is stored on the server
    or logged; "Download my interpretation" hands the artwork, Level 1, the Level 2 sources, the chosen answers and
    the text to the viewer's browser as a PDF (fpdf2 with Noto Sans TC, `app/assets/fonts/`) or a .txt file.
    Gallery cards say "Viewers chose: …" (the ArtEmis annotators' top emotion); on an example's page a line under
    the result card names both, e.g. "Real viewers chose: Something else (60%) · Model predicts: Contentment
    (25.9%)" (1.9.0), so the card's and the page's numbers don't seem to disagree.
    Levels 2 and 3 are written for ordinary viewers (1.8.0): a top card with the title, artist · date and one
    status badge ("Matched in collection", "Identified by AI, checked on Wikidata", "Identified by AI, not
    verified", "Not identified"); Level 2 as 3-5 plain sentences with small superscript numbers and a short
    numbered source list below; Level 3 as one short AI draft paragraph, then the viewer's own box, with the guided
    questions collapsed under it. Everything technical (similarity scores, the 0.95 threshold, the nearest and the
    3 most similar works, the CLIP subjects with their scores, the model name, the AI's reasons, the Iconclass
    note, the photo tips, unreachable sources, request error details) is in one collapsed "How this was found".
    An unidentified image gets "Artwork not recognised" once (the card), one sentence, a short photo tip and at most
    2 possible subjects in words; no Level 2/3 analysis is requested for it.

  The examples come from the ArtEmis *validation* split and were chosen by annotator agreement only,
  never by model accuracy. No test images are included.
- **Compare:** 2–4 images side by side.
- **About:** the method, the two models, the fresh-holdout and earlier test results, the known
  limitations and the changelog.

Switch models and languages in the sidebar. Switch between light and dark mode in Streamlit's menu
(⋮ → Settings → Theme).

## Contents

| path | what it is |
|---|---|
| `app/streamlit_app.py` | the UI |
| `app/inference.py` | the pipeline as plain functions (no Streamlit), usable from Python |
| `app/core.py` | torch-free paths, constants, upload decoding and display helpers |
| `app/gallery.py` | the precomputed example results (gallery and cloud_live) |
| `app/precompute_gallery.py`, `app/build_text_embeddings.py`, `app/verify_cloud_live.py` | build and verify `gallery.json`, the 27 text embeddings, and cloud_live against the full pipeline |
| `app/visual.py` | torch-free palette, descriptive aesthetic properties, attention-map similarity, difference map and grid |
| `app/precompute_visual.py` | adds the palette and aesthetic properties to `gallery.json` (torch-free; leaves every model output unchanged) and writes `assets/examples/metadata.json` from the cached WikiArt records |
| `app/build_aesthetic_percentiles.py` | `assets/aesthetic_percentiles.json`: quantiles of the aesthetic properties over the training paintings |
| `app/i18n.py` | all UI strings in English and zh-TW, plus the 27-sentence description table |
| `app/ui.py` | CSS, palette, Plotly charts, HTML components |
| `app/assets/models/r1/s42 … s46/`, `app/assets/models/r3/s42 … s46/` | the five checkpoints of each model with their `normalizer.json`, `dims.json`, `config.json` |
| `app/assets/priors.json` | validation and training class priors, and the optional R1 logit correction |
| `app/assets/presence.json` | the presence head's training pos_weight, undone before the sigmoid (R3) |
| `app/assets/attr_percentiles.json` | 1,001 training quantiles per attribute, used for the percentiles |
| `app/assets/examples/` | 12 validation artworks and their ArtEmis annotations; `rights_check.json` records the image-rights check (artist died before 1956, created before 1931, 2D), run with `app/check_gallery_rights.py` in the repository |
| `app/assets/precomputed/gallery.json`, `app/assets/text_embeddings.npz` | precomputed example results; CLIP text embeddings of the 27 descriptions |
| `app/assets/results.json` | fresh-holdout and earlier test results shown on the About page |
| `src/artfae_balance/`, `src/artfae/` | the unchanged research modules the pipeline imports |
| `tests/` | the demo's tests (`test_inference.py`, `test_wording.py`, `test_feedback2.py`, `test_iconography.py`). The consistency check needs the research data, so it skips here. |

Run the tests with `pip install pytest`, then `pytest tests` (in the bundle, `tests/` holds only the demo's tests).

**In the repository** the `tests/` folder holds two suites, for two environments. Run both from the repository
root:

```bash
# the demo app (pytest; artfae_demo/.venv is built from app/requirements-gpu.txt and has no scikit-learn)
artfae_demo/.venv/bin/python -m pytest -c pytest-demo.ini
# the research code (unittest; needs scikit-learn and the training code, in the research environment)
/workspace/.venv/bin/python -m unittest discover -s tests
```

`pytest-demo.ini` lists the ten app test modules (`testpaths`), so pytest never collects the research tests, which
would fail there for lack of scikit-learn. In the research environment the ten pytest modules show as import
errors (it has no pytest); that is expected. `tests/test_cloud_assets.py` guards the deployment: Streamlit Cloud
deploys this repository (main file `streamlit_cloud/streamlit_app.py`, which runs `app/`; `artfae_demo/` is not
used there), so every file under `app/assets/` must be tracked by git, except the local-only artwork index, and so
must every file under `app/` that the app opens in gallery mode; `secrets.toml` must never be tracked. `tests/test_cloud_live.py` (HEIC uploads, peak memory) and
`tests/test_cards_browser.py` (Playwright; skipped without it) are also run in the Streamlit Cloud test environment,
which has pillow-heif and Playwright.

Using it from Python:

```python
import sys; sys.path.insert(0, "app")
import inference as inf
engine = inf.load_engine()
r = inf.predict_path(engine, "my_painting.jpg")
print(r["top"], dict(zip(inf.EMOTIONS, r["probs"].round(3))))
```

## Iconography: Levels 2 and 3

**Artwork identification.** An upload's CLIP ViT-L/14@336 image embedding (the one the emotion model already
computes) is compared by cosine similarity with an index of the 49,011 ArtEmis artworks in
`data/processed/artemis_balanced` (train, val, test). The closest artwork is shown with its similarity if that is at or
above the threshold **and** at least `ICON_MATCH_MARGIN` (default 0.02) ahead of the nearest *different* artwork;
otherwise the app says "Artwork not recognised". Index entries within 0.97 of the top match are the same image filed
twice in WikiArt and are skipped when finding that nearest different artwork. The page also shows the nearest
different artwork and its score. On the 12 gallery examples altered six ways the margin costs one recognition (51
instead of 52 of 72), and no exact copy of 3,000 random index entries fails it. Gallery examples are known by their artwork
ID and need no index. Uploads that are not recognised get a tip to try a straight-on, uncropped image of the whole
artwork (altered copies score lower; see the table below).

**Extended index (1.11.0, local full mode).** `scripts/build_wikiart_full_index.py` rebuilds
`app/assets/wikiart_index.npz` (gitignored; the 49k file is kept as `wikiart_index.artemis49k.npz`) with the same
encoder and file format and more works, built 2026-12-18:

| source | works | images |
| --- | ---: | --- |
| the 49k index above (embeddings reused) | 49,011 | as before |
| the local WikiArt set ArtEmis was built on (`/workspace/wikiart_full/wikiart`, 81,446 files; 1 unreadable) | +32,434 | full size, exact WikiArt URLs |
| Hugging Face `Artificio/WikiArt` (revision `b9190341`, no licence stated; only embeddings and metadata are kept), works not already taken by artist + title, and not within cosine 0.93 of a taken image (63 dropped) | +36,267 | 256 × 256 |
| **total** | **117,712** | 80,031 in ArtEmis (with votes), 37,681 WikiArt only |

The file is 170,992,868 bytes (float16 embeddings, about 181 MB in memory with the metadata): too big for the
repository, so it stays local; for Cloud it would have to be published like the 49k copy below (not done: Cloud still
uses the pinned 49k file). New fields per work: `url`, `source` (`artemis` / `wikiart`), and for ArtEmis works the
annotators' `viewer_top` emotion, `viewer_share` and `n_votes` (from `data/raw/artemis/artemis_dataset_release_v0.csv`).
An upload the index identifies (≥ threshold) as an ArtEmis work gets the "Real viewers chose … · Model predicts …"
line under the result card; WikiArt-only works, AI or link identifications and the 49k file (no votes stored) do not.
"How this was found" says which kind of work it is. The build is resumable (4,096-image shards in
`data/features/wikiart_index_ext/`) and encodes on the GPU in batches; 20 reused embeddings re-encoded from the
full-size files gave cosine mean 0.995 (min 0.905: the earlier features came from another copy of that image).

Limits, measured: the `Artificio/WikiArt` images are 256 × 256 squares, so the same picture scores a median 0.889
against its full-size file (300 same-title pairs; 36 % ≥ 0.93). A full-size upload of a WikiArt-only work therefore
rarely reaches 0.95, but usually reaches the 0.80 candidate tier, where the AI model can confirm it from its title.
Some of that set's metadata is poor (1,991 "artists" are not names, e.g. "11.7.07"). Scores
(`scripts/index_match_report.py`): the cropped Creation of Adam photo, 0.841 (Sun and Moon) with the 49k index,
0.929 with the extended one (Creation of Adam itself, gap 0.088: a candidate the AI confirms, not a match); the
1924 Manievich charcoal self-portrait, which is on no WikiArt list, 0.770 → 0.788 (Vrubel, Self Portrait): not
identified.

**Whole artists from WikiArt (1.12.0).** `scripts/add_wikiart_artists.py SLUG [SLUG …]` reads each artist's WikiArt
listing (`/en/<slug>/mode/all-paintings?json=2`, page by page: title, year, page URL, image), each artwork page (its
first style) and the full-size image, embeds them with the same encoder and merges them into the local index: a work
already there (same page slug, or the same artist + title without year or "(n)") is skipped, except that a 256 × 256
`Artificio/WikiArt` copy gets the full-size embedding and the real WikiArt URL; an image ≥ 0.95 similar to any entry
(the same picture under another name) is skipped; anything else is appended as a WikiArt-only work. robots.txt is
read and obeyed (with its Crawl-delay if longer), requests are 2 s apart, and the listing, pages, images and
embeddings are cached in `data/features/wikiart_artists/` (a rerun makes no requests); the previous index is kept
there once as `wikiart_index.pre_artists.npz`. Run for `abraham-manievich` on 2026-12-18: 52 works listed, 0 new,
11 upgraded from 256 × 256, 41 already in the index (106 requests); the index still has 117,712 works (61 by
Manievich: 43 ArtEmis, 18 WikiArt only) and is 170,992,952 bytes (SHA-256 `cac82fdb…3ac2`).

Six Manievich uploads (the WikiArt full-size images; best score, identified at ≥ 0.95 with gap ≥ 0.02):

| image | 49k (Cloud) | 117k before | 117k after |
| --- | ---: | ---: | ---: |
| Destruction of the Ghetto, Kiev (1919) | 0.796 no | 0.884 no (256 × 256 copy) | **1.000** yes |
| Birch Trees (1911) | 0.825 no | 1.000 yes | 1.000 yes |
| Early Spring (1913) | 0.807 no | 1.000 yes | 1.000 yes |
| Camden (1923) | 1.000 yes | 1.000 yes | 1.000 yes |
| Untitled (1925) | 1.000 yes | 1.000 yes | 1.000 yes |
| Portrait of the Artist's Wife (1929) | 1.000 yes | 1.000 yes | 1.000 yes |

**Artist fallback (1.12.0; 1.12.1: 4 of 5 at ≥ 0.85).** When an upload is not identified but at least 4 of its 5
most similar distinct works, each with similarity ≥ 0.85, are by one artist (by WikiArt artist ID;
`icon.artist_guess`, constants `ARTIST_TOP` = 5, `ARTIST_SHARED` = 4, `ARTIST_MIN` = 0.85), the card says "Probably
by <artist> (not verified)" (badge "Artist guess, not verified"; zh-TW 「可能是 <artist> 的作品（未經核實）」). Level 2
says it is a guess about the artist only and lists the artist's Wikipedia article (zh-TW article in Chinese when there
is one) and Wikidata item, found by WikiArt artist ID (P6002; only the artist ID is sent, `icon.artist_page`); if
Wikidata does not answer, the WikiArt artist page. "How this was found" lists the artist's works among the 5 with
their scores; the download record says the same. Otherwise the page still says "Not identified". Measured on 5,000
works of the extended index that are not in the 49k index, queried against the 49k index (seed 0):

| rule | fires for (of unidentified) | right artist |
| --- | ---: | ---: |
| 3 of 5 at ≥ 0.80 (1.12.0) | 20.6 % | 72.2 % (729/1,010) |
| 3 of 5 at ≥ 0.85 | 9.2 % | 85.4 % |
| 4 of 5 at ≥ 0.80 | 13.0 % | 86.1 % |
| **4 of 5 at ≥ 0.85 (1.12.1)** | **6.8 %** | **92.8 % (309/333)** |

It does not fire for the three Manievich images the 49k index misses, nor for the charcoal self-portrait; the one
wrong 1.12.0 guess on a centre crop of Manievich's Autumn Day (Nicholas Roerich, 3 of 5 at 0.81) no longer fires.

**Curated works not on WikiArt (1.14.0).** `scripts/extra_works.csv` lists artworks that are on no WikiArt page
(columns `wikidata_id, image_url, artist, title, date`); `scripts/add_extra_works.py` merges them into the local
index. Each row is first checked against its Wikidata item: the item must record a creator (P170) sharing a name word
with the row's artist, the same inception year (P571) when it records one, and, for a Wikimedia Commons image, that
file as its image (P18); a row that fails is reported and not added. The image (a Commons file page, Special:FilePath
or upload.wikimedia.org URL, resolved through the Commons API and checked against Commons' SHA-1) is embedded with
the same encoder as the index, together with two small copies made from it (236 and 474 px wide, JPEG quality 80:
the sizes Pinterest serves; 1.14.1), and the L2-normalised mean of the three embeddings is added as source `wikidata`, artwork ID `Wikidata/<artist-slug>_<QID>` (so the
artist fallback still counts it) and the Wikidata item as its URL. No duplicates: the same QID is updated in place,
and an image ≥ 0.95 similar to any index entry is skipped. Answers, images and embeddings are cached in
`data/features/extra_works/` (the previous index is kept there once as `wikiart_index.pre_extra.npz`); requests are
1 s apart. An upload identified as such a work gets the badge "Matched in collection, checked on Wikidata" (zh-TW
「與館藏作品相符，已經 Wikidata 核對」), the note that it is not on WikiArt, and its Wikidata item (not a WikiArt page) as
the source of Level 2. First row: Abraham Manievich, *Self-Portrait* (1924, charcoal, Q124151522, Commons
"Abraham Manievich. Self-Portrait.jpg", public domain). The local index then has 117,713 works (80,031 ArtEmis,
37,681 WikiArt only, 1 Wikidata), 170,994,423 bytes, SHA-256 `9f3c0a6acbeba45049ca5906a29af5abf56da534179580d9399d359ad46856e5`.
Best score (identified at ≥ 0.95 with gap ≥ 0.02; copies made from the Commons file unless noted). "Averaged" copies
are made exactly as the index's small copies; the others are made differently, so they test what the average learnt:

| image | before | full-size only (1.14.0) | averaged (1.14.1) |
| --- | ---: | ---: | ---: |
| Commons file (1024 px) | 0.788 no | 0.998 yes | **0.988** yes |
| 474 px, quality 80 (averaged; `tests/fixtures/manievich_self_portrait_pin474.jpg`) | 0.803 no | 0.987 yes | **0.993** yes |
| 236 px, quality 80 (averaged) | 0.781 no | 0.948 no | **0.980** yes |
| 736 px, quality 80 | 0.782 no | 0.984 yes | **0.978** yes |
| 300 px, quality 70 | | | **0.978** yes |
| 236 px, quality 60 | | | **0.960** yes |
| 236 px, 3 % cropped off each side, quality 75 | | | **0.968** yes |
| 474 px, 5 % cropped off each side, quality 75 | 0.786 no | 0.958 yes | **0.959** yes |
| 180 px, quality 75 | | | **0.953** yes |
| 180 px made from the 474 px pin, quality 75 | | | 0.943 no (gap 0.158) |

The gap to the next work stays ≥ 0.16 throughout. A curated work is averaged; WikiArt and ArtEmis works are not.

Streamlit Cloud has it since 1.14.2 (dataset revision `097dd2b3…`, the same bytes).

**On Streamlit Cloud.** In `cloud_live` the app downloads the index at startup from the public
Hugging Face dataset [`nawazishpatana/artfae-wikiart-index`](https://huggingface.co/datasets/nawazishpatana/artfae-wikiart-index):
since 1.13.0 `wikiart_index_full.npz`, the extended index itself; since 1.14.2 170,994,423 bytes (117,713 float16
embeddings: 80,031 ArtEmis + 37,681 WikiArt-only works + 1 curated work from Wikidata; 1.13.0-1.14.1: the 117,712-work
file, revision `f49fc903…`, SHA-256 `cac82fdb…3ac2`), with title, artist, year, style, WikiArt URL, source and the ArtEmis
votes; no images), byte-identical to `app/assets/wikiart_index.npz`. Before 1.13.0 Cloud used
`wikiart_index_cloud.npz` (71,176,230 bytes, the 49,011 ArtEmis works, revision `b2864661…`), which stays in the
dataset. The file is pinned in `app/iconography.py` (`CLOUD_INDEX`) by dataset revision (`097dd2b3…`) **and** SHA-256
(`9f3c0a6a…56e5`); a file that does not match is refused, and the app then behaves as without an index. The download
and load run in a background thread, so the page is not blocked; an upload waits for it (at most 180 s). An identified
upload then gets the same card and Level 2 sources as a gallery example; for an unidentified one the 3 most similar
WikiArt works, with their similarity and links, are listed under "How this was found" as "Visually similar works
(not this artwork)" (1.10.0): they are never looked up, cited or called sources. Peak RSS of `cloud_live` with the index, three uploads in a
row: 1923-1944 MB with the CPU torch wheel Cloud installs and the 117,712-work index (1790-1815 MB with the 49k index,
1710-1765 MB without one; Cloud's limit is about 2.7 GB; `tests/test_cloud_live.py` checks < 2,100 MB (2,000 until 1.13.2; later runs measured up to 2,021 MB, also on unchanged code), so a much
larger index would need that limit revisited).

**Cold start on Cloud (1.13.1).** After 1.13.0 uploads failed on Cloud and the page was slow. Measured locally in
the Cloud venv (CPU torch, empty Hugging Face cache, page + 3 uploads, 2026-12-18), the first start, which downloads
CLIP (1.6 GB) and the index, peaked at 2,630 MiB, about 135 MiB under Cloud's ~2,765 MiB: `hf_xet` (installed with
`huggingface_hub`) kept about 380-440 MiB resident after the downloads. With the files already cached the peak was
1,940 MiB. 1.13.1:

| Cold start (page + 3 uploads) | Peak RSS |
| --- | --- |
| 1.13.0: hf_xet, index in memory | 2,630 MiB |
| hf_xet, index memory-mapped | 2,419 MiB |
| **1.13.1: no hf_xet, index memory-mapped** | **1,984 MiB** |

* `streamlit_cloud/streamlit_app.py` sets `HF_HUB_DISABLE_XET=1` (unless the environment sets it) before the app
  imports `huggingface_hub`; the plain download was as fast (4.4-6 s for the index here).
* The index's embeddings and metadata are memory-mapped (`icon.load_index(..., mmap_key=sha256)`): after the
  SHA-256 check they are streamed out of the npz once into `~/.cache/artfae-index/` (`ICON_INDEX_CACHE`; 208 MB,
  reused after a restart in the same container), so they are file-backed pages the kernel can drop under pressure.
  If that folder cannot be written, the index is loaded into memory as before.
* The index is loaded once per server process (`st.cache_resource`), in a background thread started at the first
  page view, never in an upload; an upload that arrives before it is ready shows "Loading the artwork index…"
  (at most 180 s).
* The match of an upload against the index runs once per image per session; before, it ran twice per Streamlit
  run, on every click (0.1-0.4 s per scan of 117,712 rows here; slower on Cloud's shared CPUs).
* Every step logs its duration to the server log as `artfae.timing: timing <step> <s> s ...`: `index_download`,
  `index_sha256`, `index_load`, `index_wait`, `engine_load`, `clip_embed`, `heads`, `retrieval`, `sources`, `http`
  (per request, host only), `claude` (model, identify/analysis). No URLs, queries, titles or prompts. `gallery` mode (no torch) loads no index.

Which index the app uses is set by `ICON_INDEX` (environment variable or Streamlit secret): `auto` (default: the
local file in `full` mode, falling back to Hugging Face; Hugging Face in `cloud_live`), `local`, `hub` (with
`ICON_INDEX_PATH` pointing at a local copy of the Cloud file, still SHA-checked) or `off`. The tests run with `off`
unless a test sets it. To rebuild the Cloud file from the local index (byte-identical: fixed zip order and
timestamps) and check it against the pin:

```bash
/workspace/.venv/bin/python scripts/build_cloud_index.py          # writes app/assets/wikiart_index_full.npz (gitignored)
/workspace/.venv/bin/python scripts/build_cloud_index.py --check  # rebuild == pinned SHA-256?
```

A new file needs a new upload to the dataset and a new revision and SHA-256 in `CLOUD_INDEX`.

The index is **not in git** (`app/assets/wikiart_index.npz`, about 72 MB; listed in `.gitignore`, left out of the
bundle). Build it once, from the repository root:

```bash
/workspace/.venv/bin/python scripts/build_wikiart_index.py              # reuses the L/14 features, about 10 s
/workspace/.venv/bin/python scripts/build_wikiart_index.py --calibrate  # also prints the similarity table
```

The script reuses `data/features/clip-vit-l14-336/artemis_balanced/{train,val,test}/global.npy` and encodes images with CLIP only for a split that
has no features (that needs torch, the cached checkpoint and the manifest's `image_path` files). Without the
index, or with one from another CLIP, every upload is "not recognised"; the app does not fail.

**Threshold.** `ICON_MATCH_THRESHOLD` (environment, else `.streamlit/secrets.toml`, else the default in
`app/iconography.py`). Calibration on 2026-12-05 (nearest *different* artwork in the index, n = 49,011; and
altered copies of the 12 gallery examples matched against their own entry):

| similarity to the nearest different artwork | p50 0.867 | p90 0.922 | p95 0.935 | p99 0.957 | p99.9 0.981 |
|---|---|---|---|---|---|

Fraction of index artworks whose nearest *different* artwork scores at or above the threshold (a stand-in for an
unindexed image being wrongly "recognised"), and how many of the 12 altered gallery copies are still recognised
(own entry at or above the threshold and ranked first):

| threshold | different artwork ≥ T | re-save | JPEG q60 | bright./contrast | crop 85 % | crop 70 % | rotate 5° | resize 25 % | grayscale | photo-like* |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.90 | 23.0 % | 12 | 12 | 12 | 10 | 9 | 11 | 10 | 11 | 10 |
| 0.92 | 10.9 % | 12 | 12 | 11 | 10 | 7 | 11 | 8 | 8 | 10 |
| 0.93 | 6.6 % | 12 | 12 | 11 | 10 | 7 | 10 | 5 | 6 | 8 |
| 0.94 | 3.7 % | 12 | 12 | 11 | 10 | 4 | 7 | 5 | 2 | 6 |
| 0.95 | 1.9 % | 12 | 12 | 11 | 10 | 2 | 5 | 2 | 1 | 2 |
| 0.97 | 0.4 % | 12 | 10 | 10 | 4 | 0 | 1 | 1 | 1 | 0 |

\* crop to 80 %, rotate 3°, warmer colour, JPEG q50: a rough stand-in for a phone photo of a reproduction.

Most of the 13 index pairs at or above 0.99 are one work filed twice in WikiArt (for example
`raphael_the-deposition-1507` and `raphael_the-deposition-1507-1`); a match can therefore name a duplicate entry.

**Possible subjects (uploads; local).** CLIP compares the upload's image embedding with the text embeddings of a
curated list of 46 Iconclass subjects (`app/assets/iconclass_subjects.json`: notation, English and Traditional
Chinese label, subject group, the phrase CLIP is shown, and Iconclass's own definition; built and checked against
iconclass.org by `app/build_iconclass_subjects.py`, which also writes `iconclass_subjects.npz`, about 150 KB, in
git). The closest are listed by rank as "Possible subject (not verified)": at most three, and only those within
0.04 of the best one (`SUBJECT_WITHIN`), so a portrait no longer lists, say, John the Baptist or the nude. Each shows
its raw CLIP similarity (cosine between the image and the subject's description, two decimals, for example 0.24),
its Iconclass code as plain text (Iconclass's definition as a tooltip), and a "See examples" link: the Wikidata Query
Service image grid of paintings (P31 Q3305213) with a Commons image (P18) whose depicts (P180) or main subject (P921)
is the subject's Wikidata item (`wikidata` in the JSON; labels in English, or zh-tw / zh-hant / zh-hk then English).
The item is the one Wikidata links to the notation (P1256) when its meaning matches, else the item paintings with
that title most often record; on 2026-12-08 every one of the 46 queries returned paintings with images (28 to
3,437). A line below says the number only ranks the 46 listed subjects, is not a probability or a confidence, and
that subjects more than 0.04 below the best are not shown; for artworks the best subject usually scores 0.18-0.28
(5th-95th percentile over 3,000 index works; median 0.23, median lead over the second 0.02). A subject outside the
list cannot be suggested. The ranked list with its scores is under "How this was found" (collapsed); an unidentified upload
also shows the first 2 subjects in words in Level 2 ("It may show … (a guess from the picture, not checked)"). The text embeddings are precomputed (three prompt templates averaged), so this needs no text encoder at
run time and works in every mode with live inference, `cloud_live` included. Check on 2026-12-08, on up to 60 index
artworks per subject whose WikiArt title names one of 28 subjects (1,202 works): the right subject was first for
63 % and among the top 3 for 83 %, among the subjects shown (within 0.04; 2.2 on average) for 81 %; weakest for "landscape" (top 3: 62 %) and "dance" (65 %), strongest for the
Annunciation, the Crucifixion, seascapes and portraits (93-100 %).

**Sources and Level 2 (on by default, no tickbox).** For gallery examples and uploads alike, Level 2 looks up its
sources as soon as the result is shown. **The image itself is never sent anywhere**: only artwork titles, artist
names and identifiers go into the queries, and a note under Level 2 says so. `ICON_SOURCES = "off"` (environment,
else `.streamlit/secrets.toml`) turns the lookup off for an offline installation; the test suite does that in
`tests/conftest.py` and the lookup's own tests turn it back on with faked answers. The lookup covers the sources of
the identified artwork only (since 1.8.0 an unidentified image gets no lookup; its most similar works are only listed
as visually similar). The sources: WikiArt metadata
(from the index), Wikidata (P180 depicts, P921
main subject, P1257 Iconclass, P88 commissioned by, P276 location, P195 collection, P571 inception; linked by WikiArt
ID P6002, else by the artist's work with the same English title and year), Iconclass's definition of each
recorded notation (iconclass.org, at most 5), the English Wikipedia summaries of the
artwork and the artist, and the Met, Art Institute of Chicago or Cleveland Museum of Art open-access record when
Wikidata links one. A title shared by several of the artist's works is resolved by the inception year nearest to
the WikiArt year (within 5 years, and only if one work is nearest). Only when no English label equals the title,
a work whose label has the same content words in another order (at least two; "the", "of", "'s" and the like
ignored) and exactly the WikiArt year is accepted, if it is the only one: this links the Cranach example
("Arrest of Christ", 1538) to Wikidata's "Christ's Arrest", 1538 (Q27981564, Kunsthistorisches Museum, GG 860;
its Wikidata image matches the gallery image at CLIP similarity 0.951) and changes none of the other 11 examples.
Since 1.11.1, when none of that finds the work, the WikiArt title is cleaned (a place prefix such as "Sistine Chapel
Ceiling", dates, "(n)" and punctuation dropped: `icon.clean_title`) and searched on Wikidata by label
(wbsearchentities) and by artist + title (full-text search, `haswbstatement:P170`). A hit counts only if its creator
shares a name word with the artist and its English label has the same content words as the cleaned title, and only
if it is the one work (or the one nearest the year). "Sistine Chapel Ceiling Creation of Adam" (Michelangelo) → The
Creation of Adam, Q500242, so the Adam crop (a candidate at 0.929) shows "Identified by AI, checked on Wikidata".
Works named by the AI model use the same cleaned search (full-text hits need every title word in their label).
Wikidata queries get 20 s and one retry (the
first query often takes 5-10 s); other sources 8 s. Complete lookups are cached in memory per artwork (at most 256);
a lookup with a failed source is not cached (the page says which sources were unavailable).

Level 2 is then written by templates (`iconography.compose_level2`, sentences in `i18n.py`, English and Traditional
Chinese): one sentence per fact ("Wikidata records that the work depicts …", "Iconclass defines 73B57 as …",
"The English Wikipedia article on the work begins: …"), each ending with a numbered link to its source, under a
heading per work. In Traditional Chinese, Wikidata values use their zh-tw, zh-hant or zh-hk label, and stay in
English where Wikidata has none (often the case); Iconclass definitions and Wikipedia openings are quoted in
English, with the Chinese name from the curated list where the notation is in it. No AI model is involved.

**Level 3: guided questions.** In a collapsed "Questions to help you think about it" under the viewer's own box,
three questions suited to the subject (biblical, saints,
mythology, landscape, everyday life, history, portrait, still life, or general), chosen from the Iconclass
notation Wikidata records for the identified work, else the gallery example's WikiArt genre, else the upload's
most likely possible subject (said so on the page), else general questions. Each question is answered by
choosing: radio buttons for one answer or chips for several, with answers suited to it (`app/guided.py`, both
languages; e.g. "Who was the portrait made for?" → Sitter / Family / Institution / Artist), then "Not sure" and
"Other…", which opens a text field. The choices and the text stay in the session; "Download my interpretation"
(`app/interpretation.py`) builds the PDF or text file only when its button is clicked, reading the answers as they
are at that moment, and keeps nothing on the server. Without fpdf2 only the text file is offered.

**AI analysis (Claude, opt-in).** With an Anthropic API key configured (`ANTHROPIC_API_KEY`, read from
`st.secrets` first, then the environment), Level 2 shows a small card "AI analysis (optional, off by default)" (1.9.0):
five short lines (what is sent, not used for training / deleted within 30 days, paid by the project, no personal
images, nothing sent unless ticked), the tickbox "Use AI to identify and explain this artwork (sends the image to
Anthropic)", and the full wording under a collapsed "Details". Nothing goes to Anthropic until the viewer ticks it.
The model ID is `CLAUDE_MODEL` in `app/iconography.py`, the one place to change it. `ICON_LLM_ENABLED = "off"` (or
`false`, `0`, `no`) switches the analysis off without removing the key; the test suite does so.

| state | when | what is sent | Level 2 | Level 3 |
|---|---|---|---|---|
| Claude | a key is set and the viewer ticked the box | image (JPEG, at most 1024 px, no EXIF), Level 1, sources → Anthropic's Messages API | AI analysis with `[n]` citations | AI draft with `[n]` citations |
| no key | no `ANTHROPIC_API_KEY` | nothing; a note says the AI analysis is not available on this server | the sources' cited sentences | guided questions only |
| request failed | auth, billing / spend limit, rate limit, overloaded, network, refusal | (the failed request) | a note with the reason, then the facts the sources give (depicts, main subject, Iconclass, commissioned by, date, location, collection, Wikipedia summary, museum subject terms), each with its source | guided questions only |

The Messages API has a citations feature for documents, but the app keeps its own format (it also needs `[image]`
and the post-checks below), so the sources go into the prompt as numbered documents and the model must end every factual sentence with `[n]`, and
every sentence about what is only visible in the image with `[image]` (shown as "AI description of the image (not
verified)", not a link); it must never cite a document for something only visible. `[image]` sentences are
pre-iconographic: they may describe people, objects, poses, setting and light ("a woman holds an infant on her
lap") but must not name figures, saints, stories, subjects or symbols ("the Virgin Mary", "the Magi"); such an
identification needs a document citation. The app turns valid numbers into links, drops numbers
that name no document, and shows sentences with neither in grey. A citation covers only the sentence it ends.
Two post-checks (heuristic, `iconography.check_segments`) follow: a sentence citing the Level 1 description for
more than it contains (palette, brightness, contrast, warm/cool shares, the one-line description, the emotion
estimates) loses that citation and is marked as AI description; a colour name counts only if Level 1 names that
colour (Level 1 gives an approximate name next to each palette hex code, `visual.colour_name`); an `[image]`
sentence without a citation that names a figure or subject (a capitalised depicts / main subject / Iconclass /
museum subject term from the sources, a known iconographic name such as Virgin, Christ, Saint, Magi, angel, halo,
or any other proper name) loses the marker and is shown grey; and a sentence that turns the emotion estimates
into what viewers feel or experience gets a note that they are the model's estimate of how ArtEmis annotators would
respond (the prompt asks for that wording). The checks cover the Level 1 description only: a sentence that cites
WikiArt, Wikidata, Wikipedia or a museum record for something those do not say is not detected, so the drafts are
labelled as drafts. While the page waits it shows which step is running.

**Identification after the opt-in (tiered).** Retrieval decides first: similarity at or above the threshold (0.95,
plus the margin) is a confirmed match and the model is asked nothing about identity. Otherwise the model gets one
small extra request before the analysis (`iconography.identify_unmatched`: separate system prompt `ID_SYSTEM`,
structured output with the JSON schema `ID_SCHEMA`: candidate, artist, title, date, confidence, reasoning; at most
`ID_MAX_TOKENS = 300` output tokens, thinking off, same image and prompt-cache breakpoint). Index neighbours with
similarity from `CANDIDATE_MIN = 0.80` up to the threshold are listed in it as numbered candidates, by artist, title,
date and similarity (the index holds no images, so no thumbnails); below 0.80 there are no candidates. The model
either confirms one candidate or, if none is the same work, names the artwork it recognises. Only a `"high"`
confidence answer is used:

| outcome | Level 2 identification line | sources |
|---|---|---|
| confirmed match (≥ threshold) | "Identified as: … (similarity …)" | the index work's (WikiArt, Wikidata, …) |
| candidate confirmed by the model | "Identified by AI among the closest index matches: …" with its similarity and the model's reasons | the index work's |
| named by the model, found in Wikidata | "Identified by AI, then checked against Wikidata: …" with the Wikidata item | Wikidata (title search `wbsearchentities`, kept only if a creator P170 shares a name word with the artist, nearest inception year first), Wikipedia, Iconclass, museum |
| named by the model, not in Wikidata | "Identified by AI, not verified: …"; the prompt tells the model that no document confirms it | none (Level 1 only) |
| nothing identified (or not opted in) | "Artwork not recognised", the visually similar works (not this artwork), possible subjects (CLIP, not verified) | none |
| named from the viewer's link | "Identified from your link: …" | the linked page, plus Wikidata (the item the link names, else the title search), Wikipedia, Iconclass, museum |

A model answer that only repeats a person named in a similar work's title (for example "Artist Abraham Manievitch",
a 1925 portrait by David Burliuk, for Manievich's own charcoal self-portrait) is used only when Wikidata records the
work; otherwise the image stays "not identified" and that work stays in the similar-works list (`named_in_titles`,
1.10.0). The identification prompt also says that a title naming a person is not evidence of who is shown or who made
it.

**Level 2's source list (1.15.0).** The list under Level 2 holds only the sources the text (Level 2, or the AI's
Level 3) cites, plus the work's WikiArt page, which is always listed. It is in a fixed order: the WikiArt artwork page,
Wikipedia on the artwork, Wikidata, the museum, Iconclass, Wikipedia on the artist (then anything else, e.g. a page a
reverse image search found); cited sources keep their first-citation order within a group. The [n] numbers in the
text, the list and the download are renumbered to match (`icon.number_sources`); before, they followed the order of
first citation and the WikiArt page came last, uncited. Every link is checked before it is shown
(`icon.check_links`: HEAD, then GET when a site refuses HEAD, as iconclass.org does; redirects followed;
4 s timeout; in parallel; cached in memory for 6 h when it works, 10 min when it does not). A link that does not
answer 200 is left out, its sentences then cite nothing (grey), and the list says "{n} source link(s) did not open
just now and are not listed." (zh-TW 「有 {n} 個來源連結目前無法開啟，因此未列出。」). Exception: the Met's collection
pages answer every server with 429 and a bot challenge (`x-vercel-mitigated: challenge`) although they open in a
browser, so a challenge cannot be checked from the server and the link is kept. The artist-guess list is checked the
same way. Iconclass links are `https://iconclass.org/<notation>` (e.g. https://iconclass.org/71A311, which
redirects to its /en/ page); iconclass.org answers 200 for any notation, so only notations its JSON defined are
linked. `ICON_LINK_CHECK=off` turns the check off (the test suite does). The download's sentences also used the
documents' positions as [n] before 1.15.0, which could disagree with its own source list; they now use the page's
numbers.

**"Know the artwork?" link (1.10.0).** For an upload the index did not confirm, a field under Level 2 takes a link to
the artwork's own page on wikiart.org, wikipedia.org or wikidata.org (any language subdomain); anything else, a user
name or password in the link, or another port is refused without a request (`icon.link_kind`). The request URLs are
rebuilt from the parts read out of the link (WikiArt: the artist and title slugs; Wikipedia: the language and article
title, via the REST summary API; Wikidata: the QID), never the pasted string. WikiArt gives the title, artist and date
from the page title (else from the slugs), and the index row when the work is in the index; Wikipedia and Wikidata give
the item's label, creator (P170) and inception (P571), and a page without a creator (an artist, a place) is refused as
not an artwork. The page is then a cited source of the normal Level 2/3 (with the AI after the opt-in, or the
sources' sentences without it; no image is sent for the link itself), and the card says "Identified from your link".

**Suggested works from viewers' links (1.16.0).** When a viewer's "Know the artwork?" link identifies an upload,
the app writes the work to the server log once per link (per server process), as one ASCII line tagged
`SUGGESTED_EXTRA_WORK` with JSON: `link` (the public page, rebuilt from the link's parts), `wikidata_id` (from the
link, else from the sources lookup), `artist`, `title`, `date` (the link's year, else Wikidata's inception), `image_url`
(the Commons file page of the item's image, P18, when Wikidata records one) and `in_index` (the index row's artwork ID
when the work is already in the index). Nothing about the viewer or the upload is logged. To add them to the curated
list, paste the log text (on Streamlit Cloud: "Manage app" → the log) into a file or stdin of
`scripts/import_suggested_works.py`: it finds the tagged lines among the others, leaves out works already in the index,
rows without a Wikidata ID, image URL, artist, title or year (each with its reason), and duplicates (the same QID
twice in the paste or already in the list), and appends the rest to `scripts/extra_works.csv` after checking the
result with `add_extra_works.read_list` (`--dry-run` only reports). Then run `scripts/add_extra_works.py` (which checks
each row against Wikidata again), upload the index to Hugging Face and pin it in `CLOUD_INDEX`.

**Links to works already in the index (1.17.0).** A Wikipedia or Wikidata link now gets the index row when the index
has the work: a curated work by its Wikidata QID, a WikiArt work by the item's WikiArt ID (P6002), as a WikiArt link
already did by its slug. Its `SUGGESTED_EXTRA_WORK` line then has `in_index` set (1.16.0 logged `in_index=""` for a
Wikidata link to the curated Manievich), its sources use the linked item directly, and Level 2 says "This work is
already in the image index (117,713 works), but your image did not match it closely enough to be identified
automatically: similarity 0.812, 0.95 needed." (zh-TW 「此作品已收錄於圖像索引……相似度 0.812，需要 0.95。」), the
similarity being the upload's own to that work. An upload the index does not identify also writes its scores to the
server log: `identification: not identified (threshold) best=0.874 gap=0.031 top=<artwork ID>=0.874 …` (the 3 most
similar works; no image or file name), so a miss can be reproduced later.

**"Probably: <title> (not verified)" (1.18.0).** An upload the index does not confirm (below 0.95) whose most similar
work is at least `PROBABLE_MIN` = 0.88 similar and at least `PROBABLE_GAP` = 0.05 ahead of the next *different* work
(`icon.probable`) is shown as a suggestion. The card shows the work's title, artist and date with the badge "Probably
(not verified)" (zh-TW 「可能是（未經核實）」). Level 2 has one sentence giving the similarity and the gap, then that
work's sources: all of them, in the usual order, link-checked, with its WikiArt page. No AI text is written about it,
and the download record says "Probably … (not verified; similarity 0.910)". With the AI opt-in, the identification
request runs as for any candidate:
- the model picks that work below "high": the suggestion stays, and "How this was found" adds the model's agreement;
- "high": the work is identified as before, and the AI analysis runs;
- the model picks another work or none: the upload is "Not identified", and "How this was found" says the model
  rejected the suggestion;
- the request fails: the suggestion is shown as it is without the AI.

*False positives, measured 2026-12-19.* The sample was 600 paintings with an image on Wikidata and no WikiArt ID
(P6002), 200 each from the Nationalmuseum, the SMK and the Rijksmuseum (random seed 1). They were fetched from Commons
at 800 px; 503 decoded, and the other 97 were rate-limit pages. Each was scored as the app does (local index, 117,713
works). The rule (≥0.88, gap ≥0.05, below 0.95) fired on 15 of the 503 (3.0%). Wikidata's missing WikiArt ID does not
mean WikiArt lacks the work, though: when checked side by side, 12 of the 15 fires were the same painting as the
index's top-1, and 7 more paintings were confirmed outright (≥0.95, all correct). The 3 wrong suggestions were Roslin's
*Flora*, which matched Vigée Le Brun's *Flora*, and two Dahl landscapes (*Winter Landscape near Vordingborg*, *Eruption
of Vesuvius*), which matched other versions of the same compositions by Dahl. That is 3 of about 484 paintings truly
not in the index (0.6%), under the 3% limit, so the thresholds were kept. Stricter settings, counting all fires among
the 503: 0.90/0.05 → 13, 0.92/0.05 → 8, 0.88/0.10 → 3. In the earlier synthetic photo-copy test (600 index works,
mild degradation), the rule fired on 270 of the 471 copies that 0.95 missed, and was right on 267.

**Reverse image search (optional, Google Cloud Vision; off).** Not used: no extra paid services (decided
2026-12-18). The code stays and does nothing unless a key is configured; no key is configured. With `GOOGLE_VISION_API_KEY` set (`st.secrets` first, then
the environment), an image the index did not confirm is first sent, after the same opt-in, to Cloud Vision's
`images:annotate` with `WEB_DETECTION` (the same JPEG of at most 1024 px; the key goes in the `x-goog-api-key` header,
never in a URL or the log). The pages that show the image become candidates ahead of the index's near matches, best
first: WikiArt artwork pages (artist, title and year read from the page title "Title, year - Artist - WikiArt.org",
else from the URL's slugs; a WikiArt image file on another site, such as Pinterest, names the work too, and a work
whose WikiArt slug is an ArtEmis ID brings its index row), then museum sites (`MUSEUM_DOMAINS`; the model reads the
page title), then Wikipedia / Wikimedia Commons; at most `WEB_CANDIDATES = 3`. The model confirms one (or none) in the
same identification request; a confirmed hit is labelled "Found by reverse image search (wikiart.org), confirmed by
AI", then goes through the Wikidata check and the cited Level 2/3 flow. The page found (WikiArt or museum) is itself
a cited document, so a work Wikidata does not know still has a source. Answers are cached per image (memory only,
successful ones). No key, an HTTP or API error, or a timeout (`VISION_TIMEOUT = 20` s) skips the step quietly (a
log line with the status only); the identification then works as without it. The opt-in label and note, the upload
notice and the About page add that the image also goes to Google. Google's Vision data-usage FAQ (last updated
2026-12-10): online requests are processed in memory and not persisted to disk; the content is not used to train or
improve Cloud Vision; some request metadata (time, size) is logged temporarily. Cost (cloud.google.com/vision/pricing, checked
2026-12-18): Web Detection's first 1,000 images a month are free, then US$3.50 per 1,000; one request per image,
then the cache.

The analysis prompt for an AI-identified work says how it was identified (`ID_NOTE`); for an index match it is
unchanged. If the identification request fails (rate limit, billing, …) the analysis is not requested and the note
says why. Identifications are cached like answers (image SHA-256, model, `ID_VERSION`, a hash of the prompt with
candidates and language; at most 256, memory only). Example: Michelangelo's *The Creation of Adam* (the fresco panel)
is not among the 94 Michelangelo works in the index; a cropped web copy scores 0.841 against *Creation of the Sun and
Moon*, 0.838 against *God Dividing Land and Water* and 0.826 against Correggio's *Vision of St John in Patmos*, so
these three are candidates. Checked 2026-12-18 on :8501 (English and Chinese): Haiku rejected all three, named the
work (about 170 output tokens), and Wikidata confirmed it (Q500242), so Level 2/3 cite its Wikidata, Iconclass
(71A311) and Wikipedia records and Level 3 asks the biblical questions. An
unrecognised image gets only attribute-based hypotheses labelled "unconfirmed", and no Level 3 draft. The answer is
not part of the JSON download. The privacy notices (upload box, About page, the box itself) name the provider
actually configured.

**Cost guards.** `MAX_OUTPUT_TOKENS = 800` per answer (Level 2 and the Level 3 draft together; a longer answer is
cut off and labelled so), with thinking off (`THINKING`) so the whole budget goes to the answer. The image is
downscaled to at most `IMAGE_MAX_PX = 1024` px. Prompt caching: the breakpoint is on the image, so the cached prefix
is the system prompt plus the image; the system prompt alone (about 450 tokens) is below Haiku 5.5's 512-token
minimum and would not be cached on its own. Answers are cached in memory (this process, shared by all sessions,
never on disk, at most 256) under the image's SHA-256, provider, model, `PROMPT_VERSION` and a hash of the prompt
(language, sources, Level 1), and each session also keeps its own answer, so reruns, a second viewer or a reload
asking the same thing are not billed again. Failures are not cached (asked again next time), nor is an answer built
while a source was unavailable; a cut-off answer is cached (asking again would most likely be cut off again). Bump
`PROMPT_VERSION` after changing the prompt (the cache holds the model's raw text; the post-checks run on it
afterwards). The SDK retries 429, 5xx, 529 and connection errors once (`MAX_RETRIES`), with backoff. Each answer's
token counts (input, cache read and write, output) are logged at INFO level, without the prompt or the answer.

**Errors.** A failed request never stops the page: it shows a short note in the page language and the HTTP status
and error type, for example "(details: HTTP 402 billing_error)", then the facts from the sources. Errors are
classified by status, `error.type` and `error.details.error_code` (never by message text): 401/403 a rejected key;
402, `billing_error` or a `*_spend_limit_reached` code (a 429 when the organisation's spend limit is reached) the
account is out of credit or at its limit; 429 too many requests; 500/529 overloaded; a refusal (`stop_reason`
`refusal`) the model declined. They are logged to stderr with the status, error type and request ID only, never
the key or the prompt. Without the `anthropic` package the box still works and reports a service error.

**Privacy.** The opt-in's "Details" text says what is sent and that, under Anthropic's commercial terms, API inputs and outputs
are not used for training by default and are deleted within 30 days unless Anthropic must keep them longer (for
example to enforce its Usage Policy, or by law); checked 2026-12-18 on privacy.claude.com ("Is my data used for
model training?", "How long do you store my organization's data?"). Re-check before a study.

**WikiArt links.** The index stores no WikiArt URL; the ArtEmis ID is WikiArt's artist slug and image file name,
which is the artwork's page address for 20 of 20 random index entries. File names ending in `(n)` (1,693 entries,
second images with the same name) have no derivable page address (`-n` opened for 3 of 10), so they link to the
artist's WikiArt page, labelled as such. When Wikidata links the artwork, its WikiArt ID (P6002) gives the real page.

**The key.** Locally, copy `app/.streamlit/secrets.toml.example` to `app/.streamlit/secrets.toml` (the repository
root's `.streamlit` is a link to `app/.streamlit`, so `streamlit run app/streamlit_app.py` from the root reads it)
and fill in the key. On Streamlit Community Cloud, paste the same line into the app's **Settings → Secrets**.
`secrets.toml` is gitignored and `app/package.sh` deletes it from the bundle.

```toml
ANTHROPIC_API_KEY = "sk-ant-..."   # the opt-in AI analysis (Claude)
# GOOGLE_VISION_API_KEY = "AIza..." # optional: reverse image search (Google Cloud Vision) after the same opt-in
# ICON_LLM_ENABLED = "off"         # keep the key, switch the AI analysis off
# ICON_SOURCES = "off"             # on by default: Level 2 looks up published sources (never the image)
# ICON_MATCH_THRESHOLD = 0.95
# ICON_MATCH_MARGIN = 0.02
```

The human-evaluation study (`study/study_app.py`) is a separate app and never shows the AI analysis.

## Notes

- **Emotions are subjective.** The model learned the distribution of answers from ArtEmis annotators.
  It cannot know how a particular viewer will feel.
- **Anger is unreliable.** Test F1 for anger is about 0.12, because anger is rarely the majority
  answer.
- **The attention maps are not validated explanations.** They show model attention over the centre
  square that CLIP sees.
- **Reproducibility.** On the evaluation GPU, the app reproduces the saved validation logits of every
  seed to within 1e-4. On CPU the logits differ by up to about 3e-4 (probabilities by under 1e-5),
  with the same top classes. The cause is fp32-on-CPU vs TF32-on-GPU arithmetic in CLIP, made
  visible by the float16 feature cache.

Research context: NTCU TEEP project. Author: Nawazish Hussain.
