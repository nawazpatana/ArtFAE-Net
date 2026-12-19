"""ArtFAE-Net bilingual demo (English / 繁體中文).

run:  streamlit run app/streamlit_app.py                        (full: live inference, needs torch + weights)
      APP_MODE=gallery streamlit run app/streamlit_app.py       (gallery: the 12 precomputed examples, no torch)
      APP_MODE=cloud_live streamlit run app/streamlit_app.py    (Streamlit Cloud: precomputed examples + live
                                                                 CPU inference for uploads, CLIP vision tower only)

APP_MODE comes from the environment, else from Streamlit secrets, else "cloud_live" on Streamlit Community Cloud
(app/cloud_env.py: also when this file is the deployed main file), else "full". In gallery mode torch,
transformers and CLIP are never imported and uploads are disabled. In gallery and cloud_live the examples'
results come from app/assets/precomputed/gallery.json (app/precompute_gallery.py). Uploads (full, cloud_live)
are decoded in memory (core.load_upload); they are never written to disk, and file names are not logged.
"""
import base64
import copy
import dataclasses
import datetime
import hashlib
import io
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_env  # noqa: E402  (standard library only: first, before anything can import huggingface_hub)

CLOUD_DEFAULT_MODE = cloud_env.apply()  # Streamlit Cloud with this file as main file: cloud_live, no hf_xet

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402
from urllib.parse import urlsplit  # noqa: E402

import core  # noqa: E402  (torch-free; puts the repository's src/ on sys.path)
import i18n  # noqa: E402
import ui  # noqa: E402
import visual  # noqa: E402  (torch-free: palette, aesthetic properties, map comparison)
import iconography as icon  # noqa: E402  (torch-free: artwork identification, sources, the opt-in LLM analysis)
import guided  # noqa: E402  (torch-free: Level 3 answer choices)
import interpretation as interp  # noqa: E402  (torch-free: "Download my interpretation", PDF / text)

APP_MODE = core.app_mode(st.secrets, default=CLOUD_DEFAULT_MODE)
GALLERY = APP_MODE == "gallery"          # examples only, torch-free
CLOUD_LIVE = APP_MODE == "cloud_live"    # examples precomputed, uploads live on CPU
PRECOMPUTED = GALLERY or CLOUD_LIVE      # the examples' results come from gallery.json
UPLOADS = not GALLERY

# Errors behind the friendly "error_image" / "error_model" messages go to stderr with their traceback (the Streamlit
# Cloud log), never to the page. One handler, even though Streamlit re-executes this script on every interaction.
# The handler is on the parent "artfae" logger, so artfae.app and artfae.iconography (source and model errors, the
# Claude token counts) both reach it.
_ROOT_LOG = logging.getLogger("artfae")
if not _ROOT_LOG.handlers:
    _h = logging.StreamHandler(sys.stderr)
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    _ROOT_LOG.addHandler(_h)
    _ROOT_LOG.setLevel(logging.INFO)
    _ROOT_LOG.propagate = False
LOG = logging.getLogger("artfae.app")
if GALLERY:
    import core as inf  # noqa: E402  (same helper names as inference, without torch)
else:
    import inference as inf  # noqa: E402
if PRECOMPUTED:
    import gallery as precomputed  # noqa: E402  (not "gallery": that name is the gallery section below)

EMOS = inf.EMOTIONS
GROUPS = {
    "group_luminance": ["luminance", "value", "dark", "bright"],
    "group_colour": ["red", "green", "blue", "saturation", "saturation_var", "warm", "cool", "hue_sin", "hue_cos"],
    "group_contrast": ["luminance_std", "contrast_p95_p05"],
    "group_edges": ["edge_density", "edge_tl", "edge_tr", "edge_bl", "edge_br"],
}
SHARES = {"warm", "cool", "dark", "bright", "edge_density", "edge_tl", "edge_tr", "edge_bl", "edge_br",
          *(f"hue_bin_{i}" for i in range(8))}

st.set_page_config(page_title=i18n.t("en", "app_title"), layout="wide", initial_sidebar_state="auto")
ss = st.session_state
ss.setdefault("lang", "en")
ss.setdefault("page", "analyse")
ss.setdefault("source", None)
ss.setdefault("model", inf.MODES[0])  # r1 = default
ss.setdefault("prior", False)  # optional prior correction, R1 only, off by default
ss.af_run = ss.get("af_run", 0) + 1  # counts script runs: a deferred download waits for the run its click starts
L = ss.lang  # the header pill (key "lang") updates this before the rerun starts
tr = lambda key, **kw: i18n.t(L, key, **kw)  # noqa: E731
emo = lambda e: i18n.emotion(L, e)  # noqa: E731
M = ui.mode(getattr(st.context.theme, "type", None))


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def engine():
    with icon.timed("engine_load", app_mode=APP_MODE):
        if CLOUD_LIVE:  # ~1.5 GB: CLIP vision tower (fp32, CPU) + the 10 heads; shared by all sessions
            return inf.load_engine(device="cpu", vision_only=True)
        return inf.load_engine()


@st.cache_data(show_spinner=False)
def assets():
    return inf.load_json("attr_percentiles.json"), inf.load_examples(), inf.load_json("results.json")


@st.cache_data(show_spinner=False, max_entries=64)
def analyse_bytes(data: bytes, mode: str, prior: bool, app_mode: str = APP_MODE) -> dict:  # app_mode: cache key
    if PRECOMPUTED and (GALLERY or precomputed.has(data)):
        return precomputed.result(data, mode=mode, prior_correction=prior)
    r = inf.predict(engine(), core.load_upload(data), mode=mode, prior_correction=prior)
    icon.TIMING.info("timing clip_embed %.2f s", r.get("seconds_encode", float("nan")))
    icon.TIMING.info("timing heads %.2f s mode=%s", r["seconds"] - r.get("seconds_encode", 0.0), mode)
    return r


def needs_engine(data: bytes) -> bool:
    return not (PRECOMPUTED and (GALLERY or precomputed.has(data)))


@st.cache_data(show_spinner=False)
def thumb_uri(path: str) -> str:
    return ui.img_data_uri(inf.load_image(path), max_side=520, quality=82)


@st.cache_data(show_spinner=False, max_entries=16)
def artwork_uri(data: bytes) -> str:
    return ui.img_data_uri(core.load_upload(data), max_side=1200)


def file_bytes(path) -> bytes:
    return Path(path).read_bytes()


PCT, EXAMPLES, RESULTS = assets()


@st.cache_data(show_spinner=False)
def assets2():  # second feedback round: aesthetic-property percentiles, example metadata (both torch-free)
    return core.load_json("aesthetic_percentiles.json"), core.load_json("examples/metadata.json")


AES_PCT, METADATA = assets2()


@st.cache_data(show_spinner=False, max_entries=32)
def visual_live(data: bytes) -> dict:
    img = core.load_upload(data)
    return {"palette": visual.palette(img), "aesthetic": visual.aesthetic_measures(img)}


def visuals(data: bytes, r: dict) -> dict:
    """Palette and aesthetic properties: precomputed for the gallery examples (gallery.json), else computed here."""
    if r.get("palette") is not None:
        return {"palette": r["palette"], "aesthetic": r["aesthetic"]}
    return visual_live(data)


# ---------------------------------------------------------------- iconography (Panofsky levels 2 and 3)
ICON_THRESHOLD = icon.threshold(st.secrets)
ICON_MARGIN = icon.margin(st.secrets)  # top-1 must beat the nearest different artwork by this much
VISION_KEY = icon.vision_key(st.secrets)  # Google Cloud Vision: reverse image search after the opt-in (optional)
ICON_PROVIDER = icon.provider(st.secrets)  # Claude with ANTHROPIC_API_KEY (unless ICON_LLM_ENABLED is off); else template
ICON_LLM = ICON_PROVIDER.name != "template"
ICON_SOURCES = icon.sources_enabled(st.secrets)  # ICON_SOURCES: Level 2 source lookup, on by default (no tickbox)


ICON_INDEX = icon.index_mode(st.secrets)  # ICON_INDEX: auto (default), local, hub or off
INDEX_WAIT = 180  # seconds an upload waits for the index still being downloaded; then "not recognised" this time


def _load_index(app_mode: str, mode: str):
    t = __import__("time").monotonic()
    LOG.info("artwork index: loading started (app_mode=%s ICON_INDEX=%s)", app_mode, mode)
    try:
        idx = icon.index_for(app_mode, mode, clip=f"{inf.CLIP_MODEL}@{inf.CLIP_REVISION}")
    except Exception:  # noqa: BLE001  (never take the page down: no index means "not recognised")
        LOG.exception("artwork index: loading failed (app_mode=%s ICON_INDEX=%s)", app_mode, mode)
        return None
    LOG.info("artwork index: %s (app_mode=%s ICON_INDEX=%s, %.1f s)",
             f"{len(idx):,} artworks, fields {','.join(idx.fields)}" if idx is not None else "none",
             app_mode, mode, __import__("time").monotonic() - t)
    return idx


@st.cache_resource(show_spinner=False)
def icon_index_job(app_mode: str, mode: str):  # the arguments are the cache key
    """Started once per server process, at the first page view (Cloud startup): the artwork index is downloaded and
    loaded in a background thread, so the page does not wait for it. None in gallery mode or with ICON_INDEX=off."""
    if app_mode == "gallery" or mode == "off":
        return None
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1, thread_name_prefix="artwork-index")
    job = pool.submit(_load_index, app_mode, mode)
    pool.shutdown(wait=False)
    return job


def icon_index(app_mode: str):
    """The artwork index, or None: then every upload is "not recognised". Full mode: app/assets/wikiart_index.npz
    (built locally) when present; cloud_live (Streamlit Cloud), or full mode without it: the compact Cloud index
    from the Hugging Face dataset pinned in icon.CLOUD_INDEX (~171 MB file; embeddings and metadata memory-mapped
    from icon.index_cache_dir(), so the kernel can reclaim them). Gallery examples are known by their artwork ID and need no index."""
    job = icon_index_job(app_mode, ICON_INDEX)
    if job is None:
        return None
    if job.done():
        return job.result()
    try:  # only right after a (re)start: the download started at the first page view and is not finished yet
        with icon.timed("index_wait"), st.spinner(tr("icon_index_loading")):
            return job.result(timeout=INDEX_WAIT)
    except Exception:  # noqa: BLE001  (still downloading after INDEX_WAIT)
        LOG.warning("artwork index: not ready after %d s; this upload is not identified", INDEX_WAIT)
        return None


icon_index_job(APP_MODE, ICON_INDEX)  # start the download / load now (once per process), not at the first upload


@st.cache_resource(show_spinner=False)
def icon_subjects():
    """The curated Iconclass subjects with their CLIP text embeddings (small; every APP_MODE), or None. Gallery mode has
    no CLIP (and no uploads): there the list only gives the Chinese names of Iconclass notations."""
    clip = f"{inf.CLIP_MODEL}@{inf.CLIP_REVISION}" if hasattr(inf, "CLIP_MODEL") else None
    return icon.load_subjects(clip=clip)


@st.cache_data(show_spinner=False)
def example_by_sha() -> dict:
    """SHA-256 of each example file -> its index in EXAMPLES: an upload of an example's exact bytes is that example.
    From gallery.json where it is loaded anyway (gallery, cloud_live), else by hashing the 12 files once."""
    if PRECOMPUTED:
        by_file = {ex["file"]: i for i, ex in enumerate(EXAMPLES)}
        return {e["sha256"]: by_file[f] for f, e in precomputed._data()[0]["examples"].items() if f in by_file}
    return {hashlib.sha256(file_bytes(ex["path"])).hexdigest(): i for i, ex in enumerate(EXAMPLES)}


def icon_sources(art: dict):
    """Sources for a recognised artwork: icon.cached_sources (memory, per artwork, complete lookups only, shared by
    all sessions of this process). Called when Level 2 is shown (ICON_SOURCES, on by default). Timed: Wikidata,
    WikiArt and Wikipedia requests (each also logged by host in icon.http_get); about 0 s when cached."""
    with icon.timed("sources"):
        return icon.cached_sources(art)


def viewer_link(url: str):
    """The viewer's "Know the artwork?" link, resolved once per link in this session (icon.resolve_link)."""
    memo = ss.setdefault("icon_links", {})
    if url not in memo:
        if icon.link_kind(url):
            with st.status(tr("icon_prog_link"), expanded=False) as status:
                memo[url] = icon.resolve_link(url, icon_index(APP_MODE))
                status.update(label=tr("icon_prog_done"), state="complete")
        else:  # not one of the accepted sites: nothing is fetched
            memo[url] = icon.resolve_link(url)
    return memo[url]


def probable_state(example, ident, aiid) -> tuple:
    """(the "Probably" work or None, the model's confidence when it picked that work or "", the work it rejected or
    None). icon.probable() for an upload nothing identified; with the AI opt-in it stands only if the model picked
    that candidate (a "high" pick identifies it instead, via "candidate"); if the model picked another or none, the
    upload stays "Not identified". A failed AI request is no answer: the suggestion is shown as without the AI."""
    if example is not None or ident.get("recognised"):
        return None, "", None
    cand = icon.probable(ident)
    if cand is None:
        return None, "", None
    if aiid is None or aiid.error:
        return cand, "", None
    if aiid.pointed and aiid.pointed.get("artwork_id") == cand["artwork_id"]:
        return cand, aiid.confidence or "low", None
    return None, "", cand


def probable_sources(prob: dict) -> tuple:
    """The "Probably" work's sources, all listed (no text cites them), in the usual order, dead links left out.
    Titles and artists only are looked up (as for any index work); never the image."""
    src = icon_sources(prob) if ICON_SOURCES else icon.Sources()
    docs = [d for d in src.items if d.kind != "level1"]
    every = [icon.Segment("", list(range(len(docs))))]
    page = wikiart_page(None, {"recognised": True, "artwork": prob})  # its WikiArt page, always listed
    extra = icon.Source("wikiart", tr("icon_source"), page, "") if page else None
    return icon.number_sources(docs, [every], extra, icon.check_links)


def probable_how(prob, conf: str, rejected) -> str:
    """"How this was found" for the "Probably" step: why it is suggested (and the model's agreement), or why not."""
    t, mn, g = f"{ICON_THRESHOLD:.2f}", f"{icon.PROBABLE_MIN:.2f}", f"{icon.PROBABLE_GAP:.2f}"
    w = prob or rejected
    if not w:
        return ""
    who = ui.caption_text(w.get("artist") or "", w.get("title") or tr("untitled"), w.get("year") or "")
    if rejected:
        return ui.caption(tr("icon_probable_rejected", who=who, score=f"{w['score']:.3f}", model=ICON_PROVIDER.model))
    out = ui.caption(tr("icon_probable_how", who=who, score=f"{w['score']:.3f}", gap=f"{w['gap']:.3f}", t=t, min=mn, g=g))
    if conf:
        out += ui.caption(tr("icon_probable_ai", model=ICON_PROVIDER.model, conf=tr("icon_conf_" + conf)))
    return out


def link_index_score(r: dict, art: dict) -> float | None:
    """A viewer's link named a work that is in the index: the upload's similarity to that very work, else None."""
    index = icon_index(APP_MODE)
    pos = icon.index_position(index, art.get("artwork_id") or "")
    g = r.get("embedding")
    if pos is None or g is None:
        return None
    q = np.asarray(g, np.float32).reshape(-1)
    if q.shape[0] != index.embeddings.shape[1]:
        return None
    return float(np.asarray(index.embeddings[pos], np.float32) @ (q / (np.linalg.norm(q) or 1.0)))


def suggest_extra_work(art: dict) -> None:
    """A work the viewer's link identified, to the server log as SUGGESTED_EXTRA_WORK (icon.log_suggested_work; once
    per link per process): a candidate for scripts/extra_works.csv. Its Wikidata item from the link, else from the
    sources lookup (cached: Level 2 uses the same answer); its image from Wikidata. No lookup when sources are off."""
    qid = art.get("link_qid") or art.get("qid")
    if not qid and ICON_SOURCES:
        qid = icon_sources(art).qid
    icon.log_suggested_work(art, qid, icon.http_get if ICON_SOURCES else None)


def artist_guess_of(example, ident) -> dict | None:
    """The artist guess (icon.artist_guess) for an upload that nothing identified, else None."""
    if example or ident.get("recognised"):
        return None
    return ident.get("artist_guess")


def artist_sources(g: dict) -> list:
    """[(title, url)] for an artist guess: the artist's Wikipedia article (zh-TW when there is one, in Chinese) and
    Wikidata item, found by WikiArt artist ID (only the artist ID is sent); else the WikiArt artist page. Looked up
    once per artist in this session, also when Wikidata does not answer (no retry on every rerun)."""
    memo = ss.setdefault("icon_artist", {})
    if g["artist_slug"] not in memo:
        page = None
        if ICON_SOURCES:
            try:
                page = icon.artist_page(g["artist_slug"])
            except Exception as e:  # noqa: BLE001  Wikidata unreachable: the WikiArt artist page instead
                LOG.warning("artist page: Wikidata lookup failed (%s)", type(e).__name__)
        memo[g["artist_slug"]] = page
    page, name = memo[g["artist_slug"]], g["artist"]
    if not page:
        return [(tr("icon_artist_src_wikiart", artist=name), f"https://www.wikiart.org/en/{g['artist_slug']}")]
    wp = page["zhwiki"].replace("/wiki/", "/zh-tw/", 1) if L == "zh" and page["zhwiki"] else page["enwiki"]
    return ([(tr("icon_artist_src_wp", artist=name), wp)] if wp else []) + \
        [(tr("icon_artist_src_wd", artist=name, qid=page["qid"]), page["wikidata"])]


def icon_lookup(ident: dict, key: str):  # key: the image's, plus the viewer's link if any
    """The works Level 2 reports on, with their sources: the identified artwork, else the CLIP top-k most similar
    WikiArt works. Looked up once per image (session memory); called when Level 2 is shown (no tickbox).
    -> (works [(row, Sources, similar)], failed source names)."""
    memo = ss.setdefault("icon_src", {})
    if key not in memo:
        arts = [(ident["artwork"], False)] if ident["recognised"] else [(n, True) for n in ident.get("neighbours") or []]
        works = []
        if arts:
            with st.status(tr("icon_prog_sources"), expanded=False) as status:
                works = [(a, icon_sources(a), similar) for a, similar in arts]
                status.update(label=tr("icon_prog_done"), state="complete")
        memo[key] = (works, list(dict.fromkeys(f for _, w, _ in works for f in w.failed)))
    return memo[key]


def subjects_html(subs, heading: bool = True) -> str:
    """The upload's possible subjects (CLIP zero-shot): rank, label (not verified), the Iconclass code as plain text,
    a "See examples" link (Wikidata paintings recording the subject, with Commons images) and the raw CLIP
    similarity. heading=False inside the expander (its label is the heading)."""
    if not subs:
        return ""

    def item(rank, sub, sim):
        label = sub[L if L in ("en", "zh") else "en"]
        link = (f' · <a href="{ui.esc(icon.examples_url(sub["wikidata"], L))}" target="_blank" rel="noopener" '
                f'title="{ui.esc(tr("icon_subj_examples_x", label=label))}">{ui.esc(tr("icon_subj_examples"))}</a>'
                ) if sub.get("wikidata") and hasattr(icon, "examples_url") else ""
        return (f'<li>{ui.esc(tr("icon_subj_item", rank=rank, label=label))} · '
                f'<span class="af-subj-code" title="{ui.esc(sub["iconclass"])}">Iconclass {ui.esc(sub["notation"])}</span>'
                f'{link} · {ui.esc(tr("icon_subj_score", score=f"{sim:.2f}"))}</li>')
    items = "".join(item(rank, sub, sim) for rank, (sub, sim) in enumerate(subs, 1))
    n = len(icon_subjects().rows)
    within = getattr(icon, "SUBJECT_WITHIN", 0.04)  # an old module still in memory must not crash the page
    head = f'<div class="af-section">{ui.esc(tr("icon_subj_h"))}</div>' if heading else ""
    return (head + f'<ul class="af-subjects">{items}</ul>'
            f'<p class="af-subj-rank" style="margin:.1rem 0">'
            f'{ui.esc(tr("icon_subj_rank", n=n, d=f"{within:.2f}"))}</p>'
            f'<p class="af-muted" style="margin:.1rem 0 .4rem 0">{ui.esc(tr("icon_subj_x", n=n))}</p>')


def guided_group(example, subs, notations) -> tuple[str, str]:
    """(question group, why): the Iconclass notation Wikidata records for the identified work, else the gallery
    example's WikiArt genre, else the upload's most likely possible subject, else general questions."""
    for n in notations:
        g = icon.subject_group(n)
        if g != "general":
            return g, tr("icon_q_basis_iconclass", n=n)
    if example:
        genre = METADATA.get(example["file"], {}).get("genre", "")
        if genre in icon.GENRE_GROUPS:
            return icon.GENRE_GROUPS[genre], tr("icon_q_basis_genre", genre=i18n.genre(L, genre))
    if subs:
        top = subs[0][0]
        return top["group"], tr("icon_q_basis_subject", label=top[L if L in ("en", "zh") else "en"])
    return "general", ""


def question_widgets(group: str, key: str) -> list:
    """The three guided questions as choices: radio buttons (one answer) or chips (any number), each with "Not sure"
    and "Other…" (a text field for the person's own answer). Answers are kept per image in session memory.
    -> [(question, [chosen answer labels])] for the download."""
    out = []
    for qid in guided.question_ids(group):
        q = tr(f"icon_q_{qid}")
        many = guided.multiple(qid)
        st.markdown(f'<p class="af-qtext">{ui.esc(q)}<span>{ui.esc(tr("icon_q_many" if many else "icon_q_one"))}</span></p>',
                    unsafe_allow_html=True)
        k = f"icon_q_{key}_{qid}"
        fmt = lambda a, qid=qid: guided.label(qid, a, L)  # noqa: E731
        if many:
            value = st.pills(q, guided.options(qid), selection_mode="multi", format_func=fmt, key=k,
                             label_visibility="collapsed")
        else:
            value = st.radio(q, guided.options(qid), index=None, format_func=fmt, key=k, horizontal=True,
                             label_visibility="collapsed")
        picked = [] if value is None else [value] if isinstance(value, str) else list(value)
        other = ""
        if guided.OTHER in picked:
            other = st.text_input(tr("icon_q_other_box"), key=f"icon_qo_{key}_{qid}", max_chars=300)
        out.append((q, guided.chosen(qid, value, other or "", L)))
    return out


def plain_segments(segments, nums: dict) -> list:
    """Level 2 sentences as plain text with their [n] references (the download): the numbers shown on the page
    (number_sources), so they match the download's source list; a source left out cites nothing."""
    out = []
    for seg in segments:
        text = seg.text.strip()
        if getattr(seg, "label", None):
            text = f'{tr(f"icon_f_{seg.label}")}: {text}'
        out.append(text + "".join(f"[{nums[i]}]" for i in seg.cites if i in nums))
    return out


def recorded_genre(works) -> str:
    """The genre Wikidata records for the identified work (its "genre" statement, first value), else "". The index
    has no genre (WikiArt's folders give the style only); gallery examples have theirs in metadata.json."""
    if not works or works[0][2]:  # nothing looked up, or similar works only
        return ""
    for src in works[0][1].items:
        if src.kind == "wikidata":
            for line in src.text.splitlines():
                if line.startswith("genre: "):
                    return line[len("genre: "):].split("; ")[0].strip()
    return ""


def wikiart_page(example, ident) -> str:
    """The work's WikiArt page: the example's metadata source, else the identified work's URL from the index."""
    if example:
        return METADATA[example["file"]].get("source", "")
    a = ident.get("artwork") if ident.get("recognised") else None
    if a and not a.get("artwork_id") and a.get("found_kind") == "wikiart":  # found by reverse image search
        return a.get("found_url") or ""
    if not a or not (a.get("url") or a.get("artwork_id")):  # none, or named by the AI model (not in the index)
        return ""
    if icon.curated_qid(a):  # from the curated list: not on WikiArt (its URL is the Wikidata item)
        return ""
    return a.get("url") or icon.wikiart_url(a["artwork_id"])[0]


def similar_works_html(ident) -> str:
    """An unidentified upload: the index's most similar WikiArt works, each with its similarity and WikiArt link,
    under "Visually similar works (not this artwork)": never called or cited as sources."""
    this = (ident.get("artwork") or {}).get("artwork_id") if ident.get("recognised") else None
    near = [n for n in ident.get("neighbours") or [] if not this or n.get("artwork_id") != this]  # never itself
    if not near:
        return ""
    items = "".join(
        f'<li><a href="{ui.esc(n.get("url") or icon.wikiart_url(n["artwork_id"])[0])}" target="_blank" rel="noopener">'
        f'{ui.esc(ui.caption_text(n.get("artist") or "", n.get("title") or tr("untitled"), n.get("year") or ""))}</a>'
        f' · {ui.esc(tr("icon_sum_similar_score", score=f"{n["score"]:.3f}"))}</li>' for n in near)
    return (f'<p class="line">{ui.esc(tr("icon_sum_similar"))}</p>'
            f'<ol class="af-similar">{items}</ol>')


def summary_parts(example, ident, wd_genre: str = ""):
    """(title, artist · date, [style, genre], one line on what it is) for the Level 2 card; None when unidentified.
    wd_genre: the genre Wikidata records for an identified upload (recorded_genre)."""
    if example:
        m = METADATA[example["file"]]
        title, artist, year, style, genre = (m["title"], m["artist"], m.get("date", ""), m.get("style", ""),
                                             m.get("genre", ""))
    elif ident.get("recognised") and ident.get("artwork"):
        a = ident["artwork"]
        title, artist, year, style, genre = (a.get("title") or tr("untitled"), a.get("artist") or "",
                                             str(a.get("year") or ""), a.get("style") or "", wd_genre)
    else:
        return None
    who = " · ".join(x for x in (artist, i18n.date(L, year) if year else "") if x)
    tags = [i18n.style(L, style) if style else "", i18n.genre(L, genre) if genre else ""]
    return title, who, [t for t in tags if t], interp.summary_line(L, title, artist, year, style, genre)


def interpretation_record(r, V, example, ident, data, summary, facts, listed, answers, text) -> interp.Record:
    """Everything the download holds, in the page language. Kept in session state (this session only) so the tests
    can check it; never written to disk or logged."""
    line = summary[3] if summary else ""
    if example:
        m = METADATA[example["file"]]
        art = [(tr("icon_title"), m["title"]), (tr("icon_artist"), m["artist"])]
        art += [(tr("icon_date"), i18n.date(L, m["date"]))] if m.get("date") else []
        art += [(tr("icon_style"), i18n.style(L, m["style"]))] if m.get("style") else []
        art += [(tr("icon_genre"), i18n.genre(L, m["genre"]))] if m.get("genre") else []
    else:
        art = [(tr("dl_upload"), uploaded()["name"] if uploaded() else "")]
        w = ident.get("artwork") if ident.get("recognised") else None
        if w:
            art += [(tr("icon_title"), w.get("title") or tr("untitled")), (tr("icon_artist"), w.get("artist") or "")]
            art += [(tr("icon_date"), i18n.date(L, str(w["year"])))] if w.get("year") else []
            art += [(tr("icon_style"), i18n.style(L, w["style"]))] if w.get("style") else []
            who = ui.caption_text(w.get("artist") or "", w.get("title") or tr("untitled"), w.get("year") or "")
            via = ident.get("via")
            if via == "candidate":
                line_id = tr("icon_ai_id_candidate", who=who) + f' ({ident["score"]:.3f})'
            elif via == "ai":
                line_id = tr("icon_ai_id_checked" if ident.get("verified") else "icon_ai_id_unverified", who=who)
            elif via == "web":
                line_id = tr("icon_ai_id_web", site=w.get("found_site") or "", who=who)
            elif ident.get("score") is not None:
                line_id = tr("icon_match", who=who, score=f'{ident["score"]:.3f}')
            else:
                line_id = tr("icon_match_exact", who=who)
            art.append((tr("dl_ident"), line_id))
        else:
            prob = ident.get("probable")  # set by the Level 2 code (probable_state)
            g = None if prob else artist_guess_of(example, ident)
            if prob:
                who = ui.caption_text(prob.get("artist") or "", prob.get("title") or tr("untitled"), prob.get("year") or "")
                line_p = tr("icon_probable_dl", who=who, score=f"{prob['score']:.3f}")
            else:
                line_p = tr("icon_artist_guess", artist=g["artist"]) if g else tr("icon_not_recognised")
            art.append((tr("dl_ident"), line_p))
        if data is not None:
            art.append((tr("dl_sha"), hashlib.sha256(data).hexdigest()))
    a = dict(zip(inf.NAMES, r["attrs"]))
    order = sorted(range(len(EMOS)), key=lambda i: -r["probs"][i])
    attrs = ("；" if L == "zh" else "; ").join(f"{i18n.attribute(L, k)} {fmt_value(k, a[k])}" for k in KEY_ATTRS)
    level1 = [(tr("icon_l1_palette"), join_list(f'{c["hex"]} {c["share"] * 100:.0f}%' for c in V["palette"])),
              (tr("icon_l1_attrs"), i18n.description(L, r["description"])
               + (f"（{attrs}）" if L == "zh" else f" ({attrs})")),
              (tr("icon_l1_expr"), join_list(f"{emo(EMOS[i])} {r['probs'][i] * 100:.1f}%" for i in order))]
    sources = list(listed)  # [(title, url)]: Level 2's numbered list, in its order
    url = wikiart_page(example, ident)
    if url and url not in {u for _, u in sources}:
        sources.append((tr("icon_source"), url))
    return interp.Record(lang=L, made=datetime.date.today().isoformat(), artwork=art, summary=line,
                         level1=level1, facts=facts, sources=sources, answers=answers, text=text, footer=tr("footer"))


def session_reader():
    """get(key, default) on this session's state that works outside the script run too (a deferred download runs
    in another thread): the underlying SessionState, read key by key, no iteration and no script-runner hooks."""
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    ctx = get_script_run_ctx()
    state = getattr(getattr(ctx, "session_state", None), "_state", None)
    if state is None:
        return lambda k, default=None: ss.get(k, default)

    def get(k, default=None):
        try:
            return state[k]
        except KeyError:
            return default
    return get


def download_interpretation(rec: interp.Record, group: str, example, data, key):
    """'Download my interpretation': PDF and plain text, both made only when clicked (deferred), from the answers
    and text as they are at the click (interp.latest: a text box commits as the button is pressed). Nothing is
    kept on the server; without fpdf2 only the text file is offered."""
    ss[f"icon_record_{key}"] = rec  # this session only (the tests read it)
    ident = example["artwork_id"].split("/")[-1] if example else hashlib.sha256(data).hexdigest()[:12]
    questions = [(tr(f"icon_q_{qid}"), qid, f"icon_q_{key}_{qid}", f"icon_qo_{key}_{qid}")
                 for qid in guided.question_ids(group)]
    get, run = session_reader(), ss.af_run
    now = lambda: interp.latest(rec, get, f"icon_note_{key}", questions, "af_run", run)  # noqa: E731
    pdf = interp.pdf_available()
    with st.container(key="dl_row", horizontal=True, gap="small", vertical_alignment="center"):  # wraps on a phone
        if pdf:
            st.download_button(tr("dl_pdf"), data=lambda: interp.to_pdf(now()),
                               file_name=interp.file_name(ident, "pdf"), mime="application/pdf", help=tr("dl_help"),
                               key=f"dl_pdf_{key}", on_click="ignore", icon=":material/picture_as_pdf:", type="primary")
        st.download_button(tr("dl_txt"), data=lambda: interp.to_text(now()).encode("utf-8"),
                           file_name=interp.file_name(ident, "txt"), mime="text/plain", help=tr("dl_help"),
                           key=f"dl_txt_{key}", on_click="ignore", icon=":material/description:")
    if not pdf:
        st.caption(tr("dl_no_pdf"))


def provider_label() -> str:
    """The model named in the opt-in label and the Level 2 heading."""
    p = ICON_PROVIDER
    return f"Anthropic Claude, {p.model}" if p.name == "anthropic" else ""


def ai_privacy() -> str:
    """The privacy sentence for the provider actually configured (upload notice and About page)."""
    if ICON_PROVIDER.name == "anthropic":
        return tr("privacy_ai_anthropic") + (" " + tr("privacy_ai_google") if VISION_KEY else "")
    return tr("privacy_ai_template")


def identify(data: bytes, r: dict, example) -> dict:
    """Gallery examples by artwork ID; uploads by CLIP similarity to the index (icon.match)."""
    sha = hashlib.sha256(data).hexdigest() if example is None else None
    if sha in example_by_sha():
        example = EXAMPLES[example_by_sha()[sha]]
    if example is not None:
        return icon.known(example)
    # Once per image in this session: the page calls this twice per run and Streamlit reruns on every click, and
    # each match scans the whole index (117,713 rows). Not kept while the index is still loading.
    memo = ss.setdefault("icon_ident", {})
    k = (sha, ICON_THRESHOLD, ICON_MARGIN)
    if k not in memo:
        index = icon_index(APP_MODE)
        with icon.timed("retrieval", n=len(index) if index is not None else 0):
            out = icon.match(index, r.get("embedding"), ICON_THRESHOLD, ICON_MARGIN)
        if index is None:
            return out
        if not out["recognised"] and out["score"] is not None:  # the server log: enough to reproduce a miss later
            LOG.info("identification: not identified (%s) best=%.3f gap=%s top=%s", out["reason"], out["score"],
                     f'{out["gap"]:.3f}' if out["gap"] is not None else "-",
                     " ".join(f'{n["artwork_id"]}={n["score"]:.3f}' for n in out["neighbours"]))
        while len(memo) >= 8:  # the last few images only
            memo.pop(next(iter(memo)))
        memo[k] = out
    return copy.deepcopy(memo[k])  # callers may add fields (e.g. a Wikidata QID) to their copy


def parts(ex):
    return core.example_parts(ex, tr("untitled"))  # curated display title where the slug is wrong


def caption(ex):
    return ui.caption_text(*parts(ex))


UPLOAD_TYPES = core.upload_types() if UPLOADS else []  # + HEIC/HEIF when pillow-heif is installed
FORMATS = ("、" if L == "zh" else ", ").join(["JPG", "PNG", "WebP"] + (["HEIC"] if "heic" in UPLOAD_TYPES else []))
st.markdown(ui.css(M, tr("drop_title"), tr("drop_sub", formats=FORMATS), tr("browse")), unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar: navigation + model
with st.sidebar:
    with st.container(key="nav_box"):
        st.radio(tr("page"), ["analyse", "compare", "about"], format_func=lambda k: tr(f"page_{k}"), key="page")
    with st.container(key="model_box"):
        st.radio(tr("model"), list(inf.MODES), format_func=lambda k: tr(f"model_{k}_plain"), key="model",
                 help="\n\n".join(f"**{tr(f'model_{k}_plain')}**: {tr(f'model_{k}_help')}" for k in inf.MODES))
    st.caption(tr(f"model_{ss.model}_help"))
    if ss.model == "r1":
        with st.expander(tr("advanced")):
            st.checkbox(tr("prior_label"), key="prior", help=tr("prior_help"))
            st.caption(tr("prior_plain"))
    st.divider()
    st.caption(tr("sidebar_note"))

# ---------------------------------------------------------------- header: name, tagline, language pill
with st.container(key="af_header"):
    h1, h2 = st.columns([10, 2], vertical_alignment="center")
    with h1:
        st.markdown(f'<div class="af-brand"><h1>{ui.esc(tr("app_title"))}</h1><p>{ui.esc(tr("app_tagline"))}</p></div>',
                    unsafe_allow_html=True)
    with h2:
        with st.container(key="lang_box"):
            st.radio(tr("language"), list(i18n.LANGS), format_func=i18n.LANG_SHORT.get, key="lang", horizontal=True,
                     label_visibility="collapsed")
    st.markdown('<div class="af-rule"></div>', unsafe_allow_html=True)


def section(title, lead=None):
    st.markdown(f'<div class="af-h2">{ui.esc(title)}</div>' + (f'<p class="af-lead">{ui.esc(lead)}</p>' if lead else ""),
                unsafe_allow_html=True)


def ensure_engine():
    if "engine_ready" not in ss:
        with st.spinner(tr("loading_models")):
            engine()
        ss.engine_ready = True


def run(data: bytes):
    args = (data, ss.model, ss.model == "r1" and bool(ss.prior), APP_MODE)
    if not needs_engine(data):  # precomputed example: nothing to load
        return analyse_bytes(*args)
    ensure_engine()
    with st.spinner(tr("spinner_cloud" if CLOUD_LIVE else "spinner")):
        return analyse_bytes(*args)


def decode_checked(data: bytes, what: str):
    """-> ("ok", image) | ("too_large", None) | ("image", None); the failure is logged (never the file name)."""
    try:
        return "ok", core.load_upload(data)
    except core.UploadTooLarge:
        LOG.warning("upload rejected as too large: source=%s bytes=%d app_mode=%s", what, len(data), APP_MODE)
        return "too_large", None
    except Exception:
        LOG.exception("image decoding failed: source=%s bytes=%d app_mode=%s cwd=%s", what, len(data), APP_MODE,
                      Path.cwd())
        return "image", None


def analyse_checked(data: bytes, what: str):
    """Decode (in memory), then run the model; failures are logged with traceback and reported separately.
    what names the source for the log: an example's file name, or "upload" (an upload's file name is never logged).

    -> ("ok", img, r) | ("too_large", None, None): over 10 MB or 50 megapixels (error_too_large)
                      | ("image", None, None): not decodable as an image (error_image)
                      | ("model", None, None): weights missing, model loading or inference failed (error_model)
    """
    status, img = decode_checked(data, what)
    if status != "ok":
        return status, None, None
    stage = "inference" if not needs_engine(data) or "engine_ready" in ss else "model loading"
    try:
        r = run(data)
    except Exception:
        LOG.exception("%s failed: source=%s app_mode=%s model=%s prior=%s cwd=%s", stage, what, APP_MODE,
                      ss.model, ss.prior, Path.cwd())
        return "model", None, None
    return "ok", img, r


def fmt_value(name, x):
    return f"{x * 100:.1f}%" if name in SHARES else f"{x:.3f}"


def pct_label(p):
    return tr("percentile", p=p)


# ---------------------------------------------------------------- analyse
def upload_key() -> str:
    """The uploader's widget key. Each accepted upload moves to a new, empty uploader (Streamlit drops the old widget
    and its file), so "Change image" opens an empty one and one image is selected at a time."""
    gen = ss.get("upload_gen", 0)
    return "upload" if gen == 0 else f"upload_{gen}"


def uploaded():
    """The current upload as {"name", "data"} (session memory only), or None. Kept in session state, not in the
    uploader widget, because the uploader is replaced by a preview once an image is in."""
    return ss.get("upload_file")


def on_upload():  # a new upload replaces the selected example (and any earlier upload)
    f = ss.get(upload_key())
    ss.pop("upload_error", None)
    if f is None:  # the empty uploader of "Change image" was cleared: keep the current image
        return
    data = f.getvalue()
    status, _ = decode_checked(data, "upload")
    if status != "ok":  # too large or not an image: not kept; the error shows with the upload box still there
        ss.upload_error = status
        return
    ss.upload_file = {"name": f.name, "data": data}
    ss.upload_gen = ss.get("upload_gen", 0) + 1
    ss.upload_changing = False
    ss.source = ("upload", None)
    ss.scroll_results = True


def change_upload():
    ss.upload_changing = True


def cancel_change():
    ss.upload_changing = False


def remove_upload():
    ss.pop("upload_file", None)
    ss.upload_changing = False
    ss.upload_gen = ss.get("upload_gen", 0) + 1
    if ss.source and ss.source[0] == "upload":
        ss.source = None


def pick_example(i):  # a gallery example replaces the uploaded file
    ss.source = ("example", i)
    ss.scroll_results = True
    ss.pop("upload_file", None)
    ss.upload_changing = False


SCROLL_JS = """<script>setTimeout(() => {
  const d = window.parent.document, el = d.querySelector('.st-key-results');
  const calm = window.parent.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (el) el.scrollIntoView({behavior: calm ? 'auto' : 'smooth', block: 'start'});
}, 120);</script>"""


def scroll_to_results():
    """After a new pick, bring the results (rendered at the top) into view: the click happens in the gallery below."""
    if ss.pop("scroll_results", False):
        with st.container(key="af_scroll"):
            st.iframe(SCROLL_JS, height=1)  # same-origin iframe, hidden by .st-key-af_scroll (replaces the deprecated components.html)


ERRORS = {"image": "error_image", "too_large": "error_too_large", "model": "error_model"}
KEY_ATTRS = ["luminance", "saturation", "warm", "cool"]  # shown first in Visual Attributes; the rest in an expander


def join_list(items):
    return ("、" if L == "zh" else ", ").join(items)


def scope_html():
    return (f'<div class="af-note">{ui.esc(tr("scope_note", emotions=join_list([emo(e) for e in EMOS])))}'
            f'<div class="af-muted" style="margin-top:.45rem">{ui.esc(tr("upload_privacy"))}</div>'
            f'<div class="af-muted af-ai-privacy" style="margin-top:.3rem">{ui.esc(ai_privacy())}</div></div>')


def upload_bar():
    """Top of the Analyse page: the one upload control ("Upload or change artwork") with the scope notice beside it.
    Gallery mode has no uploads: its note and the scope notice instead."""
    with st.container(key="upload_bar"):
        if GALLERY:
            with st.container(key="gallery_mode_note"):
                st.info(tr("gallery_mode_note"))
            st.markdown(scope_html().replace(f'<div class="af-muted" style="margin-top:.45rem">'
                                             f'{ui.esc(tr("upload_privacy"))}</div>', "").replace(
                f'<div class="af-muted af-ai-privacy" style="margin-top:.3rem">{ui.esc(ai_privacy())}</div>', ""),
                unsafe_allow_html=True)
            return
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            up = uploaded()
            if up is not None and not ss.get("upload_changing"):  # the image replaces the upload box
                upload_preview(up)
            else:
                with st.container(key="dropzone_top"):
                    st.file_uploader(tr("upload_change"), type=UPLOAD_TYPES, help=tr("upload_help", formats=FORMATS),
                                     key=upload_key(), on_change=on_upload)
                if up is not None:  # "Change image" opened an empty uploader: the current image stays until replaced
                    st.button(tr("upload_cancel"), key="upload_cancel", on_click=cancel_change, type="tertiary")
        with c2:
            st.markdown(scope_html(), unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=8)
def preview_uri(data: bytes) -> str:
    """A small square JPEG thumbnail as a data URI (decoded in memory, like the analysis)."""
    try:
        im = core.load_upload(data).convert("RGB")
    except Exception:  # noqa: BLE001  (the analysis reports an undecodable file; the preview just stays empty)
        return ""
    im.thumbnail((240, 240))
    b = io.BytesIO(); im.save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def upload_preview(up):
    """The uploaded image in place of the upload box, with small "Change image" and "Remove" buttons."""
    with st.container(key="upload_preview"):
        a, b = st.columns([1, 4], gap="small")
        with a:
            uri = preview_uri(up["data"])
            st.markdown(f'<img class="af-upthumb" src="{uri}" alt="{ui.esc(tr("alt_upload"))}">' if uri else
                        '<div class="af-upthumb"></div>', unsafe_allow_html=True)
        with b:
            st.markdown(f'<p class="af-caption" style="margin:0">{ui.esc(tr("upload_current"))}</p>'
                        f'<p class="af-upname">{ui.esc(up["name"])}</p>', unsafe_allow_html=True)
            with st.container(key="upload_actions", horizontal=True, gap="small"):  # wraps on a phone
                st.button(tr("upload_change_btn"), key="upload_change", on_click=change_upload,
                          icon=":material/swap_horiz:")
                st.button(tr("upload_remove"), key="upload_remove", on_click=remove_upload, icon=":material/close:")


def gallery():
    section(tr("gallery_title"), tr("gallery_note"))
    present = [e for e in EMOS if any(ex["annotator_top"] == e for ex in EXAMPLES)]
    with st.container(key="gallery_filter"):
        pick = st.pills(tr("gallery_filter"), ["all", *present], default="all", key="gallery_pick",
                        format_func=lambda k: tr("filter_all") if k == "all" else emo(k))
    shown = [i for i, ex in enumerate(EXAMPLES) if pick in (None, "all") or ex["annotator_top"] == pick]
    current = ss.source[1] if ss.source and ss.source[0] == "example" else None
    every = ss.get("gallery_all", False)
    # at most 2 rows until "Show more" (6 / 3 / 2 per row by the column's width: ui.css hides the rest)
    with st.container(key="gallery_wrap_all" if every else "gallery_wrap_less"):
        with st.container(key="gallery"):
            for i in shown:
                ex = EXAMPLES[i]
                artist, title, year = parts(ex)
                cap = ui.caption_text(artist, title, year)
                top = ex["annotator_top"]
                with st.container(key=f"card_{i}"):
                    st.markdown(ui.gallery_card(thumb_uri(ex["path"]), cap, artist, title, year, ui.PALETTE[M][top],
                                                tr("card_viewers", emotion=emo(top),
                                                   pct=f'{ex["annotators"][top] * 100:.0f}%'),
                                                tr("card_selected") if i == current else None), unsafe_allow_html=True)
                    st.button(tr("card_label", caption=cap), key=f"ex_{i}", on_click=pick_example, args=(i,),
                              width="stretch")  # stretched over the whole card (ui.css)
        if every or len(shown) > GALLERY_ROWS * 2:  # 2 rows of 2 (phone) is the fewest shown before "Show more"
            with st.container(key="gallery_more"):
                st.button(tr("gallery_less" if every else "gallery_more"), key="gallery_toggle",
                          on_click=lambda: ss.update(gallery_all=not every),
                          icon=":material/expand_less:" if every else ":material/expand_more:")
            if not every:  # no hidden cards at this width: no button
                st.markdown(gallery_more_css(len(shown)), unsafe_allow_html=True)


GALLERY_ROWS = 2
GALLERY_COLUMNS = ((0, 2), (420, 3), (880, 6))  # (main column width from, cards per row): ui.css container queries


def gallery_more_css(n: int) -> str:
    """Hide "Show more" at the widths where all n cards fit in GALLERY_ROWS rows."""
    rules = []
    for j, (lo, cols) in enumerate(GALLERY_COLUMNS):
        if n <= cols * GALLERY_ROWS:
            hi = GALLERY_COLUMNS[j + 1][0] - .02 if j + 1 < len(GALLERY_COLUMNS) else None
            q = " and ".join([f"(min-width: {lo}px)"] + ([f"(max-width: {hi}px)"] if hi else []))
            rules.append(f"@container afgal {q} {{ .st-key-gallery_more {{ display: none; }} }}")
    return f"<style>{''.join(rules)}</style>"


def page_analyse():
    upload_bar()
    if "upload_error" in ss and ss.get(upload_key()) is not None:  # the rejected file is still in the upload box
        st.error(tr(ERRORS[ss.upload_error]))
    src = ss.source
    if src is not None and src[0] == "upload" and uploaded() is None:
        src = ss.source = None
    if src is None and uploaded() is not None:  # e.g. after "Change image" then "Cancel"
        src = ss.source = ("upload", None)
    if src is None:  # empty state: the collection under the upload bar
        gallery()
        return
    example = None
    if src[0] == "upload":
        data = uploaded()["data"]
    else:
        example = EXAMPLES[src[1]]
        data = file_bytes(example["path"])
    status, img, r = analyse_checked(data, example["file"] if example else "upload")
    if status != "ok":  # see ERRORS; the details are in the log
        st.error(tr(ERRORS[status]))
        gallery()
        return
    results(data, img, r, example)
    gallery()


def card_html(r, compact=False):
    """The result card: the highest predicted proportion, or the dispersed message when the top two are within
    core.DISPERSED_MAX_GAP; then the top emotion's category and the summed proportions per sentiment."""
    probs, top = r["probs"], r["top"]
    (a, pa), (b, pb) = core.top_two(probs)
    dispersed = None
    if core.is_dispersed(probs):
        dispersed = (tr("dispersed_msg", a=emo(a), b=emo(b)), [(a, emo(a), pa), (b, emo(b), pb)], tr("dispersed_note"))
    sent = inf.sentiment_totals(probs)
    return ui.result_card(M, eyebrow=tr("dispersed_eyebrow" if dispersed else "top_emotion"), top_key=top,
                          top_label=emo(top), top_prob=float(probs.max()),
                          category_text=tr("top_category", cat=i18n.sentiment(L, inf.SENTIMENT[top])),
                          totals_label=tr("total_predicted"),
                          totals=[(k, i18n.sentiment(L, k), sent[k]) for k in ("positive", "negative", "other")],
                          dispersed=dispersed, compact=compact, colon=tr("colon"))


def viewer_votes(example, ident) -> tuple | None:
    """(top emotion, its share) of the ArtEmis annotators' votes: a gallery example's, or those the extended index
    stores for an upload it identified as an ArtEmis work. None for WikiArt-only works (no votes), AI or link
    identifications (not an image match) and indexes without votes."""
    if example:
        vt = example["annotator_top"]
        return vt, float(example["annotators"][vt])
    a = ident.get("artwork") if ident.get("recognised") and not ident.get("via") else None
    if not a or a.get("source") != "artemis" or a.get("viewer_top") not in EMOS:
        return None
    try:
        return a["viewer_top"], float(a["viewer_share"])
    except (TypeError, ValueError, KeyError):
        return None


def viewers_vs_model_html(r, votes) -> str:
    """Under the result card: the ArtEmis viewers' top choice (as on the gallery card) next to the model's top
    prediction. votes: viewer_votes()."""
    (vt, share), top = votes, r["top"]
    text = tr("viewers_vs_model", viewers=emo(vt), vpct=f"{share * 100:.0f}%",
              model=emo(top), mpct=f'{float(r["probs"].max()) * 100:.1f}%')
    return f'<div class="af-vsline">{ui.esc(text)}</div>'


def settings_html(r):
    prior = tr("on") if r["prior_correction"] else tr("off")
    text = tr("settings_line", model=tr("model_" + r["mode"]), prior=prior, version=core.APP_VERSION)
    return f'<div class="af-settings">{ui.esc(text)}</div>'


def download_record(r, data, example, key):
    """'Download result (JSON)': the image's SHA-256 (uploads) or the artwork ID (gallery examples), never the image;
    with the palette."""
    rec = core.result_record(r, app_mode=APP_MODE, artwork_id=example["artwork_id"] if example else None,
                             image_sha256=None if example else hashlib.sha256(data).hexdigest(),
                             palette=visuals(data, r)["palette"])
    ident = example["artwork_id"].split("/")[-1] if example else rec["input"]["sha256"][:12]
    st.download_button(tr("download_json"), data=json.dumps(rec, indent=1, ensure_ascii=False),
                       file_name=f"artfae_{r['mode']}_{ident}.json", mime="application/json", help=tr("download_help"),
                       key=f"dl_{key}", on_click="ignore", icon=":material/download:")


def people_card(probs, labels):
    counts = ui.people_counts(probs)
    order = sorted([i for i in range(len(EMOS)) if counts[i]], key=lambda i: (-counts[i], -probs[i]))
    legend = [(EMOS[i], (f"<b>{counts[i]}</b>&nbsp;{ui.esc(labels[i])} · {probs[i] * 100:.1f}%" if L == "en" else
                         f"{ui.esc(labels[i])}&nbsp;<b>{counts[i]}</b>&nbsp;人・{probs[i] * 100:.1f}%")) for i in order]
    zero = ui.zero_people(probs)
    zero_html = ""
    if zero:
        items = " · ".join(f'<span><span class="af-dot" style="--c:{ui.PALETTE[M][EMOS[i]]};display:inline-block" '
                           f'aria-hidden="true"></span> {ui.esc(labels[i])} {probs[i] * 100:.1f}%</span>' for i in zero)
        zero_html = f'<div class="af-zero">{ui.esc(tr("zero_people", items="")).rstrip()} {items}</div>'
    return ui.card(ui.people_block(M, EMOS, labels, counts, legend) + zero_html
                   + f'<div class="af-muted" style="margin-top:.7rem">{ui.esc(tr("ten_people_note"))}</div>',
                   tr("ten_people"))


def results(data, img, r, example):
    key = hashlib.sha1(data).hexdigest()[:10]
    probs, top = r["probs"], r["top"]
    labels = [emo(e) for e in EMOS]
    sentiments = [i18n.sentiment(L, inf.SENTIMENT[e]) for e in EMOS]
    with st.container(key="results"):
        showing = (tr("showing_example", caption=caption(example)) if example else
                   tr("showing_upload", name=uploaded()["name"] if uploaded() is not None else ""))
        st.markdown(f'<div class="af-showing">{ui.esc(showing)}</div>', unsafe_allow_html=True)
        left, right = st.columns([5, 7], gap="large")
        with left:
            with st.container(key="artwork"):
                if example:
                    artist, title, year = parts(example)
                    st.markdown(ui.framed_artwork(artwork_uri(data), caption(example), artist, title, year,
                                                  example["style"]), unsafe_allow_html=True)
                else:
                    st.markdown(ui.framed_artwork(artwork_uri(data), tr("alt_upload")), unsafe_allow_html=True)
        with right:  # the card and the full distribution, next to the artwork and above everything else
            st.markdown(card_html(r), unsafe_allow_html=True)
            # the viewers' choice (gallery card; an upload matched to an ArtEmis work): name both, so the numbers
            # don't clash. WikiArt-only works have no votes, so no line.
            votes = viewer_votes(example, identify(data, r, example) if not example else {})
            if votes:
                st.markdown(viewers_vs_model_html(r, votes), unsafe_allow_html=True)
            st.markdown(settings_html(r), unsafe_allow_html=True)
            st.markdown(f'<div class="af-section" style="margin-top:.4rem">{ui.esc(tr("distribution"))}</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(ui.distribution_chart(M, EMOS, labels, probs, sentiments, tr("prob_axis"), height=340),
                            theme=None, config={"displayModeBar": False}, key=f"dist_{key}")
            download_record(r, data, example, key)
            emotion_categories()
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(people_card(probs, labels), unsafe_allow_html=True)
        with c2:
            if r["presence"] is not None:  # R3 only; R1 has no presence head
                also = sorted([(e, emo(e), float(p)) for e, p in zip(EMOS, r["presence"]) if p > .5 and e != top],
                              key=lambda x: -x[2])
                inner = ui.chips(M, also) if also else f'<span class="af-muted">{ui.esc(tr("also_feel_none"))}</span>'
                st.markdown(ui.card(f'<div class="af-muted" style="margin-bottom:.6rem">{ui.esc(tr("also_feel_r3"))}</div>'
                                    + inner + f'<div class="af-muted" style="margin-top:.6rem">{ui.esc(tr("also_feel_help"))}</div>',
                                    tr("also_feel")), unsafe_allow_html=True)
            if example:  # validation artworks carry the real annotator votes
                ann = np.array([example["annotators"][e] for e in EMOS])
                st.markdown(f'<div class="af-section">{ui.esc(tr("vs_title"))}</div>', unsafe_allow_html=True)
                n = int(example["n_votes"])
                st.markdown(f'<div class="af-note"><b>{ui.esc(tr("vs_n", n=n))}</b>{ui.esc(tr("vs_few", n=n))}</div>',
                            unsafe_allow_html=True)
                st.caption(tr("vs_note"))
                st.plotly_chart(ui.versus_chart(M, EMOS, labels, probs, ann, tr("vs_model"), tr("vs_people"),
                                                tr("vs_axis")), theme=None, config={"displayModeBar": False},
                                key=f"vs_{key}")
        details_tabs(img, r, key, data)
        iconology(r, visuals(data, r), example, key, data, img)
    scroll_to_results()


def attention_view(img, r, emotion, alpha, original=False, grid=False):
    if original:
        out = inf.center_square(img).convert("RGB").resize((640, 640), Image.Resampling.LANCZOS)
    else:
        out = inf.attention_overlay(img, r["maps"][EMOS.index(emotion)], alpha)
    return visual.with_grid(out) if grid else out


def attention_explain_html():
    return f'<div class="af-note" style="--af-accent:#B4583A">{ui.esc(tr("attention_explain"))}</div>'


def emotion_categories():
    """'About the emotion categories': ArtEmis, the sentiment groups and one plain line per emotion."""
    with st.expander(tr("emo_cat_h")):
        st.markdown(f'<p>{ui.esc(tr("emo_cat_intro"))}</p>', unsafe_allow_html=True)
        for group in ("negative", "positive", "other"):
            rows = [(emo(e), i18n.emotion_def(L, e)) for e in EMOS if inf.SENTIMENT[e] == group]
            st.markdown(f'<div class="af-section">{ui.esc(i18n.sentiment(L, group))}</div>'
                        + ui.definition_list(rows, "af-defs"), unsafe_allow_html=True)
        st.caption(tr("emo_cat_cite"))


def attn_label(text, emotion=None):
    dot = (f'<span class="af-dot" style="--c:{ui.PALETTE[M][emotion]}" aria-hidden="true"></span>' if emotion else "")
    return f'<div class="af-attn-label">{dot}{ui.esc(text)}</div>'


def details_tabs(img, r, key, data):
    top = r["top"]
    t_att, t_aes, t_det = st.tabs([tr("tab_attention"), tr("tab_aesthetics"), tr("tab_details")])
    with t_att:
        a, b = st.columns([7, 5], gap="large")
        with b:  # the caveat first, beside the heatmap
            st.markdown(f'<div class="af-note" style="--af-accent:#B4583A"><b>{ui.esc(tr("attention_caption"))}</b>'
                        f'{ui.esc(tr("attention_note"))}</div>', unsafe_allow_html=True)
            st.markdown(attention_explain_html(), unsafe_allow_html=True)
            sel = st.selectbox(tr("attention_emotion"), EMOS, index=EMOS.index(top), format_func=emo,
                               key=f"att_e_{key}")
            original = st.toggle(tr("attention_original"), key="att_original")
            grid = st.toggle(tr("attention_grid"), key="att_grid")
            alpha = st.slider(tr("attention_opacity"), 0.0, 1.0, 0.55, 0.05, key="att_alpha", disabled=original)
            st.caption(tr("attention_crop"))
        with a:
            st.markdown(attn_label(tr("attention_original_label")) if original else
                        attn_label(tr("attention_map_label", emotion=emo(sel)), sel), unsafe_allow_html=True)
            st.image(attention_view(img, r, sel, alpha, original, grid), width="stretch",
                     alt=tr("attention_original_label") if original else tr("alt_attention", emotion=emo(sel)))
            st.caption(tr("attention_caption"))
        section(tr("attention_compare_h"))
        second = core.top_two(r["probs"])[1][0]
        p1, p2 = st.columns(2, gap="large")
        chosen = []
        for col, k, label, default in ((p1, "a", "attention_compare_a", top), (p2, "b", "attention_compare_b", second)):
            with col:
                e = st.selectbox(tr(label), EMOS, index=EMOS.index(default), format_func=emo, key=f"att_cmp_{k}_{key}")
                st.markdown(attn_label(tr("attention_map_label", emotion=emo(e)), e), unsafe_allow_html=True)
                st.image(attention_view(img, r, e, alpha, grid=grid), width="stretch",
                         alt=tr("alt_attention", emotion=emo(e)))
                chosen.append(e)
        map_comparison(img, r, *chosen, grid)
    with t_aes:
        aesthetics(r["attrs"], r["description"], visuals(data, r))
    with t_det:
        tops = ", ".join(f"s{s} {emo(EMOS[int(p.argmax())])}" for s, p in zip(inf.SEEDS, r["probs_per_seed"]))
        st.caption(tr("model_used_prior" if r["prior_correction"] else "model_used", name=tr(f"model_{r['mode']}")))
        st.caption(tr("precomputed_time" if r.get("precomputed") else "inference_time", seconds=r["seconds"],
                      device=r["device"].upper()))
        st.caption(tr("per_seed", items=tops))
        st.markdown(ui.card(f'<div class="af-desc">{ui.esc(i18n.description(L, r["description"]))}</div>',
                            tr("description")), unsafe_allow_html=True)


def map_comparison(img, r, ea, eb, grid=False):
    """Similarity (Pearson r of the 49 weights), the A - B difference map and what to make of it."""
    with st.container(key="map_compare"):
        if ea == eb:
            st.info(tr("cmp_same_emotion"))
            return
        ma, mb = r["maps"][EMOS.index(ea)], r["maps"][EMOS.index(eb)]
        rho, label = visual.map_similarity(ma, mb)
        names = {"very_similar": tr("sim_very_similar"), "similar": tr("sim_similar"), "different": tr("sim_different")}
        diff, pp = visual.difference_overlay(inf.center_square(img), ma, mb)
        if grid:
            diff = visual.with_grid(diff, colour=(60, 60, 60))
        d1, d2 = st.columns([7, 5], gap="large")
        with d1:
            st.markdown(attn_label(tr("cmp_diff_label", a=emo(ea), b=emo(eb))), unsafe_allow_html=True)
            st.image(diff, width="stretch", alt=tr("alt_diff", a=emo(ea), b=emo(eb)))
            st.markdown(ui.diverging_legend(visual.DIVERGING, tr("cmp_diff_b", b=emo(eb)), tr("cmp_diff_a", a=emo(ea))),
                        unsafe_allow_html=True)
            st.caption(tr("cmp_diff_max", pp=pp))
        with d2:
            r_txt = f"{rho:.2f}" if np.isfinite(rho) else "—"
            st.markdown(f'<div class="af-sim">{ui.esc(tr("cmp_similarity", label="§", r=r_txt)).replace("§", f"<b>{ui.esc(names[label])}</b>")}</div>',
                        unsafe_allow_html=True)
            st.caption(tr("cmp_sim_scale"))
            st.markdown(f'<div class="af-note"><b>{ui.esc(tr("cmp_same_region"))}</b>{ui.esc(tr("attention_explain"))}</div>',
                        unsafe_allow_html=True)


def palette_section(pal):
    with st.container(key="palette"):
        st.markdown(f'<div class="af-section">{ui.esc(tr("palette_h"))}</div>', unsafe_allow_html=True)
        st.caption(tr("palette_note"))
        for start in range(0, len(pal), 3):
            cols = st.columns(3, gap="small")
            for j, (col, c) in enumerate(zip(cols, pal[start:start + 3])):
                pct = f'{c["percent"]:.1f}%'
                with col:
                    with st.container(key=f"swatch_{start + j}"):
                        st.markdown(ui.swatch(c["hex"], tr("palette_share", pct=pct), tr("alt_swatch", hex=c["hex"], pct=pct)),
                                    unsafe_allow_html=True)
                        st.code(c["hex"], language=None)  # Streamlit's code block has a copy button
        st.caption(tr("palette_copy"))


def balance_text(k, v, sides):
    if not k.startswith("balance_"):
        return f"{v:.2f}"
    kind, axis = ("lum" if "_lum_" in k else "edge"), k[-2:]
    return f"{v:.2f} · {i18n.side(L, kind, sides[f'{kind}_{axis}'])}"


def aesthetic_properties(meas):
    """Descriptive aesthetic properties with training percentiles; explicitly not a quality score."""
    vals, sides = meas["values"], meas["sides"]
    pct = dict(zip(visual.MEASURE_NAMES, inf.percentiles([vals[k] for k in visual.MEASURE_NAMES], AES_PCT)))
    with st.container(key="aesthetic_props"):
        section(tr("aes_h"))
        st.markdown(f'<div class="af-noscore">{ui.esc(tr("aes_not_score"))}</div>', unsafe_allow_html=True)
        st.caption(tr("aes_intro", n=AES_PCT["n_train"]))
        cols = st.columns(2, gap="medium")
        for i, g in enumerate(visual.GROUPS):
            rows = [(i18n.aesthetic(L, k), balance_text(k, vals[k], sides), pct_label(int(round(pct[k]))), pct[k])
                    for k, gg in visual.MEASURES if gg == g]
            with cols[i % 2]:
                st.markdown(ui.card(f'<p class="af-muted" style="margin:0 0 .6rem 0">{ui.esc(tr(f"aes_x_{g}"))}</p>'
                                    + ui.attr_rows(rows), tr(f"aes_g_{g}")), unsafe_allow_html=True)


def level1_text(r, V) -> str:
    """Level 1 in English, as a document the AI analysis may cite (the page itself shows it in the UI language)."""
    a = dict(zip(inf.NAMES, r["attrs"]))
    order = sorted(range(len(EMOS)), key=lambda i: -r["probs"][i])
    return "\n".join([
        "Palette (share of the image; approximate colour names): "
        + ", ".join(f'{c["hex"]} ({visual.colour_name(c["hex"])}) {c["share"] * 100:.0f}%' for c in V["palette"]),
        "Visual description: " + r["description"],
        "Visual attributes: " + "; ".join(f"{i18n.attribute('en', k)} {fmt_value(k, a[k])}" for k in KEY_ATTRS),
        "Expressional qualities (the emotion model's estimate of how ArtEmis annotators would respond): "
        + ", ".join(f"{i18n.emotion('en', EMOS[i])} {r['probs'][i] * 100:.1f}%" for i in order),
    ])


def icon_ai(img, r, V, ident, key, data=None, link: str = ""):
    """Gather the sources and ask the model, once per image, language and model setting; the answer is kept in this
    session only. Called only when the opt-in box is ticked. An image the index did not confirm is first identified
    by the model (icon.identify_unmatched: one of the near matches, or a work it recognises, then looked up in
    Wikidata); if that request fails, the analysis is not requested either.
    -> (Analysis, documents, failed source names, icon.AiIdent or None when the index confirmed the work)."""
    memo = ss.setdefault("icon_ai", {})
    k = (key, L, r["mode"], bool(r["prior_correction"]), ICON_PROVIDER.name, ICON_PROVIDER.model, bool(VISION_KEY),
         link)
    if k not in memo:
        art = ident["artwork"]
        model = ICON_PROVIDER.name != "template"
        sha = hashlib.sha256(data).hexdigest() if data is not None else None
        aiid = None
        first = tr("icon_prog_sources") if art else tr("icon_prog_identify", provider=provider_label()) if model \
            else tr("icon_prog_model", provider=provider_label())
        with st.status(first, expanded=False) as status:  # progress while waiting (the model can take a minute)
            if not ident["recognised"] and model:
                web_cands = []
                if VISION_KEY:  # reverse image search first; skipped quietly when it fails
                    status.update(label=tr("icon_prog_web"))
                    web_cands = icon.web_candidates(icon.reverse_search(img, VISION_KEY, sha), icon_index(APP_MODE))
                    status.update(label=tr("icon_prog_identify", provider=provider_label()))
                aiid = icon.identify_unmatched(img, web_cands + icon.candidates(ident), L, ICON_PROVIDER,
                                               image_sha256=sha)
                if aiid.art and aiid.art.get("from_title"):  # the name may only repeat a similar work's title:
                    status.update(label=tr("icon_prog_sources"))  # used only when Wikidata records that work
                    if not icon_sources(aiid.art).qid:
                        aiid = dataclasses.replace(aiid, art=None, via="", title_guess=True)
                if aiid.art:
                    art = dict(aiid.art)
                    status.update(label=tr("icon_prog_sources"))
            if aiid is not None and aiid.error:  # the identification request failed: the analysis would fail too
                analysis = icon.Analysis(template=True, unconfirmed=True, provider=ICON_PROVIDER.name,
                                         error=aiid.error, detail=aiid.detail)
                memo[k] = (analysis, [], [], aiid)
                status.update(label=tr("icon_prog_done"), state="complete")
                return memo[k]
            if aiid is not None and art is None:  # nothing identified: no analysis (Level 2 shows one sentence)
                analysis = icon.Analysis(template=True, unconfirmed=True, provider=ICON_PROVIDER.name)
                memo[k] = (analysis, [], [], aiid)
                status.update(label=tr("icon_prog_done"), state="complete")
                return memo[k]
            src = icon_sources(art) if art else icon.Sources()
            if aiid is not None and aiid.art:  # the status badge: "checked on Wikidata" when Wikidata has the work
                aiid.art["qid"] = src.qid
                if not aiid.art.get("artwork_id"):
                    art["verified"] = aiid.art["verified"] = bool(src.qid)
            if art and model:
                status.update(label=tr("icon_prog_model", provider=provider_label()))
            analysis, docs = icon.analyse(img, level1_text(r, V), src.items, art, L, ICON_PROVIDER,
                                          image_sha256=sha, sources_complete=not src.failed)
            status.update(label=tr("icon_prog_done"), state="complete")
        memo[k] = (analysis, docs, src.failed, aiid)
    return memo[k]


def ai_identified(ident: dict, aiid) -> dict:
    """The identification the page reports: the index's, or, when the model identified the work (aiid.art), that
    work as if recognised, with "via" ("candidate" | "ai") and, for "ai", "verified" (found in Wikidata)."""
    if aiid is None or not aiid.art:
        return ident
    return {**ident, "recognised": True, "artwork": aiid.art, "via": aiid.via, "index_score": ident.get("score"),
            "score": aiid.candidate_score, "verified": bool(aiid.art.get("verified")), "reasoning": aiid.reasoning}


def icon_ai_status(a, detail_too: bool = True) -> str:
    if a.error == "auth":
        msg = tr("icon_ai_auth")
    elif a.error == "billing":
        msg = tr("icon_ai_billing")
    elif a.error == "rate":
        msg = tr("icon_ai_rate")
    elif a.error == "busy":
        msg = tr("icon_ai_busy")
    elif a.error == "refused":
        msg = tr("icon_ai_refused")
    elif a.error == "truncated":
        msg = tr("icon_ai_truncated")
    elif a.error:
        msg = tr("icon_ai_error")
    else:
        return ""
    detail = getattr(a, "detail", "") if detail_too else ""  # HTTP status or exception class, never key or prompt
    return (f'<p class="af-muted" style="margin:.3rem 0"><b>{ui.esc(msg)}</b>'
            + (f' <span class="af-detail">({ui.esc(tr("icon_ai_detail", detail=detail))})</span>' if detail else "")
            + '</p>')


def identification_html(ident, example, wikidata_down: bool = False) -> str:
    """How the upload was identified, for "How this was found": the match and its similarity, the threshold, the
    nearest different artwork, the AI's reasons, the page or Wikidata record that confirmed it, the photo tips.
    Never repeats "Artwork not recognised" (the card above says it)."""
    who_of = lambda a: ui.caption_text(a["artist"], a["title"] or tr("untitled"), a["year"])  # noqa: E731
    nxt = ident.get("next")
    nxt_html = (f'<p class="af-muted" style="margin:.2rem 0 0 0">'
                f'{ui.esc(tr("icon_match_next", who=who_of(nxt), score=f"{nxt["score"]:.3f}"))}</p>') if nxt else ""
    p = lambda cls, text: f'<p class="{cls}" style="margin:.2rem 0 0 0">{ui.esc(text)}</p>'  # noqa: E731
    reason = p("af-muted", tr("icon_ai_id_reason", text=ident["reasoning"])) if ident.get("reasoning") else ""
    if ident.get("via") == "candidate":  # an index near match, confirmed by the model from the image
        return (f'<p style="margin:0"><b>{ui.esc(tr("icon_ai_id_candidate", who=who_of(ident["artwork"])))}</b></p>'
                + p("af-muted", tr("icon_ai_id_candidate_x", score=f'{ident["score"]:.3f}', t=f"{ICON_THRESHOLD:.2f}",
                                   model=ICON_PROVIDER.model)) + reason)
    if ident.get("via") == "link":  # the viewer's own link
        a = ident["artwork"]
        best = ident.get("index_score")
        return (f'<p style="margin:0"><b>{ui.esc(tr("icon_link_id", who=who_of(a)))}</b></p>'
                + p("af-muted", tr("icon_link_id_x", url=a.get("found_url") or "",
                                   score=f"{best:.3f}" if best is not None else "–"))
                + (p("af-muted", tr("icon_link_id_wd", qid=a["qid"])) if a.get("qid") else ""))
    if ident.get("via") == "web":  # a reverse-image-search page, confirmed by the model
        a = ident["artwork"]
        best = ident.get("index_score")
        if a.get("artwork_id"):
            more = tr("icon_ai_id_web_index", score=f"{best:.3f}" if best is not None else "–")
        elif a.get("qid"):
            more = tr("icon_ai_id_web_wd", qid=a["qid"])
        else:
            more = tr("icon_ai_id_web_page", site=a.get("found_site") or "")
        return (f'<p style="margin:0"><b>{ui.esc(tr("icon_ai_id_web", site=a.get("found_site") or "", who=who_of(a)))}'
                f'</b></p>' + p("af-muted", tr("icon_ai_id_web_x", url=a.get("found_url") or "", model=ICON_PROVIDER.model))
                + p("af-muted", more) + reason)
    if ident.get("via") == "ai":  # named by the model; "verified" when Wikidata has the title by that artist
        best = ident.get("index_score")
        who = who_of(ident["artwork"])
        if ident.get("verified"):
            return (f'<p style="margin:0"><b>{ui.esc(tr("icon_ai_id_checked", who=who))}</b></p>'
                    + p("af-muted", tr("icon_ai_id_x", score=f"{best:.3f}" if best is not None else "–",
                                       model=ICON_PROVIDER.model, qid=ident["artwork"].get("qid") or "")) + reason)
        why = tr("icon_ai_id_unreachable_x", model=ICON_PROVIDER.model) if wikidata_down else \
            tr("icon_ai_id_unverified_x", model=ICON_PROVIDER.model)  # Wikidata not reached vs no such work found
        return (f'<p style="margin:0"><b>{ui.esc(tr("icon_ai_id_unverified", who=who))}</b></p>'
                + p("af-muted", why) + reason)
    if ident["recognised"] and ident.get("score") is None:  # the same file as a gallery example (by its SHA-256)
        return f'<p style="margin:0"><b>{ui.esc(tr("icon_match_exact", who=who_of(ident["artwork"])))}</b></p>'
    if ident["recognised"]:
        a = ident["artwork"]
        score, t, m = f'{ident["score"]:.3f}', f"{ICON_THRESHOLD:.2f}", f"{ICON_MARGIN:.2f}"
        n = f"{len(icon_index(APP_MODE) or ()):,}"
        return (f'<p style="margin:0"><b>{ui.esc(tr("icon_match", who=who_of(a), score=score))}</b></p>'
                f'<p class="af-muted" style="margin:.2rem 0 0 0">{ui.esc(tr("icon_match_x", t=t, m=m, n=n))}</p>'
                + nxt_html + artemis_note(a))
    g = artist_guess_of(example, ident)
    guess = (p("af-muted", tr("icon_artist_how", n=g["n"], of=g["of"], min=f"{icon.ARTIST_MIN:.2f}", artist=g["artist"]))
             + "".join(p("af-muted", f'· {who_of(w)} ({w["score"]:.3f})') for w in g["works"])) if g else ""
    if ident.get("reason") == "margin":  # close enough, but another artwork is almost as close
        return guess + (f'<p class="af-muted" style="margin:.2rem 0 0 0">'
                f'{ui.esc(tr("icon_not_recognised_margin", score=f"{ident['score']:.3f}", m=f"{ICON_MARGIN:.2f}"))}</p>'
                + nxt_html + f'<p class="af-muted" style="margin:.2rem 0 0 0">{ui.esc(tr("icon_not_recognised_tip"))}</p>')
    if icon_index(APP_MODE) is None:  # no index (gallery, cloud_live, or not built): a better image would not help
        return guess + f'<p class="af-muted" style="margin:.2rem 0 0 0">{ui.esc(tr("icon_no_index"))}</p>'
    why = tr("icon_not_recognised_artist_x" if g else "icon_not_recognised_x", t=f"{ICON_THRESHOLD:.2f}")
    return guess + (f'<p class="af-muted" style="margin:.2rem 0 0 0">{ui.esc(why)}</p>'
                    f'<p class="af-muted" style="margin:.2rem 0 0 0">{ui.esc(tr("icon_not_recognised_tip"))}</p>')


def artemis_note(a: dict) -> str:
    """Extended index only: whether the matched work is in ArtEmis (with viewer votes) or on WikiArt only."""
    if a.get("source") == "artemis" and a.get("n_votes"):
        return f'<p class="af-muted" style="margin:.2rem 0 0 0">{ui.esc(tr("icon_in_artemis", n=a["n_votes"]))}</p>'
    if a.get("source") == "wikiart":
        return f'<p class="af-muted" style="margin:.2rem 0 0 0">{ui.esc(tr("icon_wikiart_only"))}</p>'
    if icon.curated_qid(a):
        return f'<p class="af-muted" style="margin:.2rem 0 0 0">{ui.esc(tr("icon_wikidata_only", qid=icon.curated_qid(a)))}</p>'
    return ""


def badge_label(example, ident, kind: str) -> str:
    """The badge's text; an index match from the curated list (checked on Wikidata when added) says so."""
    a = ident.get("artwork") if ident and ident.get("recognised") else None
    if kind == "matched" and not example and not ident.get("via") and icon.curated_qid(a):
        return tr("icon_badge_matched_wd")
    return tr(f"icon_badge_{kind}")


def badge_kind(example, ident) -> str:
    """One status for the top card: "matched" (a gallery work, or the index confirmed the upload), "ai_checked" /
    "ai_unverified" (the AI identified it; checked when Wikidata records the work), or "none"."""
    if example:
        return "matched"
    if not ident.get("recognised"):
        return "none"
    if not ident.get("via"):
        return "matched"
    if ident["via"] == "link":
        return "link"
    return "ai_checked" if (ident.get("artwork") or {}).get("qid") else "ai_unverified"


def page_source(example, ident) -> "icon.Source | None":
    """The work's own page as a source, always listed: its WikiArt page, or the page the viewer linked."""
    link = ident.get("via") == "link"
    url = wikiart_page(example, ident) or ((ident.get("artwork") or {}).get("found_url") if link else "")
    if not url:
        return None
    host = (urlsplit(url).hostname or "").removeprefix("www.")
    kind = next((k for k, h in (("wikiart", "wikiart.org"), ("wikipedia", "wikipedia.org"), ("wikidata", "wikidata.org"))
                 if host == h or host.endswith("." + h)), "web")
    title = tr("icon_link_source", site=ident["artwork"].get("found_site") or "") if link else tr("icon_source")
    return icon.Source(kind, title, url, "")


def plain_html(segments, docs, nums) -> tuple[str, bool]:
    """Cited sentences as one plain paragraph: small superscript numbers (links to the source), a superscript "*"
    after what the AI saw in the image itself, grey for sentences that cite nothing. -> (HTML, any "*")."""
    out, seen_any = [], False
    for sg in segments:
        body = ui.esc(sg.text).replace("\n", " ")
        refs = ",".join(
            (f'<a href="{ui.esc(docs[i].url)}" target="_blank" rel="noopener" title="{ui.esc(docs[i].title)}">'
             f'{nums[i]}</a>') if docs[i].url else f'<span title="{ui.esc(docs[i].title)}">{nums[i]}</span>'
            for i in sg.cites if i < len(docs) and i in nums)
        seen = getattr(sg, "image", False)
        seen_any |= seen
        mark = (f'<sup>{refs}</sup>' if refs else "") + (
            f'<sup class="af-seen" title="{ui.esc(tr("icon_seen_x"))}">*</sup>' if seen else "")
        flag = (f' <span class="af-flag">{ui.esc(tr("icon_flag_emotion"))}</span>'
                if "emotion" in getattr(sg, "flags", []) else "")
        if refs or seen:
            out.append(body + mark + flag)
        else:
            tip = tr("icon_named_x") if "named" in getattr(sg, "flags", []) else tr("icon_ai_uncited")
            out.append(f'<span class="af-uncited" title="{ui.esc(tip)}">{body}</span>' + flag)
    return f'<p class="af-plain">{"".join(out).strip()}</p>', seen_any


def possible_subjects_line(subs, k: int = 2) -> str:
    """An unidentified upload: at most k possible subjects, in words only (the scores are under "How this was found")."""
    labels = [sub[L if L in ("en", "zh") else "en"] for sub, _ in (subs or [])[:k]]
    if not labels:
        return ""
    return f'<p class="af-plain">{ui.esc(tr("icon_nr_subjects", subjects=join_or(labels)))}</p>'


def join_or(items) -> str:
    items = list(items)
    if L == "zh":
        return "或".join(items)
    return " or ".join(items) if len(items) <= 2 else ", ".join(items[:-1]) + " or " + items[-1]


def iconology(r, V, example, key, data=None, img=None):
    """Panofsky's three levels: an automatic pre-iconographic description; Level 2 opens with a plain-language card
    (title, artist, year, style and genre, one line on what it is), then the identification, possible subjects
    (uploads, CLIP zero-shot) and what the sources record, in cited sentences, with the sources collapsed; Level 3
    asks guided questions as choices (with "Not sure" and "Other…"), above the participant's own interpretation.
    Answers and text stay in session memory; "Download my interpretation" hands them to the browser as a PDF or
    text file and nothing is stored on the server."""
    with st.container(key="iconology"):
        section(tr("icon_h"), tr("icon_intro"))
        pal = V["palette"]
        a = dict(zip(inf.NAMES, r["attrs"]))
        attrs = " · ".join(f"{i18n.attribute(L, k)} {fmt_value(k, a[k])}" for k in KEY_ATTRS)
        order = sorted(range(len(EMOS)), key=lambda i: -r["probs"][i])
        expr = " · ".join(f"{emo(EMOS[i])} {r['probs'][i] * 100:.1f}%" for i in order)
        inner = (f'<div class="af-section">{ui.esc(tr("icon_l1_palette"))}</div>'
                 + ui.palette_strip([(c["hex"], c["share"]) for c in pal])
                 + f'<div class="af-section">{ui.esc(tr("icon_l1_attrs"))}</div>'
                 + f'<p style="margin:.1rem 0">{ui.esc(i18n.description(L, r["description"]))}</p>'
                 + f'<p class="af-muted" style="margin:.1rem 0">{ui.esc(attrs)}</p>'
                 + f'<div class="af-section">{ui.esc(tr("icon_l1_expr"))}</div><p style="margin:.1rem 0">{ui.esc(expr)}</p>')
        st.markdown(ui.level(tr("icon_l1_h"), tr("icon_l1_x"), inner), unsafe_allow_html=True)
        ident = identify(data, r, example) if data is not None else icon.known(example) if example else \
            {"recognised": False, "score": None, "artwork": None}
        works = []
        # "Know the artwork?": an upload the index did not confirm may be named by the viewer's own link
        offer_link = example is None and not ident["recognised"]
        link = (ss.get(f"icon_link_{key}") or "").strip() if offer_link else ""
        link_res = viewer_link(link) if link else None
        if link_res is not None and link_res.art:
            ident = {**ident, "recognised": True, "artwork": link_res.art, "via": "link",
                     "index_score": ident.get("score"), "score": None, "verified": True}
            suggest_extra_work(link_res.art)
        # possible subjects: uploads only, CLIP zero-shot on this server (no network)
        subs = icon.possible_subjects(icon_subjects(), r.get("embedding")) if example is None else []
        notations: list = []
        llm = ICON_LLM
        consent = False
        if llm:  # opt-in, off by default: nothing is sent to Anthropic (or Google) unless the box is ticked
            note = tr("icon_ai_x_anthropic", model=ICON_PROVIDER.model)
            label = tr("icon_ai_opt_in")
            points = [tr("icon_ai_pt_send"), tr("icon_ai_pt_train"), tr("icon_ai_pt_paid"),
                      tr("icon_ai_pt_personal"), tr("icon_ai_pt_nothing")]
            if VISION_KEY:  # the image may also go to Google (reverse image search): say so before the opt-in
                note += " " + tr("icon_ai_x_google")
                label = tr("icon_ai_opt_in_google")
                points.insert(1, tr("icon_ai_pt_google"))
            with st.container(key="icon_ai_box", border=True):  # short lines; the full wording under "Details"
                st.markdown(ui.optin_card(tr("icon_ai_card_h"), points), unsafe_allow_html=True)
                consent = st.checkbox(label, value=False, key=f"icon_ai_{key}", disabled=img is None)
                with st.expander(tr("icon_ai_details"), expanded=False):
                    st.markdown(f'<p class="af-caption af-optin-x">{ui.esc(note)}</p>', unsafe_allow_html=True)
        elif ICON_PROVIDER.reason == "no_key":  # configured for Claude but no key: say so, then the sources' Level 2
            st.markdown(ui.caption(tr("icon_ai_no_key")), unsafe_allow_html=True)
        # the default (no model): the sources are looked up straight away, titles and artists only, never the image
        lookup = ICON_SOURCES and (not llm or consent or ident.get("via") == "link")  # a link sends no image
        ai = icon_ai(img, r, V, ident, key, data, link) if llm and consent and img is not None else None
        aiid = ai[3] if ai else None
        ident = ai_identified(ident, aiid)  # the model may have identified a work the index did not confirm
        known = bool(example) or ident["recognised"]
        analysis = ai[0] if ai else None
        prob, prob_ai, rejected = probable_state(example, ident, aiid)
        if prob:
            ident = {**ident, "probable": prob}
        segs2, segs3, docs, failed = [], [], [], []
        if ai and known:  # Claude's text, cited; if the request failed, the sources it was given, 5 sentences
            srcs = icon.Sources([d for d in ai[1] if d.kind != "level1"])
            failed = ai[2]
            notations = icon.block_notations([srcs])
            if not analysis.template:
                segs2, segs3, docs = analysis.level2, analysis.level3, ai[1]
            elif srcs.items:
                blocks, docs = icon.compose_level2([(ident["artwork"], srcs, False)], L, icon_subjects())
                segs2 = blocks[0].segments[:5]
        elif lookup and known:  # from the sources, without a model (or after a failed request): 5 sentences at most
            works, failed = icon_lookup(ident, key + (f"|{link}" if ident.get("via") == "link" else ""))
            if works:
                blocks, docs = icon.compose_level2(works, L, icon_subjects())
                segs2 = blocks[0].segments[:5]
                notations = icon.block_notations([w for _, w, _ in works])
        docs, nums, dead = (icon.number_sources(docs, [segs2, segs3], page_source(example, ident), icon.check_links)
                            if known else (docs, {}, 0))
        listed = [(docs[i].title, docs[i].url) for i, _ in sorted(nums.items(), key=lambda x: x[1])]

        # ---- Level 2: the card, then 3-5 plain sentences and their sources (or, not identified, one sentence)
        summary = summary_parts(example, ident, recorded_genre(works))
        badge = badge_kind(example, ident)
        guess = None if prob else artist_guess_of(example, ident)
        if summary:
            card = ui.status_card(summary[0], summary[1], badge_label(example, ident, badge), badge)
        elif prob:  # not identified, but the closest work is close and clearly ahead: a suggestion, not a match
            card = ui.status_card(prob.get("title") or tr("untitled"),
                                  " · ".join(x for x in (prob.get("artist") or "", i18n.date(L, str(prob["year"]))
                                                         if prob.get("year") else "") if x),
                                  tr("icon_badge_probable"), "probable")
        elif guess:  # not identified, but most of the closest works are by one artist: a guess, not a match
            card = ui.status_card(tr("icon_artist_guess", artist=guess["artist"]), "", tr("icon_badge_artist"), "artist")
        else:
            card = ui.status_card(tr("icon_not_recognised"), "", tr("icon_badge_none"), "none")
        l2 = card + (icon_ai_status(analysis, detail_too=False) if analysis is not None else "")
        if ident.get("via") == "link" and ident["artwork"].get("artwork_id"):  # the link named a work in the index
            sc = link_index_score(r, ident["artwork"])
            n = f"{len(icon_index(APP_MODE) or ()):,}"
            l2 += ui.caption(tr("icon_link_in_index", n=n, score=f"{sc:.3f}", t=f"{ICON_THRESHOLD:.2f}") if sc is not None
                             else tr("icon_link_in_index_noscore", n=n))
        if known:
            body, seen = plain_html(segs2, docs, nums) if segs2 else ("", False)
            if body and ai and not analysis.template:
                body += ui.caption(tr("icon_ai_l2_by"))
            if seen:
                body += ui.caption(tr("icon_seen_note"))
            items = [(n, t, u) for n, (t, u) in enumerate(listed, 1)]
            l2 += body + ui.source_list(tr("icon_sources_h"), items)
            if dead:
                l2 += ui.caption(tr("icon_links_dropped", n=dead))
        elif prob:  # the work's sources, but no text about it (nothing is verified)
            who = ui.caption_text(prob.get("artist") or "", prob.get("title") or tr("untitled"), prob.get("year") or "")
            l2 += f'<p class="af-plain">{ui.esc(tr("icon_probable_line", who=who, score=f"{prob['score']:.3f}", gap=f"{prob['gap']:.3f}"))}</p>'
            pdocs, pnums, pdead = probable_sources(prob)
            listed = [(pdocs[i].title, pdocs[i].url) for i, _ in sorted(pnums.items(), key=lambda x: x[1])]
            l2 += ui.source_list(tr("icon_sources_h"), [(n, t, u) for n, (t, u) in enumerate(listed, 1)])
            if pdead:
                l2 += ui.caption(tr("icon_links_dropped", n=pdead))
            l2 += f'<p class="af-caption">{ui.esc(tr("icon_nr_tip"))}</p>'
        elif guess:
            pairs = artist_sources(guess)
            live = icon.check_links([u for _, u in pairs])
            shown = [(t, u) for t, u in pairs if live.get(u, False)]
            l2 += (f'<p class="af-plain">{ui.esc(tr("icon_artist_line", n=guess["n"], of=guess["of"], artist=guess["artist"], min=f"{icon.ARTIST_MIN:.2f}"))}</p>'
                   + ui.source_list(tr("icon_sources_h"), [(i + 1, t, u) for i, (t, u) in enumerate(shown)])
                   + (ui.caption(tr("icon_links_dropped", n=len(pairs) - len(shown))) if len(shown) < len(pairs) else "")
                   + f'<p class="af-caption">{ui.esc(tr("icon_nr_tip"))}</p>' + possible_subjects_line(subs))
        else:
            l2 += (f'<p class="af-plain">{ui.esc(tr("icon_nr_line"))}</p>'
                   + f'<p class="af-caption">{ui.esc(tr("icon_nr_tip"))}</p>' + possible_subjects_line(subs))
        st.markdown(ui.level(tr("icon_l2_h"), tr("icon_l2_x"), l2), unsafe_allow_html=True)
        if offer_link:  # only these sites; the page is read for the title, artist and date, never sent the image
            with st.container(key="icon_link_box"):
                st.text_input(tr("icon_link_label"), key=f"icon_link_{key}", max_chars=icon.LINK_MAX,
                              placeholder="https://www.wikiart.org/en/…", help=tr("icon_link_help"))
                if link_res is not None and link_res.error:
                    st.markdown(f'<p class="af-caption af-link-error">{ui.esc(tr("icon_link_err_" + link_res.error))}'
                                '</p>', unsafe_allow_html=True)

        # ---- everything technical, in one collapsed expander
        group, why = guided_group(example, subs, notations)
        how = []
        if example:
            how.append(f'<p style="margin:.1rem 0">{ui.esc(tr("icon_how_example"))}</p>')
        else:
            how.append(identification_html(ident, example, wikidata_down="Wikidata" in failed))
            how.append(probable_how(prob, prob_ai, rejected))
            if aiid is not None and aiid.title_guess:  # a name repeated from a similar work's title: not used
                how.append(ui.caption(tr("icon_ai_id_title_guess", model=ICON_PROVIDER.model)))
            elif aiid is not None and not aiid.art and not aiid.error:  # the model could not identify it either
                conf = tr("icon_conf_" + (aiid.confidence or "low"))
                how.append(ui.caption(tr("icon_ai_id_none", model=ICON_PROVIDER.model, conf=conf)))
            how.append(similar_works_html(ident))
            how.append(subjects_html(subs))
        if ai:
            how.append(ui.caption(tr("icon_how_model", provider=provider_label())))
            if analysis.error:
                how.append(icon_ai_status(analysis))
        elif lookup and known:
            how.append(ui.caption(tr("icon_how_nomodel")))
        if known:
            how.append(ui.caption(tr("icon_l2_note")))
        if why:
            how.append(ui.caption(tr("icon_q_for", group=tr(f"icon_qg_{group}")) + f" ({why})"))
        if failed:
            how.append(ui.caption(tr("icon_sources_failed", names=join_list(failed))))
        if lookup and not ai:  # "the image stays on the server": only true when it was not sent to the model
            how.append(ui.caption(tr("icon_ai_x_template")))
        with st.container(key="icon_how"):
            with st.expander(tr("icon_how_h"), expanded=False):
                st.markdown("".join(h for h in how if h), unsafe_allow_html=True)

        # ---- Level 3: one short draft paragraph (AI), then the viewer's own text; guided questions collapsed
        facts = [(tr("icon_l2_h"), plain_segments(segs2, nums))] if segs2 else []
        with st.container(key="icon_l3"):
            l3 = ""
            if segs3:
                l3 = plain_html(segs3, docs, nums)[0] + ui.caption(tr("icon_ai_l3_by"))
            st.markdown(ui.level(tr("icon_l3_h"), tr("icon_l3_x"), l3), unsafe_allow_html=True)
            # session memory only: not part of the JSON record, never logged or saved anywhere
            st.text_area(tr("icon_l3_box"), key=f"icon_note_{key}", max_chars=3000, height=120)
            st.markdown(f'<span class="af-private">{ui.esc(tr("icon_l3_private"))}</span>', unsafe_allow_html=True)
            with st.expander(tr("icon_q_more"), expanded=False):
                answers = question_widgets(group, key)
            rec = interpretation_record(r, V, example, ident, data, summary, facts, listed, answers,
                                        ss.get(f"icon_note_{key}", ""))
            download_interpretation(rec, group, example, data, key)


def aesthetics(attrs, description, V):
    names = list(inf.NAMES)
    pct = inf.percentiles(attrs, PCT)
    val = dict(zip(names, attrs)); pc = dict(zip(names, pct))
    n = PCT["n_train"]
    st.caption(tr("aesthetics_intro", n=n))
    key_rows = [(i18n.attribute(L, k), fmt_value(k, val[k]), tr(f"pct_{k}", p=int(round(pc[k])), n=n), pc[k])
                for k in KEY_ATTRS]
    st.markdown(ui.card(ui.key_attr_rows(key_rows), tr("attrs_key_h")), unsafe_allow_html=True)
    palette_section(V["palette"])
    aesthetic_properties(V["aesthetic"])
    rows = lambda keys: ui.attr_rows([(i18n.attribute(L, k), fmt_value(k, val[k]),  # noqa: E731
                                       pct_label(int(round(pc[k]))), pc[k]) for k in keys])
    with st.expander(tr("attrs_more")):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            st.markdown(ui.card(rows(GROUPS["group_luminance"]), tr("group_luminance")), unsafe_allow_html=True)
            st.markdown(ui.card(rows(GROUPS["group_contrast"]), tr("group_contrast")), unsafe_allow_html=True)
        with c2:
            st.markdown(ui.card(rows(GROUPS["group_colour"]), tr("group_colour")), unsafe_allow_html=True)
        with c3:
            e = GROUPS["group_edges"]
            st.markdown(ui.card(ui.quadrants(M, [val[k] for k in e[1:]]) + rows(e), tr("group_edges")),
                        unsafe_allow_html=True)
        hb = [f"hue_bin_{i}" for i in range(8)]
        h1, h2 = st.columns([5, 7], gap="medium")
        with h1:
            st.markdown(f'<div class="af-section">{ui.esc(tr("group_hue"))}</div>', unsafe_allow_html=True)
            st.caption(tr("hue_help"))
            st.plotly_chart(ui.hue_wheel(M, [float(val[k]) for k in hb], [i18n.attribute(L, k) for k in hb]),
                            theme=None, config={"displayModeBar": False}, key="hue")
        with h2:
            st.markdown(ui.card(rows(hb)), unsafe_allow_html=True)
        st.markdown(ui.card(f'<div class="af-desc">{ui.esc(i18n.description(L, description))}</div>', tr("description")),
                    unsafe_allow_html=True)


# ---------------------------------------------------------------- compare
def page_compare():
    section(tr("compare_title"), tr("compare_intro"))
    if GALLERY:  # examples only
        st.info(tr("gallery_mode_note"))
        ups = []
    else:
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            ups = st.file_uploader(tr("compare_upload"), type=UPLOAD_TYPES, accept_multiple_files=True,
                                   help=tr("upload_help", formats=FORMATS), key="cmp_upload")
        with c2:
            st.markdown(scope_html(), unsafe_allow_html=True)
    picks = st.multiselect(tr("compare_examples"), list(range(len(EXAMPLES))), max_selections=4,
                           format_func=lambda i: caption(EXAMPLES[i]), key="cmp_examples")
    items = [(u.name, u.getvalue(), "upload", None) for u in ups or []] + \
        [(caption(EXAMPLES[i]), file_bytes(EXAMPLES[i]["path"]), EXAMPLES[i]["file"], EXAMPLES[i]) for i in picks]
    if len(items) > 4:
        st.caption(tr("compare_max"))
        items = items[:4]
    if len(items) < 2:
        st.info(tr("compare_need"))
        return
    results_ = []
    for name, data, what, example in items:
        status, _, r = analyse_checked(data, f"compare {what}")
        if status == "model":  # the same for every item: say it once and stop
            st.error(tr("error_model"))
            return
        if status != "ok":
            st.error(f'{tr(ERRORS[status])} ({name})')
            continue
        results_.append((name, data, r, example))
    labels = [emo(e) for e in EMOS]
    sentiments = [i18n.sentiment(L, inf.SENTIMENT[e]) for e in EMOS]
    with st.container(key=f"cmp_grid_{len(results_)}"):  # 2-4 columns; 2 x 2 on narrow screens, 1 on phones (ui.css)
        for j, (name, data, r, example) in enumerate(results_):
            with st.container(key=f"cmp_item_{j}"):
                st.image(thumbnail_bytes(data), width="stretch", alt=name)
                st.markdown(f'<div class="af-meta">{j + 1}. {ui.esc(name)}</div>', unsafe_allow_html=True)
                st.markdown(card_html(r, compact=True), unsafe_allow_html=True)
                st.markdown(settings_html(r), unsafe_allow_html=True)
                st.plotly_chart(ui.distribution_chart(M, EMOS, labels, r["probs"], sentiments, tr("prob_axis"),
                                                      height=320, font_size=13),
                                theme=None, config={"displayModeBar": False}, key=f"cmp_{j}")
                download_record(r, data, example, f"cmp{j}_{hashlib.sha1(data).hexdigest()[:8]}")
    st.markdown(f'<div class="af-section">{ui.esc(tr("compare_chart"))}</div>', unsafe_allow_html=True)
    st.plotly_chart(ui.compare_chart(M, EMOS, labels, [(f"{j + 1}. {n}", r["probs"]) for j, (n, _, r, _) in
                                                       enumerate(results_)], tr("prob_axis")),
                    theme=None, config={"displayModeBar": False}, key="cmp_all")


@st.cache_data(show_spinner=False, max_entries=32)
def thumbnail_bytes(data: bytes, size: int = 480) -> Image.Image:
    im = inf.center_square(core.load_upload(data))
    im.thumbnail((size, size))
    return im


# ---------------------------------------------------------------- about (restyled in stage 2)
def page_about():
    section(tr("about_title"))
    R = {r["key"]: r for r in RESULTS["rows"]}
    st.markdown(ui.card(ui.esc(tr("about_method")).replace("\n\n", "<br><br>"), tr("about_method_h")), unsafe_allow_html=True)
    emotion_categories()
    llm = (" " + tr("about_panofsky_llm", provider=provider_label())) if ICON_LLM else ""
    st.markdown(ui.card(ui.esc(tr("about_panofsky") + llm), tr("about_panofsky_h")), unsafe_allow_html=True)
    st.markdown(tr("about_models"))
    H = RESULTS["holdout"]
    st.markdown(f"### {tr('about_holdout_h')}")
    hcols = ("softce", "macro_f1", "anger_fear_ap", "neg_f1")
    head = "".join(f"<th>{ui.esc(tr(c))}</th>" for c in ("col_model", "col_softce", "col_macro_f1", "col_ap", "col_neg"))
    body = "".join(f"<tr><td>{ui.esc(tr('row_h_' + k))}</td>"
                   + "".join(f"<td>{H['rows'][k][m][0]:.4f} ± {H['rows'][k][m][1]:.4f}</td>" for m in hcols) + "</tr>"
                   for k in inf.MODES)
    st.markdown(ui.card(f'<table class="af-table" style="width:100%;border-collapse:collapse"><thead><tr>{head}</tr>'
                        f"</thead><tbody>{body}</tbody></table>"), unsafe_allow_html=True)
    st.caption(tr("about_holdout_note", n=H["n"]))
    st.markdown(f"### {tr('about_results_h')}")
    head = "".join(f"<th>{ui.esc(tr(c))}</th>" for c in ("col_model", "col_macro_f1", "col_acc", "col_ap", "col_neg"))
    body = ""
    for k in ("baseline", "b32", "l14_r1", "primary"):
        r = R[k]
        cells = "".join(f"<td>{r[m][0]:.3f} ± {r[m][1]:.3f}</td>" for m in ("macro_f1", "acc", "anger_fear_ap", "neg_f1"))
        style = ' style="font-weight:600"' if k == "primary" else ""
        body += f"<tr{style}><td>{ui.esc(tr('row_' + k))}</td>{cells}</tr>"
    table = (f'<table class="af-table" style="width:100%;border-collapse:collapse"><thead><tr>{head}</tr></thead>'
             f"<tbody>{body}</tbody></table>"
             "<style>.af-table th,.af-table td{text-align:left;padding:.55rem .6rem;border-bottom:1px solid var(--af-border);"
             "font-variant-numeric:tabular-nums}.af-table th{color:var(--af-muted);font-weight:600;font-size:1rem}</style>")
    st.markdown(ui.card(table), unsafe_allow_html=True)
    st.caption(tr("about_results_note", n=RESULTS["n_test"]))
    b = RESULTS["primary_vs_baseline_macro_f1"]
    st.caption(tr("about_boot", d=b["diff"], lo=b["ci"][0], hi=b["ci"][1]))
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown(ui.card(ui.esc(tr("about_anger", n=RESULTS["anger_test_support"], f1=R["primary"]["anger_f1"][0],
                                      sd=R["primary"]["anger_f1"][1])), tr("about_anger_h")), unsafe_allow_html=True)
    with a2:
        st.markdown(ui.card(ui.esc(tr("about_subjective")), tr("about_subjective_h")), unsafe_allow_html=True)
    st.markdown(ui.card(ui.esc(tr("about_changelog")).replace("\n\n", "<br><br>"), tr("about_changelog_h")),
                unsafe_allow_html=True)
    st.markdown(ui.card(ui.esc(tr("about_context")) + f'<div class="af-muted" style="margin-top:.6rem">{ui.esc(tr("about_privacy") + " " + ai_privacy())}</div>',
                        tr("about_context_h")), unsafe_allow_html=True)


{"analyse": page_analyse, "compare": page_compare, "about": page_about}[ss.page]()
st.markdown(ui.footer(tr("footer")), unsafe_allow_html=True)  # every page
with st.sidebar:
    if "engine_ready" in ss:
        st.caption(tr("device", device=engine().device.type.upper()))
