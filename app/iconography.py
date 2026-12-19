"""Levels 2 and 3 of the iconological reading (after Panofsky): identify the artwork, suggest possible subjects, gather
sources and write Level 2 from them (templates), and, if the viewer opts in, a cited Level 2 and a draft Level 3 from
Claude (Anthropic API).

No Streamlit, no torch: the app calls these functions and owns caching, session state and the opt-in.

1. Identify   index_for() gives the artwork index: app/assets/wikiart_index.npz (scripts/build_wikiart_index.py;
              gitignored, built locally) in full mode, else the compact Cloud index (scripts/build_cloud_index.py)
              downloaded from the public Hugging Face dataset in CLOUD_INDEX, pinned by commit and SHA-256.
              match() compares an image's L2-normalised CLIP ViT-L/14@336 embedding (inference.encode "g")
              with the index by cosine similarity; below the threshold the artwork is "not recognised". A missing or
              mismatched index means every upload is not recognised. Gallery examples are known by their artwork ID
              and need no index (gallery mode on Streamlit Cloud has none).
2. Sources    gather_sources(): WikiArt metadata (from the index, no network), Wikidata (depicts P180, main subject
              P921, Iconclass P1257, commissioned by P88, location P276, collection P195, inception P571), the English
              Wikipedia summaries of the artwork and the artist, and the Met / Art Institute of Chicago / Cleveland
              Museum of Art open-access APIs when Wikidata links the work to one of them. Every request has a timeout
              and every failure is caught: a source that cannot be reached is reported, never raised.
   Subjects   possible_subjects(): CLIP zero-shot scores of the image embedding against a curated list of Iconclass
              subjects (app/assets/iconclass_subjects.json / .npz, app/build_iconclass_subjects.py): local, no network.
3. Level 2    compose_level2(): cited sentences in English or Traditional Chinese (i18n.py) from the sources of the
              identified artwork, or of the CLIP top-k most similar WikiArt works when the image is not identified.
              No model, no network beyond the source lookups; the image never leaves the server.
4. LLM draft  analyse(): one request to the provider (provider()), sent only after the viewer ticks the opt-in box:
                anthropic  Claude through the Anthropic API (anthropic SDK), model CLAUDE_MODEL, key ANTHROPIC_API_KEY
                           (Streamlit secrets, then the environment). On whenever a key is set, unless
                           ICON_LLM_ENABLED is "off"/"false"/"0"/"no".
                template   no model (no key, ICON_LLM_ENABLED off, or the request failed): Level 2 is assembled from
                           the Wikidata / Iconclass / Wikipedia / museum facts, with no Level 3 draft
              Cost guards: MAX_OUTPUT_TOKENS per answer, thinking off, the image at most IMAGE_MAX_PX, SYSTEM + image
              prompt-cached, and every complete answer kept in memory by image SHA-256 + prompt (_ANSWERS), so a rerun
              or another session asking the same thing is not billed again.
              The sources go into the prompt as numbered documents and the model must end each factual sentence
              with [n] citations, or [image] for what is only visible; parse_cited() turns them into links and marks
              passages without either. check_segments() then re-marks a sentence that cites the Level 1 description
              for more than it contains as [image], shows an [image] sentence that names a figure or subject as
              uncited, and flags emotion estimates worded as viewers' feelings.

Network calls happen only inside gather_sources() (artwork titles and artists, never the image) and analyse() (the
image, its Level 1 text and the sources, to Anthropic), and the app calls analyse() only after the viewer ticks the
opt-in box.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import logging
import os
import re
import shutil
import threading
import time
import zipfile
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import numpy as np

import core
import i18n

LOG = logging.getLogger("artfae.iconography")  # model errors: status, error type and request ID, never keys or prompts
TIMING = logging.getLogger("artfae.timing")  # one INFO line per step: "timing <step> 1.23 s k=v"; never URLs or text


@contextmanager
def timed(step: str, **fields):
    """Log how long a step took (server log only): the step name, seconds, and plain fields (host, model, sizes).
    Callers must not pass URLs with queries, titles, file names, keys or prompts. Logged also when the step raises."""
    t = time.perf_counter()
    try:
        yield
    finally:
        extra = "".join(f" {k}={v}" for k, v in fields.items())
        TIMING.info("timing %s %.2f s%s", step, time.perf_counter() - t, extra)
_LAST_ERROR = threading.local()  # per session thread: the last model error's status (e.g. "HTTP 404 NOT_FOUND")
INDEX_FILE = core.ASSETS / "wikiart_index.npz"
INDEX_49K_FILE = core.ASSETS / "wikiart_index.artemis49k.npz"  # backup of the 49,011-work index (Cloud used it until 1.13.0)
# Provisional. Calibrated on the index (scripts/build_wikiart_index.py --calibrate) and on perturbed copies of the 12
# gallery examples; see app/README.md, "Artwork identification".
DEFAULT_THRESHOLD = 0.95
DEFAULT_MARGIN = 0.02  # top-1 must also beat the nearest different artwork by this much (ICON_MATCH_MARGIN)
DUPLICATE_SIM = 0.97   # index entries this similar to the top-1 are the same image filed twice: not "different"
# The index for Streamlit Cloud (scripts/build_cloud_index.py): float16 CLIP embeddings + metadata, no images. Since
# 1.13.0 the extended index, byte-identical to the local app/assets/wikiart_index.npz: since 1.14.2 117,713 works
# (80,031 ArtEmis + 37,681 WikiArt-only + 1 curated from Wikidata, revision 097dd2b3…); 1.13.0-1.14.1 117,712
# (revision f49fc903…); before, wikiart_index_cloud.npz (49,011 ArtEmis works, revision b2864661…).
# Downloaded at startup; any other bytes (another commit, a changed or truncated file) are refused.
CLOUD_INDEX = {"repo": "nawazishpatana/artfae-wikiart-index", "file": "wikiart_index_full.npz",
               "revision": "097dd2b37ddc4ddbb0e17eb446ba470d54cb5a80",
               "sha256": "9f3c0a6acbeba45049ca5906a29af5abf56da534179580d9399d359ad46856e5"}
NEIGHBOURS = 3         # an unidentified image: Level 2 reports the sources of this many most similar WikiArt works
SUBJECTS_JSON = core.ASSETS / "iconclass_subjects.json"
SUBJECTS_NPZ = core.ASSETS / "iconclass_subjects.npz"
TOP_SUBJECTS = 3       # possible subjects shown for an upload, at most
SUBJECT_WITHIN = 0.04  # ... and only those within this much raw CLIP similarity of the best one
ICONCLASS_URL = "https://iconclass.org/"
EXAMPLES_URL = "https://query.wikidata.org/embed.html#"
# label languages for the examples grid: Traditional Chinese variants only (never Simplified), then English
EXAMPLE_LABEL_LANGS = {"en": "en", "zh": "zh-tw,zh-hant,zh-hk,en"}


def examples_query(qid: str, lang: str = "en") -> str:
    """SPARQL for the subject's examples: paintings (P31 Q3305213) with a Commons image (P18) whose depicts (P180)
    or main subject (P921) is the subject's Wikidata item, shown as an image grid."""
    if not re.fullmatch(r"Q[1-9]\d*", qid or ""):
        raise ValueError(f"not a Wikidata item id: {qid!r}")
    langs = EXAMPLE_LABEL_LANGS.get(lang, "en")
    return ("#defaultView:ImageGrid\n"
            "SELECT DISTINCT ?painting ?paintingLabel ?image WHERE {\n"
            f"  {{ ?painting wdt:P180 wd:{qid} }} UNION {{ ?painting wdt:P921 wd:{qid} }}\n"
            "  ?painting wdt:P31 wd:Q3305213 ; wdt:P18 ?image .\n"
            f'  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "{langs}". }}\n'
            "}\nLIMIT 200")


def examples_url(qid: str, lang: str = "en") -> str:
    """"See examples": the Wikidata Query Service image grid of examples_query (Commons images, no login).
    Checked 2026-12-08 for all 46 curated subjects: every query returns paintings with images."""
    return EXAMPLES_URL + quote(examples_query(qid, lang), safe="")


def iconclass_url(notation: str) -> str:
    """The notation's definition page: iconclass.org/ plus the notation fully percent-encoded, brackets and spaces
    included (71A311 -> https://iconclass.org/71A311; 11H(JOHN THE BAPTIST) -> /11H%28JOHN%20THE%20BAPTIST%29).
    iconclass.org redirects it to its /en/ page (200; checked 2026-12-19). Note that iconclass.org answers 200 for any
    notation, so only notations whose definition its JSON returned are ever linked."""
    return f"{ICONCLASS_URL}{quote(notation, safe='')}"
MAX_ICONCLASS = 5      # Iconclass notations looked up per artwork
PROVIDERS = ("anthropic", "template")
CLAUDE_MODEL = "claude-haiku-5-5"  # the one place to change the model (Anthropic model ID, no date suffix)
MAX_OUTPUT_TOKENS = 800    # per answer (Level 2 + the Level 3 draft): a cost cap; a longer answer is cut off
THINKING = {"type": "disabled"}  # no thinking tokens, so all MAX_OUTPUT_TOKENS go to the answer (Haiku 5.5: allowed
#                                  at its default effort, medium)
IMAGE_MAX_PX = 1024        # the image sent is downscaled to fit this square (fewer image tokens)
MAX_RETRIES = 1            # the SDK's own retries (429, 5xx, 529 overloaded, connection), with backoff
CANDIDATE_MIN = 0.80       # no confirmed match: index works at least this similar are candidates for the AI model
# no confirmed match, but the most similar work is close and clearly ahead of the next different one: shown as
# "Probably: <title> (not verified)" (probable()); with the AI opt-in only if the model picks it too
PROBABLE_MIN = 0.88
PROBABLE_GAP = 0.05
ARTIST_TOP = 5             # no confirmed match: if ARTIST_SHARED of the ARTIST_TOP most similar distinct works (each >=
ARTIST_SHARED = 4          # ARTIST_MIN) are by one artist, the page says "Probably by <artist> (not verified)"
ARTIST_MIN = 0.85
ID_MAX_TOKENS = 300        # the identification answer (JSON) is short
ID_VERSION = "2026-12-18.3"  # bump when ID_SYSTEM, ID_TASK or ID_SCHEMA change: cached identifications are not reused
PROMPT_VERSION = "2026-12-18.2"  # bump when SYSTEM, the task texts or parsing change: old cached answers are not reused
ANSWER_CACHE_MAX = 256           # model answers kept in memory (this process only; never written to disk)
SOURCE_CACHE_MAX = 256           # complete source lookups kept in memory, per artwork (same rules as the answers)
LLM_TIMEOUT = 180          # seconds for one model request
TIMEOUT = 8  # seconds per HTTP request (Wikipedia, museums)
WIKIDATA_TIMEOUT = 20      # the SPARQL endpoint often needs 5-10 s for the first query
WIKIDATA_RETRY_WAIT = 1.0  # seconds before the one retry of a failed Wikidata query
YEAR_TOLERANCE = 5         # a title shared by several of the artist's works: the work whose inception year is nearest
#                            to the slug's year, if within this many years and unique
USER_AGENT = "ArtFAE-Net-demo/1.12 (research prototype; iconological reading)"
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"  # wbsearchentities: an AI-identified work by its title
VISION_URL = "https://vision.googleapis.com/v1/images:annotate"  # Google Cloud Vision, WEB_DETECTION (reverse search)
VISION_TIMEOUT = 20        # seconds for the reverse image search; on timeout it is skipped
VISION_MAX_RESULTS = 20    # pages with the image asked from Vision
WEB_CANDIDATES = 3         # reverse-search pages offered to the model as candidates, at most
MUSEUM_DOMAINS = ("metmuseum.org", "artic.edu", "clevelandart.org", "nga.gov", "rijksmuseum.nl", "louvre.fr",
                  "britishmuseum.org", "moma.org", "tate.org.uk", "nationalgallery.org.uk", "getty.edu",
                  "philamuseum.org", "mfa.org", "harvardartmuseums.org", "smk.dk", "musee-orsay.fr", "museodelprado.es",
                  "uffizi.it", "belvedere.at", "hermitagemuseum.org", "vam.ac.uk", "artmuseum.princeton.edu",
                  "lacma.org", "si.edu", "albertina.at", "staedelmuseum.de", "nationalmuseum.se",
                  "nasjonalmuseet.no", "kunsthalle-bremen.de", "khm.at", "smb.museum", "pinakothek.de", "wga.hu")
WIKIPEDIA_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"
MUSEUMS = {  # Wikidata collection QID -> (name, how the object is found)
    "Q160236": "The Metropolitan Museum of Art",
    "Q239303": "Art Institute of Chicago",
    "Q657415": "Cleveland Museum of Art",
}
L2, L3 = "@@LEVEL2@@", "@@LEVEL3@@"  # section markers the model writes; never shown


# ---------------------------------------------------------------- 1. identify
META_FIELDS = ("artwork_id", "artist", "title", "year", "style")
CLOUD_FIELDS = META_FIELDS + ("url",)  # the Cloud index also carries each work's WikiArt URL
# the extended index (scripts/build_wikiart_full_index.py): whether the work is in ArtEmis ("artemis", with the
# annotators' votes) or WikiArt only ("wikiart", no votes), and the ArtEmis votes' top emotion, its share and count
FULL_FIELDS = CLOUD_FIELDS + ("source", "viewer_top", "viewer_share", "n_votes")


@dataclass
class Index:
    """Kept small, as cloud_live runs in about 2 GB: float16 embeddings (about 181 MB for 117,713 artworks) and the
    metadata as one UTF-8 blob of JSON lines, decoded one row at a time (fixed-width string arrays would add ~80 MB)."""
    embeddings: np.ndarray  # (N, 768) float16, L2-normalised; scored in float32 chunks
    meta: bytes | np.ndarray  # one JSON array per artwork, in `fields` order (bytes, or a memory-mapped uint8 array)
    offsets: np.ndarray     # (N + 1,) int64: row i is meta[offsets[i]:offsets[i + 1]]
    clip: str
    fields: tuple = META_FIELDS  # stored in the file since the Cloud index (older files: META_FIELDS)
    built: str = ""

    def __len__(self):
        return len(self.embeddings)

    def row(self, i: int, score: float | None = None) -> dict:
        m = self.meta[self.offsets[i]:self.offsets[i + 1]]
        vals = json.loads(m if isinstance(m, bytes) else m.tobytes())
        return {**dict(zip(self.fields, vals)), "score": score}

    def artwork_ids(self) -> list:
        return [self.row(i)["artwork_id"] for i in range(len(self))]


def save_index(path, embeddings, rows, clip: str, built: str = "", fields: tuple = META_FIELDS) -> None:
    """Write an index file (a path or a binary file object). rows: one dict per embedding row with the `fields` keys
    (str values). Deterministic: fixed member order and zip timestamps, so the same input gives the same bytes."""
    lines = [json.dumps([str(r[k]) for k in fields], ensure_ascii=False).encode("utf-8") for r in rows]
    if len(lines) != len(embeddings):
        raise ValueError(f"{len(embeddings)} embeddings but {len(lines)} metadata rows")
    offsets = np.concatenate([[0], np.cumsum([len(b) for b in lines])]).astype(np.int64)
    arrays = {"embeddings": np.asarray(embeddings, np.float16), "meta": np.frombuffer(b"".join(lines), np.uint8),
              "offsets": offsets, "clip": np.array(clip), "built": np.array(built), "fields": np.array(list(fields))}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            b = io.BytesIO()
            np.lib.format.write_array(b, arr, allow_pickle=False)
            z.writestr(info, b.getvalue())


def index_cache_dir() -> Path:
    """Where the Cloud index's arrays are unpacked for memory-mapping: ICON_INDEX_CACHE, else ~/.cache/artfae-index
    (outside the repository; on Streamlit Cloud next to the Hugging Face cache)."""
    return Path(os.environ.get("ICON_INDEX_CACHE") or Path.home() / ".cache" / "artfae-index")


def _mapped_member(npz, name: str, directory: Path, key: str) -> np.ndarray:
    """One array of an index file, read-only and memory-mapped: the zip member (a plain .npy) is streamed once to
    <directory>/<key>.<name>.npy (zipfile checks its CRC; written to a temporary name, then renamed), and reused while
    its size matches. key: the index file's SHA-256, so another file never reuses it. The pages are file-backed:
    the kernel can drop them under memory pressure instead of the process being killed."""
    dst = Path(directory) / f"{key}.{name}.npy"
    with zipfile.ZipFile(npz) as zf:
        info = zf.getinfo(f"{name}.npy")
        if not (dst.is_file() and dst.stat().st_size == info.file_size):
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                with zf.open(info) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                os.replace(tmp, dst)
            finally:
                tmp.unlink(missing_ok=True)
    return np.load(dst, mmap_mode="r", allow_pickle=False)


def load_index(path=INDEX_FILE, clip: str | None = None, mmap_key: str | None = None) -> Index | None:
    """The artwork index, or None when it is missing, unreadable or from another CLIP (clip: model@revision).
    mmap_key (the file's SHA-256): embeddings and metadata memory-mapped from index_cache_dir() instead of copied
    into memory (falls back to memory when that folder cannot be written)."""
    try:
        with np.load(Path(path), allow_pickle=False) as z:
            stored_clip = str(z["clip"])
            if clip is not None and stored_clip != clip:
                return None
            emb = meta = None
            if mmap_key:
                try:
                    emb = _mapped_member(path, "embeddings", index_cache_dir(), mmap_key)
                    meta = _mapped_member(path, "meta", index_cache_dir(), mmap_key)
                except OSError as e:
                    LOG.warning("artwork index: not memory-mapped (%s); loaded into memory", type(e).__name__)
                    emb = meta = None
            if emb is None:
                emb, meta = np.asarray(z["embeddings"], np.float16), z["meta"].tobytes()
            idx = Index(emb, meta, np.asarray(z["offsets"], np.int64), stored_clip,
                        tuple(str(f) for f in z["fields"]) if "fields" in z.files else META_FIELDS,
                        str(z["built"]) if "built" in z.files else "")
    except Exception:  # noqa: BLE001  (missing file, truncated download, old format: all mean "no index")
        return None
    if idx.embeddings.dtype != np.float16:
        return None
    if idx.embeddings.ndim != 2 or len(idx.offsets) != len(idx.embeddings) + 1:
        return None
    return idx


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_cloud_index(clip: str | None = None, spec: dict = CLOUD_INDEX, path=None) -> Index | None:
    """The Cloud index: downloaded from the Hugging Face dataset at the pinned commit (or read from `path`, e.g. a
    local copy for tests), then checked against the pinned SHA-256 before it is loaded. None (logged) on any failure:
    then uploads are "not recognised", as without an index."""
    try:
        if path is None:
            from huggingface_hub import hf_hub_download
            token = os.environ.get("HF_TOKEN") or None  # not needed: the dataset is public
            with timed("index_download", file=spec["file"]):  # a no-op when it is in the Hugging Face cache
                path = hf_hub_download(spec["repo"], spec["file"], repo_type="dataset", revision=spec["revision"],
                                       token=token)
        with timed("index_sha256"):
            sha = file_sha256(path)
    except Exception as e:  # noqa: BLE001  (offline, hub down, unknown revision)
        LOG.warning("cloud index: download failed (%s: %s)", type(e).__name__, str(e)[:200])
        return None
    if sha != spec["sha256"]:
        LOG.warning("cloud index: SHA-256 %s does not match the pinned %s; not used", sha, spec["sha256"])
        return None
    with timed("index_load", mmap=True):
        idx = load_index(path, clip, mmap_key=sha)
    if idx is None:
        LOG.warning("cloud index: %s could not be read or is for another CLIP model", spec["file"])
    return idx


INDEX_MODES = ("auto", "local", "hub", "off")


def index_mode(secrets=None) -> str:
    """ICON_INDEX from the environment, else Streamlit secrets, else "auto": where the artwork index comes from.
    auto: the local file in full mode when it exists, else the Cloud index from the hub; local: the local file only;
    hub: the Cloud index only (ICON_INDEX_PATH: a local copy of it, still checked against the pinned SHA-256); off."""
    raw = os.environ.get("ICON_INDEX")
    if raw is None and secrets is not None:
        try:
            raw = secrets.get("ICON_INDEX")
        except Exception:  # noqa: BLE001  (no secrets.toml)
            raw = None
    raw = str(raw or "auto").strip().lower()
    return raw if raw in INDEX_MODES else "auto"


def index_for(app_mode: str, mode: str, clip: str | None = None) -> Index | None:
    """The artwork index for this app mode (gallery mode has no uploads, so none)."""
    if app_mode == "gallery" or mode == "off":
        return None
    if mode == "local" or (mode == "auto" and app_mode == "full" and INDEX_FILE.exists()):
        return load_index(INDEX_FILE, clip=clip)  # the module's current INDEX_FILE, not the default bound at import
    return fetch_cloud_index(clip, path=os.environ.get("ICON_INDEX_PATH") or None)


def threshold(secrets=None) -> float:
    """ICON_MATCH_THRESHOLD from the environment, else Streamlit secrets, else DEFAULT_THRESHOLD; must be in (0, 1]."""
    raw = os.environ.get("ICON_MATCH_THRESHOLD")
    if raw is None and secrets is not None:
        try:
            raw = secrets.get("ICON_MATCH_THRESHOLD")
        except Exception:  # noqa: BLE001  (no secrets.toml)
            raw = None
    try:
        t = float(raw) if raw is not None else DEFAULT_THRESHOLD
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD
    return t if 0 < t <= 1 else DEFAULT_THRESHOLD


def margin(secrets=None) -> float:
    """ICON_MATCH_MARGIN from the environment, else Streamlit secrets, else DEFAULT_MARGIN; must be in [0, 1)."""
    raw = os.environ.get("ICON_MATCH_MARGIN")
    if raw is None and secrets is not None:
        try:
            raw = secrets.get("ICON_MATCH_MARGIN")
        except Exception:  # noqa: BLE001  (no secrets.toml)
            raw = None
    try:
        m = float(raw) if raw not in (None, "") else DEFAULT_MARGIN
    except (TypeError, ValueError):
        return DEFAULT_MARGIN
    return m if 0 <= m < 1 else DEFAULT_MARGIN


def match(index: Index | None, embedding, thresh: float, min_gap: float = DEFAULT_MARGIN,
          k: int = NEIGHBOURS) -> dict:
    """{"recognised", "score" (top-1 cosine similarity), "artwork" (index row, only when recognised), "next" (the
    nearest *different* artwork: index row with its score), "gap" (score - next score), "reason" (None | "threshold" |
    "margin"), "neighbours" (the k most similar distinct artworks, index rows with scores, most similar first)}. Recognised only if score >= thresh and gap >= min_gap. Entries within DUPLICATE_SIM of the top-1 are
    the same image filed twice in WikiArt, so they are skipped when looking for the next different artwork."""
    none = {"recognised": False, "score": None, "artwork": None, "next": None, "gap": None, "reason": None,
            "neighbours": []}
    if index is None or embedding is None:
        return none
    q = np.asarray(embedding, np.float32).reshape(-1)
    if q.shape[0] != index.embeddings.shape[1]:
        return none
    q = q / (np.linalg.norm(q) or 1.0)
    E, step = index.embeddings, 8192  # float16 in memory; each chunk in float32 for BLAS (about 25 MB at a time)
    s = np.concatenate([E[i:i + step].astype(np.float32) @ q for i in range(0, len(E), step)])
    top = np.argpartition(-s, min(50, len(s) - 1))[:51] if len(s) > 51 else np.arange(len(s))
    top = top[np.argsort(-s[top])]
    i = int(top[0])
    score = float(s[i])
    lead = E[i].astype(np.float32)
    j = next((int(k) for k in top[1:] if float(E[int(k)].astype(np.float32) @ lead) < DUPLICATE_SIM), None)
    nxt = index.row(j, float(s[j])) if j is not None else None
    gap = score - float(s[j]) if j is not None else 1.0
    reason = "threshold" if score < thresh else "margin" if gap < min_gap else None
    picked: list = []  # distinct artworks: skip entries within DUPLICATE_SIM of one already picked
    for c in top:
        c = int(c)
        e = E[c].astype(np.float32)
        if all(float(E[p].astype(np.float32) @ e) < DUPLICATE_SIM for p in picked):
            picked.append(c)
        if len(picked) == max(k, ARTIST_TOP):
            break
    rows = [index.row(c, float(s[c])) for c in picked]
    return {"recognised": reason is None, "score": score, "artwork": index.row(i, score) if reason is None else None,
            "next": nxt, "gap": gap, "reason": reason, "neighbours": rows[:k],
            "artist_guess": artist_guess(rows[:ARTIST_TOP]) if reason is not None else None}


def curated_qid(art: dict) -> str | None:
    """The Wikidata item of an index work added from the curated list (scripts/add_extra_works.py: source
    "wikidata", artwork_id "Wikidata/<artist-slug>_<QID>"); None for any other work."""
    if not art or art.get("source") != "wikidata":
        return None
    q = (art.get("artwork_id") or "").rsplit("_", 1)[-1]
    return q if re.fullmatch(r"Q[1-9]\d*", q) else None


def artist_slug(artwork_id: str) -> str:
    """"Fauvism/abraham-manievich_camden-1923" -> "abraham-manievich" (WikiArt's artist ID)."""
    return (artwork_id or "").split("/", 1)[-1].partition("_")[0]


def artist_guess(rows: list) -> dict | None:
    """No confirmed match: {"artist", "artist_slug", "n", "of", "works"} when at least ARTIST_SHARED of these rows (the
    ARTIST_TOP most similar distinct works, most similar first) with score >= ARTIST_MIN are by one artist (by
    WikiArt artist ID), else None. works: that artist's rows among them. A guess about the artist only."""
    top = rows[:ARTIST_TOP]
    by: dict = {}
    for r in top:
        a = artist_slug(r.get("artwork_id", ""))
        if a and (r.get("score") or 0) >= ARTIST_MIN:
            by.setdefault(a, []).append(r)
    best = max(by.values(), key=len, default=[])
    if len(best) < ARTIST_SHARED:
        return None
    return {"artist": best[0].get("artist") or artist_slug(best[0]["artwork_id"]), "artist_slug":
            artist_slug(best[0]["artwork_id"]), "n": len(best), "of": len(top), "works": best}


def known(example: dict) -> dict:
    """A gallery example: identified by its artwork ID, no index needed (score None = not a similarity match)."""
    artist, title, year = core.example_parts(example, "")
    return {"recognised": True, "score": None, "next": None, "gap": None, "reason": None, "neighbours": [],
            "artwork": {"artwork_id": example["artwork_id"], "artist": artist, "title": title, "year": year,
                        "style": example.get("style", ""), "score": None}}


# ---------------------------------------------------------------- 2. sources
@dataclass
class Source:
    kind: str    # "wikiart" | "wikidata" | "iconclass" | "wikipedia" | "museum" | "level1"
    title: str   # shown as the link text and given to the model as the document title
    url: str     # "" for Level 1 (the app's own description)
    text: str    # what the model may cite
    facts: list = field(default_factory=list)  # [(field slug, value)]: the template Level 2 (no model)
    facts_zh: dict = field(default_factory=dict)  # field slug -> value with Traditional Chinese labels where they exist


@dataclass
class Sources:
    items: list = field(default_factory=list)
    failed: list = field(default_factory=list)  # names of sources that could not be reached
    qid: str | None = None  # the artwork's Wikidata item, when found (an AI identification is "checked" only then)


def http_get(url: str, params: dict | None = None):
    """GET -> parsed JSON. Raises on any network, HTTP or decoding error. Monkeypatched in the tests."""
    import requests
    with timed("http", host=urlsplit(url).hostname or "?"):
        r = requests.get(url, params=params, timeout=WIKIDATA_TIMEOUT if url.startswith(WIKIDATA_SPARQL) else TIMEOUT,
                         headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        r.raise_for_status()
        return r.json()


def slugs(artwork_id: str) -> tuple[str, str]:
    """'Early_Renaissance/pietro-perugino_the-adoration-of-the-magi-1473' -> ('pietro-perugino', 'the-adoration-...')."""
    a, _, t = artwork_id.split("/")[-1].partition("_")
    return a, t


_DUP_SUFFIX = re.compile(r"\(\d+\)$")


def wikiart_url(artwork_id: str) -> tuple[str, bool]:
    """(URL, exact). The ArtEmis ID is WikiArt's artist slug and image file name, which equals the artwork's page
    slug (20 of 20 random index entries open; 70 of 72 study entries match the URL WikiArt's API gave). File names
    ending in "(n)" (1,693 entries) are second images with the same name: their page slug is not derivable
    ("-n" opened for 3 of 10), so those link to the artist's WikiArt page instead (exact = False)."""
    a, t = slugs(artwork_id)
    if _DUP_SUFFIX.search(t):
        return f"https://www.wikiart.org/en/{a}", False
    return f"https://www.wikiart.org/en/{a}/{t}", True


def wikiart_source(art: dict) -> Source:
    rows = [("Title", art["title"]), ("Artist", art["artist"]), ("Date", art.get("year")), ("Style", art.get("style"))]
    text = "\n".join(f"{k}: {v}" for k, v in rows if v)
    url, exact = wikiart_url(art["artwork_id"])
    title = f"WikiArt: {art['artist']}, {art['title']}" + ("" if exact else " (artist page; the artwork's own page is "
                                                                          "not known)")
    return Source("wikiart", title, url, text)


def _norm(s: str) -> str:
    return re.sub(r"^(the|a|an) ", "", re.sub(r"[^a-z0-9 ]", "", s.lower()).strip())


_TITLE_STOP = {"the", "a", "an", "of", "in", "on", "at", "with", "and", "to", "for", "by", "from"}


def _title_words(s: str) -> frozenset:
    """A title's content words in any order: "Arrest of Christ" and "Christ's Arrest" -> {arrest, christ}."""
    s = re.sub(r"['’]s\b", "", s.lower())
    return frozenset(w for w in re.findall(r"[a-z0-9]+", s) if w not in _TITLE_STOP)


def _sparql(query: str, get) -> list:
    return get(WIKIDATA_SPARQL, {"query": query, "format": "json"})["results"]["bindings"]


def _val(b, k):
    return b.get(k, {}).get("value", "")


def _qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def wikidata_link(art: dict, get) -> tuple[str | None, str | None]:
    """(artwork QID, artist QID). The artwork by its WikiArt ID (P6002) when Wikidata has it, else among the artist's
    works (creator P170 = the artist's WikiArt ID) the one whose English label equals the title; when the slug gives a
    year, the work whose inception year is nearest to it (within YEAR_TOLERANCE, and unique). Only if no label equals
    the title: the one work whose label has the same content words in another order (_title_words, at least two words)
    and the same inception year ("Arrest of Christ", 1538 = "Christ's Arrest", 1538). Ambiguous = no artwork."""
    a, t = slugs(art["artwork_id"])
    t = _DUP_SUFFIX.sub("", t)  # "(n)": WikiArt's slug is unknown, so the direct lookup would never match
    rows = _sparql(f'SELECT ?i WHERE {{ ?i wdt:P6002 "{a}/{t}" }} LIMIT 2', get) if t == slugs(art["artwork_id"])[1] else []
    direct = _qid(_val(rows[0], "i")) if len(rows) == 1 else None
    rows = _sparql(f'''SELECT ?c ?i ?l (YEAR(?d) AS ?y) WHERE {{ ?c wdt:P6002 "{a}" .
        OPTIONAL {{ ?i wdt:P170 ?c ; rdfs:label ?l . FILTER(LANG(?l) = "en") OPTIONAL {{ ?i wdt:P571 ?d }} }} }}''', get)
    artist = _qid(_val(rows[0], "c")) if rows else None
    if direct:
        return direct, artist
    want = _norm(art["title"])
    years: dict = {}  # same-title works by this artist -> their inception years
    for b in rows:
        if _val(b, "l") and _norm(_val(b, "l")) == want:
            y = _val(b, "y")
            years.setdefault(_qid(_val(b, "i")), set()).update({int(y)} if re.fullmatch(r"-?\d+", y) else set())
    if not art.get("year"):
        return (next(iter(years)) if len(years) == 1 else None), artist
    y0 = int(art["year"])
    words = _title_words(art["title"])
    if not years and len(words) >= 2:  # no exact title: same words in another order, same year, one work only
        same = {_qid(_val(b, "i")) for b in rows if _val(b, "l") and _val(b, "y") == str(y0)
                and _title_words(_val(b, "l")) == words}
        return (same.pop() if len(same) == 1 else None), artist
    dist = {q: min(abs(y - y0) for y in ys) for q, ys in years.items() if ys}
    near = {q: d for q, d in dist.items() if d <= YEAR_TOLERANCE}
    best = [q for q, d in near.items() if d == min(near.values())] if near else []
    return (best[0] if len(best) == 1 else None), artist


def _plain(s: str) -> str:
    """Lower case, accents removed: "Buonarroti", "Michelangelo" -> comparable words."""
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def _name_words(s: str) -> set:
    return {w for w in re.findall(r"[a-z]+", _plain(s)) if len(w) >= 4}


# WikiArt files many works under the place they are in: "Sistine Chapel Ceiling Creation of Adam". The place goes
# before a Wikidata search (case-sensitive: a capitalised place name, then Chapel/Church/...; "Interior of a Church" stays).
_PLACE_PREFIX = re.compile(r"^(?:[A-Z][\w'’.]*\s+){1,3}(?:Chapel|Cathedral|Basilica|Church|Palace|Stanza|Loggia)"
                           r"(?:\s+(?:Ceiling|Vault|Frescoes?|Walls?)\b)?(?!\s+(?:Ceiling|Vault|Frescoes?|Walls?)\b)"
                           r"[\s:,;–—-]+(?=[A-Za-z])")
_TITLE_DATE = re.compile(r"\(\d+\)|\b(?:c\.\s*|ca\.\s*)?\d{3,4}(?:\s*[-–]\s*\d{2,4})?s?\b")


def clean_title(title: str) -> str:
    """A WikiArt title as Wikidata would label the work: the place prefix, dates, "(n)" and punctuation dropped.
    "Sistine Chapel Ceiling: Creation of Adam, 1510" -> "Creation of Adam". Never empty when the title is not."""
    t = _TITLE_DATE.sub(" ", _PLACE_PREFIX.sub("", (title or "").strip()))
    t = " ".join(re.sub(r"[^\w'’]+", " ", t).replace("_", " ").split())
    return t or " ".join(re.sub(r"[^\w'’]+", " ", title or "").split())


def _fulltext_ids(text: str, get) -> list:
    """Items with a creator (P170) found by Wikidata's full-text search for the artist and title; best effort."""
    try:
        hits = get(WIKIDATA_API, {"action": "query", "list": "search", "srsearch": f"{text} haswbstatement:P170",
                                  "srlimit": 10, "srnamespace": 0, "format": "json"})
        hits = ((hits or {}).get("query") or {}).get("search") or []
    except Exception:  # noqa: BLE001 - the label search alone is enough
        return []
    return [h["title"] for h in hits if isinstance(h, dict) and re.fullmatch(r"Q[1-9]\d*", str(h.get("title", "")))]


def wikidata_search(art: dict, get, strict: bool = False) -> tuple[str | None, str | None]:
    """(artwork QID, artist QID) for a work named by title and artist (no Wikidata link): Wikidata items whose label
    or alias matches the cleaned title (clean_title; wbsearchentities, best first), then items found by a full-text
    search for artist + cleaned title. Kept only if their creator (P170) shares a name word with the artist
    ("Michelangelo" = "Michelangelo Buonarroti"); full-text hits also need every content word of the title in their
    label. When the date gives a year and several remain, the one whose inception is nearest.
    strict (an index work that Wikidata does not link by its WikiArt ID): the label must have the same content words
    as the cleaned title, and the work must be the only one (or the one nearest the year). None when nothing matches:
    the identification is then not verified."""
    title, artist = clean_title(art.get("title") or ""), (art.get("artist") or "").strip()
    want_t = _title_words(title)
    if not want_t or not _name_words(artist):
        return None, None
    hits = get(WIKIDATA_API, {"action": "wbsearchentities", "search": title, "language": "en", "uselang": "en",
                              "type": "item", "limit": 10, "format": "json"}).get("search", [])
    ids = [h["id"] for h in hits if re.fullmatch(r"Q[1-9]\d*", h.get("id", ""))]
    labelled = set(ids)
    ids += [q for q in _fulltext_ids(f"{title} {artist}", get) if q not in labelled]
    if not ids:
        return None, None
    rows = _sparql(f'''SELECT ?i ?c ?cl ?il (YEAR(?d) AS ?y) WHERE {{ VALUES ?i {{ {" ".join("wd:" + q for q in ids)} }}
        ?i wdt:P170 ?c . ?c rdfs:label ?cl . FILTER(LANG(?cl) = "en")
        OPTIONAL {{ ?i rdfs:label ?il . FILTER(LANG(?il) = "en") }} OPTIONAL {{ ?i wdt:P571 ?d }} }}''', get)
    want = _name_words(artist)
    ok: dict = {}  # QID -> (artist QID, inception years)
    for b in rows:
        if not want & _name_words(_val(b, "cl")):
            continue
        q = _qid(_val(b, "i"))
        label = _title_words(clean_title(_val(b, "il"))) if _val(b, "il") else None
        if strict and label != want_t:
            continue
        if q not in labelled and not (label is not None and want_t <= label):
            continue
        ys = ok.setdefault(q, (_qid(_val(b, "c")), set()))[1]
        ys.update({int(_val(b, "y"))} if re.fullmatch(r"-?\d+", _val(b, "y")) else set())
    order = [q for q in ids if q in ok]  # wbsearchentities' order (the best title match first), then full text
    if not order:
        return None, None
    m = re.search(r"\d{3,4}", str(art.get("year") or ""))
    if m and len(order) > 1:
        y0 = int(m.group(0))
        dist = {q: min((abs(y - y0) for y in ok[q][1]), default=9999) for q in order}
        order.sort(key=dist.get)
        if strict and dist[order[0]] == dist[order[1]]:
            return None, None
    elif strict and len(order) > 1:
        return None, None
    return order[0], ok[order[0]][0]


WIKIDATA_FIELDS = [("P180", "depicts"), ("P921", "main subject"), ("P1257", "Iconclass notation (depicts)"),
                   ("P88", "commissioned by"), ("P276", "location"), ("P195", "collection"), ("P571", "inception"),
                   ("P170", "creator"), ("P136", "genre"), ("P186", "made from material")]
# the statements the template Level 2 shows, in this order: Wikidata property -> fact slug (i18n "icon_f_<slug>")
TEMPLATE_FIELDS = {"P180": "depicts", "P921": "main_subject", "P1257": "iconclass", "P88": "commissioned_by",
                   "P571": "inception", "P276": "location", "P195": "collection"}
FACT_SLUGS = (*TEMPLATE_FIELDS.values(), "summary", "museum_subjects")
SENTENCE_SLUGS = (*FACT_SLUGS, "iconclass_text", "artist_summary")  # compose_level2: i18n "icon_s_<slug>"


def wikidata_facts(qid: str, get) -> tuple[Source | None, dict]:
    """The artwork's statements as a citable text, plus the links used for the next sources:
    {"enwiki": article title, "collections": [QID], "met": id, "artic": id, "cleveland": accession number}."""
    vals = " ".join(f"wdt:{p}" for p, _ in WIKIDATA_FIELDS)
    rows = _sparql(f'''SELECT ?p ?v ?vl ?vt ?vh ?vk WHERE {{ VALUES ?p {{ {vals} }} wd:{qid} ?p ?v .
        OPTIONAL {{ ?v rdfs:label ?vl . FILTER(LANG(?vl) = "en") }}
        OPTIONAL {{ ?v rdfs:label ?vt . FILTER(LANG(?vt) = "zh-tw") }}
        OPTIONAL {{ ?v rdfs:label ?vh . FILTER(LANG(?vh) = "zh-hant") }}
        OPTIONAL {{ ?v rdfs:label ?vk . FILTER(LANG(?vk) = "zh-hk") }} }}''', get)
    names = dict(WIKIDATA_FIELDS)
    facts: dict = {}
    by_prop: dict = {}
    by_prop_zh: dict = {}  # Traditional Chinese labels (zh-tw, zh-hant, zh-hk; never Simplified), else English
    for b in rows:
        p = _qid(_val(b, "p"))
        v = _val(b, "vl") or _val(b, "v")
        if p == "P571":
            v = v[:4] if re.match(r"^\d{4}", v) else v
        facts.setdefault(names.get(p, p), []).append(v)
        by_prop.setdefault(p, []).append(v)
        by_prop_zh.setdefault(p, []).append(v if p == "P571" else _val(b, "vt") or _val(b, "vh") or _val(b, "vk") or v)
    links = {"collections": [_qid(_val(b, "v")) for b in rows if _qid(_val(b, "p")) == "P195"]}
    extra = _sparql(f'''SELECT ?enwiki ?met ?artic ?cma ?wikiart WHERE {{
        OPTIONAL {{ ?a schema:about wd:{qid} ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?enwiki }}
        OPTIONAL {{ wd:{qid} wdt:P6002 ?wikiart }}
        OPTIONAL {{ wd:{qid} wdt:P3634 ?met }} OPTIONAL {{ wd:{qid} wdt:P4610 ?artic }}
        OPTIONAL {{ wd:{qid} p:P217 ?s . ?s ps:P217 ?cma ; pq:P195 wd:Q657415 }} }} LIMIT 1''', get)
    if extra:
        e = extra[0]
        links.update({k: _val(e, src) or None for k, src in
                      (("enwiki", "enwiki"), ("met", "met"), ("artic", "artic"), ("cleveland", "cma"),
                       ("wikiart", "wikiart"))})
    if not facts:
        return None, links
    text = "\n".join(f"{k}: {'; '.join(dict.fromkeys(v))}" for k, v in facts.items())
    tfacts = [(slug, "; ".join(dict.fromkeys(by_prop[p]))) for p, slug in TEMPLATE_FIELDS.items() if p in by_prop]
    zh = {slug: "；".join(dict.fromkeys(by_prop_zh[p])) for p, slug in TEMPLATE_FIELDS.items() if p in by_prop_zh}
    links["iconclass"] = list(dict.fromkeys(by_prop.get("P1257", [])))
    return Source("wikidata", f"Wikidata {qid}", f"https://www.wikidata.org/wiki/{qid}", text, tfacts, zh), links


def wikipedia(title: str, get, about: str) -> Source | None:
    d = get(WIKIPEDIA_SUMMARY + quote(title.replace(" ", "_"), safe=""))
    text = d.get("extract", "").strip()
    if not text or d.get("type") == "disambiguation":
        return None
    url = d.get("content_urls", {}).get("desktop", {}).get("page") or f"https://en.wikipedia.org/wiki/{quote(title)}"
    first = " ".join(re.split(r"(?<=[.!?])\s+", text)[:2])  # the template quotes the first two sentences
    return Source("wikipedia", f"Wikipedia ({about}): {d.get('title', title)}", url, text,
                  [("summary" if about == "artwork" else "artist_summary", first)])


def iconclass(notation: str, get) -> Source | None:
    """Iconclass's own English definition of a notation (iconclass.org/<notation>.json)."""
    d = get(ICONCLASS_URL + quote(notation) + ".json")
    text = ((d.get("txt") or {}).get("en") or "").strip()
    if not text:
        return None
    return Source("iconclass", f"Iconclass {notation}", iconclass_url(notation), f"{notation}: {text}",
                  [("iconclass_text", f"{notation}|{text}")])


def _strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "")).strip()


def museum(links: dict, get) -> list:
    out = []
    if links.get("met"):
        d = get(f"https://collectionapi.metmuseum.org/public/collection/v1/objects/{links['met']}")
        keys = ["title", "artistDisplayName", "objectDate", "medium", "culture", "period", "creditLine"]
        text = "\n".join(f"{k}: {d[k]}" for k in keys if d.get(k))
        tags = "; ".join(t.get("term", "") for t in d.get("tags") or [])
        text += f"\ntags: {tags}" if tags else ""
        out.append(Source("museum", f"{MUSEUMS['Q160236']}: {d.get('title', '')}",
                          d.get("objectURL") or f"https://www.metmuseum.org/art/collection/search/{links['met']}", text,
                          [("museum_subjects", tags)] if tags else []))
    if links.get("artic"):
        d = get(f"https://api.artic.edu/api/v1/artworks/{links['artic']}",
                {"fields": "id,title,artist_display,date_display,place_of_origin,medium_display,description,"
                           "subject_titles,style_titles,credit_line"})["data"]
        rows = [("title", d.get("title")), ("artist", d.get("artist_display")), ("date", d.get("date_display")),
                ("place of origin", d.get("place_of_origin")), ("medium", d.get("medium_display")),
                ("subjects", "; ".join(d.get("subject_titles") or [])), ("credit line", d.get("credit_line")),
                ("description", _strip_html(d.get("description")))]
        subjects = "; ".join(d.get("subject_titles") or [])
        out.append(Source("museum", f"{MUSEUMS['Q239303']}: {d.get('title', '')}",
                          f"https://www.artic.edu/artworks/{d.get('id', links['artic'])}",
                          "\n".join(f"{k}: {v}" for k, v in rows if v),
                          [("museum_subjects", subjects)] if subjects else []))
    if links.get("cleveland"):
        d = get(f"https://openaccess-api.clevelandart.org/api/artworks/{quote(links['cleveland'], safe='')}")["data"]
        rows = [("tombstone", d.get("tombstone")), ("description", _strip_html(d.get("description"))),
                ("did you know", _strip_html(d.get("did_you_know")))]
        out.append(Source("museum", f"{MUSEUMS['Q657415']}: {d.get('title', '')}",
                          d.get("url") or "https://www.clevelandart.org/art/collection",
                          "\n".join(f"{k}: {v}" for k, v in rows if v)))
    return [s for s in out if s.text]


def _try(failed: list, name: str, fn, default=None):
    try:
        return fn()
    except Exception:  # noqa: BLE001  (offline, timeout, HTTP error, unexpected JSON: the source is unavailable)
        failed.append(name)
        return default


def _retry_wikidata(get):
    """One retry, after WIKIDATA_RETRY_WAIT, for a failed Wikidata query (timeouts and 429/5xx are common there)."""
    def g(url, params=None):
        try:
            return get(url, params)
        except Exception:  # noqa: BLE001
            if not url.startswith(WIKIDATA_SPARQL):
                raise
            time.sleep(WIKIDATA_RETRY_WAIT)
            return get(url, params)
    return g


def gather_sources(art: dict, get=None) -> Sources:
    """All the sources for a recognised artwork (an index row, or a work the AI model identified: artist, title,
    year, no artwork_id). Never raises; unreachable sources are listed in .failed."""
    get = _retry_wikidata(get or http_get)
    if curated_qid(art):  # an index work from the curated list (not on WikiArt): its Wikidata item, checked when added
        out = Sources([])
        qid = curated_qid(art)
        artist_qid = (_try(out.failed, "Wikidata", lambda: _from_wikidata(qid, get), None) or {}).get("link_artist_qid")
    elif art.get("artwork_id"):  # a work in the index: its WikiArt entry, and Wikidata by its WikiArt ID or title
        out = Sources([wikiart_source(art)])
        if art.get("link_qid"):  # named by the viewer's Wikipedia / Wikidata link: that item
            qid, artist_qid = art["link_qid"], art.get("link_artist_qid")
        else:
            qid, artist_qid = _try(out.failed, "Wikidata", lambda: wikidata_link(art, get), (None, None))
        if not qid and "Wikidata" not in out.failed:  # WikiArt's title ("Sistine Chapel Ceiling Creation of Adam"):
            try:                                       # search by artist + cleaned title, same creator, same words
                qid, aq = wikidata_search(art, get, strict=True)
                artist_qid = artist_qid or aq
            except Exception:  # noqa: BLE001 - the WikiArt link lookup already worked; this is a bonus
                qid = None
    elif art.get("link_qid"):  # the viewer's link named the Wikidata item (a Wikipedia or Wikidata page)
        out = Sources([])
        qid, artist_qid = art["link_qid"], art.get("link_artist_qid")
    else:  # identified by the AI model or a WikiArt link (not in the index): Wikidata by title and artist only
        out = Sources([])
        qid, artist_qid = _try(out.failed, "Wikidata", lambda: wikidata_search(art, get), (None, None))
    out.qid = qid
    links: dict = {}
    if qid:
        src, links = _try(out.failed, "Wikidata", lambda: wikidata_facts(qid, get), (None, {}))
        out.items += [src] if src else []
        if art.get("artwork_id") and not curated_qid(art) and links.get("wikiart") and "/" in links["wikiart"]:
            w = out.items[0]
            w.url = f"https://www.wikiart.org/en/{quote(links['wikiart'], safe='/')}"
            w.title = w.title.replace(" (artist page; the artwork's own page is not known)", "")
    for n in (links.get("iconclass") or [])[:MAX_ICONCLASS]:
        s = _try(out.failed, "Iconclass", lambda n=n: iconclass(n, get))
        out.items += [s] if s else []
    if links.get("enwiki"):
        s = _try(out.failed, "Wikipedia", lambda: wikipedia(links["enwiki"], get, "artwork"))
        out.items += [s] if s else []
    if artist_qid:
        def artist_page():
            rows = _sparql(f'''SELECT ?n WHERE {{ ?a schema:about wd:{artist_qid} ;
                schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?n }} LIMIT 1''', get)
            return wikipedia(_val(rows[0], "n"), get, "artist") if rows else None
        s = _try(out.failed, "Wikipedia", artist_page)
        out.items += [s] if s else []
    if any(links.get(k) for k in ("met", "artic", "cleveland")):
        out.items += _try(out.failed, "museum", lambda: museum(links, get), [])
    if art.get("identified_by") == "link":  # the viewer's own link: always a source, unless already listed
        if _same_page(art["found_url"]) not in {_same_page(x.url) for x in out.items}:
            out.items.append(found_page_source(art))
    elif not art.get("artwork_id") and art.get("found_url") and art.get("found_kind") in ("wikiart", "museum"):
        out.items.append(found_page_source(art))  # found by reverse image search: cited, with Wikidata or without
    out.failed = list(dict.fromkeys(out.failed))
    return out


_SOURCES: OrderedDict = OrderedDict()  # artwork ID -> Sources: complete lookups only (memory, this process)
_SOURCES_LOCK = threading.Lock()


def cached_sources(art: dict, get=None) -> Sources:
    """gather_sources(), remembered per artwork while every source answered; a lookup with a failure is not kept, so
    the next request tries again."""
    key = art.get("artwork_id") or ("link:" + art["found_url"] if art.get("identified_by") == "link" else "") or \
        "ai:" + "|".join(_plain(art.get(k) or "") for k in ("artist", "title", "year"))
    with _SOURCES_LOCK:
        if key in _SOURCES:
            _SOURCES.move_to_end(key)
            return _SOURCES[key]
    s = gather_sources(art, get)
    if not s.failed:
        with _SOURCES_LOCK:
            _SOURCES[key] = s
            while len(_SOURCES) > SOURCE_CACHE_MAX:
                _SOURCES.popitem(last=False)
    return s


# ---------------------------------------------------------------- Level 2's source list: order, numbers, live links
# The order the sources are listed in (and numbered by), whatever order the text cites them in.
SOURCE_ORDER = ("wikiart", "wikipedia_artwork", "wikidata", "museum", "iconclass", "wikipedia_artist", "other")
LINK_TIMEOUT = 4.0          # seconds per link check (HEAD, then GET when HEAD is refused)
LINK_TTL_OK = 6 * 3600      # a working link is not checked again for this long (this process)
LINK_TTL_BAD = 10 * 60      # a failed one is retried after this long (a site may be briefly down)
LINK_WORKERS = 8
_LINKS: dict = {}           # url -> (ok, expires at, monotonic clock)
_LINKS_LOCK = threading.Lock()


def source_group(src: Source) -> str:
    """Which SOURCE_ORDER group a source belongs to. A WikiArt entry that is only the artist's page (the artwork's own
    page is not known) is "other"; Wikipedia articles are told apart by their title ("Wikipedia (artist): ...")."""
    kind, title = src.kind, src.title or ""
    if kind == "wikiart":
        return "other" if "(artist page" in title else "wikiart"
    if kind == "wikipedia":
        return "wikipedia_artist" if title.startswith("Wikipedia (artist)") else "wikipedia_artwork"
    return kind if kind in SOURCE_ORDER else "other"


def number_sources(docs: list, segment_lists, extra: Source | None = None, check=None) -> tuple[list, dict, int]:
    """Level 2's numbered source list. docs: the documents the segments cite by index; segment_lists: the texts
    shown (Level 2, Level 3); extra: the work's own page when it is not among docs (its WikiArt page, or the viewer's
    link), always listed; check(urls) -> {url: reachable} (check_links). Only cited documents are listed, plus the
    WikiArt artwork page (always); any whose link does not work is left out (its sentences then cite nothing). They
    are numbered 1, 2, ... in SOURCE_ORDER, cited ones in order of first citation within a group.
    -> (docs, with extra appended when added; {doc index: number}; how many were left out for a dead link)."""
    docs = list(docs)
    first: dict = {}
    for segs in segment_lists:
        for sg in segs or ():
            for i in sg.cites:
                if 0 <= i < len(docs):
                    first.setdefault(i, len(first))
    always = [i for i, d in enumerate(docs) if source_group(d) == "wikiart"][:1]
    if extra is not None and extra.url and _same_page(extra.url) not in {_same_page(d.url) for d in docs if d.url}:
        docs.append(extra)
        always.append(len(docs) - 1)
    for i in always:
        first.setdefault(i, len(first))
    urls = list(dict.fromkeys(docs[i].url for i in first if docs[i].url))
    ok = check(urls) if (check and urls) else {u: True for u in urls}
    dead = [i for i in first if docs[i].url and not ok.get(docs[i].url, False)]
    for i in dead:
        del first[i]
    order = sorted(first, key=lambda i: (SOURCE_ORDER.index(source_group(docs[i])), first[i]))
    return docs, {i: n for n, i in enumerate(order, 1)}, len(dead)


def link_status(url: str) -> tuple[int, bool]:
    """(HTTP status after redirects, whether the site answered with a bot challenge). HEAD first; a site that refuses
    HEAD (405, 403, 501, ...; iconclass.org does) gets a GET whose body is not read. 0 for a network error."""
    import requests
    headers = {"User-Agent": USER_AGENT}
    try:
        r = requests.head(url, allow_redirects=True, timeout=LINK_TIMEOUT, headers=headers)
        if r.status_code not in (200, 404, 410):
            with requests.get(url, allow_redirects=True, timeout=LINK_TIMEOUT, headers=headers, stream=True) as g:
                r = g
        challenged = r.status_code in (403, 429) and any(
            r.headers.get(h, "").lower() == "challenge" for h in ("x-vercel-mitigated", "cf-mitigated"))
        return r.status_code, challenged
    except Exception:  # noqa: BLE001  (timeout, DNS, TLS, refused)
        return 0, False


def link_ok(url: str, now=time.monotonic) -> bool:
    """A link is shown only if it answers 200 (after redirects). Exception: a bot challenge (the Met's collection
    pages answer every server with 429 + "x-vercel-mitigated: challenge", but open in a viewer's browser) cannot be
    checked from here, so the link is kept. Cached: LINK_TTL_OK when it works, LINK_TTL_BAD when it does not."""
    if not re.match(r"https?://", url or ""):
        return False
    t = now()
    with _LINKS_LOCK:
        hit = _LINKS.get(url)
        if hit and hit[1] > t:
            return hit[0]
    status, challenged = link_status(url)
    ok = status == 200 or challenged
    with _LINKS_LOCK:
        _LINKS[url] = (ok, t + (LINK_TTL_OK if ok else LINK_TTL_BAD))
    return ok


def check_links(urls) -> dict:
    """{url: shown} for these links, checked in parallel (link_ok). ICON_LINK_CHECK=off (the test suite) shows all."""
    urls = list(dict.fromkeys(u for u in urls if u))
    if os.environ.get("ICON_LINK_CHECK", "on").strip().lower() == "off" or not urls:
        return {u: True for u in urls}
    from concurrent.futures import ThreadPoolExecutor
    with timed("link_check", n=len(urls)), ThreadPoolExecutor(min(LINK_WORKERS, len(urls))) as pool:
        return dict(zip(urls, pool.map(link_ok, urls)))


def clear_link_cache() -> None:
    with _LINKS_LOCK:
        _LINKS.clear()


def clear_source_cache() -> None:
    with _SOURCES_LOCK:
        _SOURCES.clear()
        _ARTISTS.clear()


_ARTISTS: dict = {}  # artist slug -> artist_page() result (also None: not on Wikidata); answered lookups only


def artist_page(slug: str, get=None) -> dict | None:
    """The artist of an artist guess on Wikidata, by WikiArt artist ID (P6002): {"qid", "label", "wikidata",
    "enwiki", "zhwiki"} (Wikipedia URLs "" when there is no article), None when Wikidata has no such artist.
    Sends the artist ID only. Raises when Wikidata cannot be reached (not remembered, so the next request retries)."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,120}", slug or ""):
        return None
    with _SOURCES_LOCK:
        if slug in _ARTISTS:
            return _ARTISTS[slug]
    rows = _sparql(f'''SELECT ?c ?l ?en ?zh WHERE {{ ?c wdt:P6002 "{slug}" .
        OPTIONAL {{ ?c rdfs:label ?l . FILTER(LANG(?l) = "en") }}
        OPTIONAL {{ ?en schema:about ?c ; schema:isPartOf <https://en.wikipedia.org/> }}
        OPTIONAL {{ ?zh schema:about ?c ; schema:isPartOf <https://zh.wikipedia.org/> }} }} LIMIT 1''',
                   _retry_wikidata(get or http_get))
    out = None
    if rows and _val(rows[0], "c"):
        q = _qid(_val(rows[0], "c"))
        out = {"qid": q, "label": _val(rows[0], "l"), "wikidata": f"https://www.wikidata.org/wiki/{q}",
               "enwiki": _val(rows[0], "en"), "zhwiki": _val(rows[0], "zh")}
    with _SOURCES_LOCK:
        _ARTISTS[slug] = out
    return out


# ---------------------------------------------------------------- possible subjects (CLIP zero-shot, local)
@dataclass
class Subjects:
    rows: list             # the curated list (iconclass_subjects.json): notation, en, zh, group, prompt, iconclass
    embeddings: np.ndarray  # (n, 768) L2-normalised text embeddings, prompt-ensembled
    logit_scale: float      # CLIP's learned temperature (100)


def load_subjects(json_path=SUBJECTS_JSON, npz_path=SUBJECTS_NPZ, clip: str | None = None) -> Subjects | None:
    """The curated Iconclass subjects with their CLIP text embeddings, or None if missing or built with another CLIP."""
    try:
        meta = json.loads(Path(json_path).read_text(encoding="utf-8"))
        z = np.load(npz_path)
    except (OSError, ValueError):
        return None
    if clip is not None and (str(z["clip"]) != clip or meta.get("clip") != clip):
        return None
    if [r["notation"] for r in meta["subjects"]] != [str(n) for n in z["notations"]]:
        return None
    return Subjects(meta["subjects"], z["embeddings"].astype(np.float32), float(z["logit_scale"]))


def possible_subjects(subjects: Subjects | None, embedding, k: int = TOP_SUBJECTS,
                      within: float = SUBJECT_WITHIN) -> list:
    """[(subject row, similarity)] for at most k best-matching subjects, best first, leaving out any more than
    `within` below the best (a portrait then no longer lists John the Baptist or the nude). similarity: the raw CLIP
    cosine similarity between the image and the subject's (prompt-ensembled) description. It only orders the list:
    for artworks the best subject usually scores 0.18-0.28 (3,000 index works, 2026-12-08); it is not a probability."""
    if subjects is None or embedding is None:
        return []
    q = np.asarray(embedding, np.float32).reshape(-1)
    if q.shape[0] != subjects.embeddings.shape[1]:
        return []
    q = q / (np.linalg.norm(q) or 1.0)
    sims = subjects.embeddings @ q
    order = np.argsort(-sims)[:k]
    top = float(sims[order[0]])
    return [(subjects.rows[int(i)], float(sims[i])) for i in order if float(sims[i]) >= top - within - 1e-9]


# Iconclass notation prefix -> subject group (Level 3 guided questions), longest prefix first
_GROUP_PREFIXES = [("11H", "saint"), ("11G", "saint"), ("11K", "saint"), ("11F", "bible"), ("11D", "bible"),
                   ("7", "bible"), ("9", "myth"), ("8", "myth"), ("25H", "landscape"), ("25I", "landscape"),
                   ("46C", "landscape"), ("25G", "still_life"), ("41C1", "still_life"), ("41C5", "daily"),
                   ("41C", "still_life"), ("45", "history"), ("44", "history"), ("61B", "portrait"),
                   ("4", "daily"), ("3", "general")]


def subject_group(notation: str) -> str:
    """The guided-question group for an Iconclass notation ("general" when none fits)."""
    for prefix, g in _GROUP_PREFIXES:
        if notation.startswith(prefix):
            return g
    return "general"


GENRE_GROUPS = {"religious painting": "bible", "mythological painting": "myth", "landscape": "landscape",
                "cityscape": "landscape", "marina": "landscape", "genre painting": "daily", "portrait": "portrait",
                "self-portrait": "portrait", "still life": "still_life", "flower painting": "still_life",
                "history painting": "history", "battle painting": "history", "allegorical painting": "myth"}


# ---------------------------------------------------------------- Level 2 without a model
@dataclass
class Block:
    head: str                 # the work this block is about (localised), with its similarity for a similar work
    segments: list            # [Segment]: cited sentences
    similar: bool = False     # a similar work (the image was not identified), not the image's own artwork


def _who(art: dict, lang: str) -> str:
    title = art.get("title") or i18n.t(lang, "untitled")
    year = f", {art['year']}" if art.get("year") else ""
    return i18n.t(lang, "icon_s_who", artist=art.get("artist") or "?", title=title, year=year)


def _sentences(src: Source, i: int, lang: str, zh_labels: dict) -> list:
    """The cited sentences one source gives (i = its index in the documents)."""
    out = []
    if src.kind == "wikiart":
        rows = dict(line.split(": ", 1) for line in src.text.splitlines() if ": " in line)
        style = i18n.style(lang, rows["Style"]) if rows.get("Style") else ""
        out.append(i18n.t(lang, "icon_s_wikiart", style=i18n.t(lang, "icon_s_style", style=style) if style else ""))
    values = src.facts_zh if lang == "zh" else {}
    for slug, value in src.facts:
        if not value or slug not in SENTENCE_SLUGS:
            continue
        if slug == "iconclass_text":
            n, _, text = value.partition("|")
            zh = zh_labels.get(n, "")
            out.append(i18n.t(lang, "icon_s_iconclass_text", n=n, text=text,
                              zh=i18n.t(lang, "icon_s_zh_label", label=zh) if lang == "zh" and zh else ""))
        elif slug == "museum_subjects":
            out.append(i18n.t(lang, "icon_s_museum_subjects", museum=src.title.split(":")[0], v=value))
        else:
            v = values.get(slug, value)
            out.append(i18n.t(lang, f"icon_s_{slug}", v=v))
    return [Segment(t, [i]) for t in out]


def compose_level2(works: list, lang: str, subjects: Subjects | None = None) -> tuple[list, list]:
    """Level 2 from the sources, without a model. works: [(artwork row, Sources, similar)] where similar=True marks a
    CLIP neighbour of an unidentified image. -> ([Block], documents): every sentence cites the document it comes from
    (an index into documents); documents shared by several works are listed once."""
    zh_labels = {r["notation"]: r["zh"] for r in subjects.rows} if subjects else {}
    docs: list = []
    where: dict = {}
    blocks = []
    for rank, (art, srcs, similar) in enumerate(works, 1):
        segs = []
        for src in srcs.items:
            if src.kind == "level1":
                continue
            key = (src.kind, src.url, src.title)
            if key not in where:
                where[key] = len(docs); docs.append(src)
            segs += _sentences(src, where[key], lang, zh_labels)
        who = _who(art, lang)
        if similar:
            score = f"{art['score']:.3f}" if art.get("score") is not None else "?"
            head = i18n.t(lang, "icon_s_similar_h", rank=rank, who=who, score=score)
        else:
            head = who
        blocks.append(Block(head, segs, similar))
    return blocks, docs


def block_notations(blocks_sources: list) -> list:
    """Iconclass notations recorded by Wikidata for the works (in order), for the guided questions."""
    out = []
    for srcs in blocks_sources:
        for src in srcs.items:
            out += [v.partition("|")[0] for slug, v in src.facts if slug == "iconclass_text"]
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- 3. generate (Claude; only after the opt-in)
@dataclass
class Provider:
    name: str               # "anthropic" | "template"
    model: str = ""
    key: str | None = field(default=None, repr=False)  # Anthropic only; never shown, logged or put in a repr
    reason: str = ""        # template only: "off" (ICON_LLM_ENABLED off) | "no_key" (no ANTHROPIC_API_KEY) | ""


def _setting(name: str, secrets=None, default=None):
    """Environment first, then Streamlit secrets, then the default."""
    v = os.environ.get(name)
    if v is None and secrets is not None:
        try:
            v = secrets.get(name)
        except Exception:  # noqa: BLE001  (no secrets.toml)
            v = None
    return default if v in (None, "") else str(v)


def api_key(secrets=None) -> str | None:
    """ANTHROPIC_API_KEY: Streamlit secrets (.streamlit/secrets.toml locally, the app's Secrets on Streamlit Cloud)
    first, then the environment. An empty value counts as missing."""
    v = None
    if secrets is not None:
        try:
            v = secrets.get("ANTHROPIC_API_KEY")
        except Exception:  # noqa: BLE001  (no secrets.toml)
            v = None
    if not v:
        v = os.environ.get("ANTHROPIC_API_KEY")
    return str(v).strip() or None if v else None


def llm_enabled(secrets=None) -> bool:
    """ICON_LLM_ENABLED (environment, then Streamlit secrets): on unless "0", "false", "no" or "off". It switches the
    AI analysis off without removing the key; the tests set it off (tests/conftest.py) unless a test is about it."""
    return (_setting("ICON_LLM_ENABLED", secrets, "on") or "").strip().lower() not in ("0", "false", "no", "off")


def sources_enabled(secrets=None) -> bool:
    """ICON_SOURCES (environment, then Streamlit secrets): on by default, so Level 2 looks up the published sources
    (titles and artists only; never the image) without a tickbox. "0", "false", "no" or "off" turn the lookup off,
    for an offline installation; the test suite does so (tests/conftest.py) unless a test is about the lookup."""
    return (_setting("ICON_SOURCES", secrets, "on") or "").strip().lower() not in ("0", "false", "no", "off")


def provider(secrets=None) -> Provider:
    """Claude (CLAUDE_MODEL) when an API key is set and ICON_LLM_ENABLED is not off; else the template, with the
    reason ("off" or "no_key") so the page can say why there is no AI analysis."""
    if not llm_enabled(secrets):
        return Provider("template", reason="off")
    key = api_key(secrets)
    if not key:
        return Provider("template", reason="no_key")
    return Provider("anthropic", CLAUDE_MODEL, key=key)


SYSTEM = """You assist with an iconological reading of an artwork after Erwin Panofsky (Studies in Iconology, 1939).
You receive the image and numbered documents. Facts must come only from the documents: never add a fact (a name, a \
date, a place, a patron, a story, a symbol's meaning) that no document states, however well known you believe it to \
be. End every sentence that states a fact from a document with the number of each document it comes from in square \
brackets, for example [1] or [2][3]; use only the document numbers given, and cite a document only for what that \
document itself says. When a sentence describes something you can only see in the image (figures, poses, gestures, \
objects, setting, light), end it with [image] instead, written exactly so in every language; never cite a document \
for something that is only visible. [image] sentences are pre-iconographic: describe only what is visible, for \
example "a woman holds an infant on her lap", and never name figures, saints, stories, subjects or symbols in them \
(such as the Virgin Mary, the Christ Child, Saint Joseph or the Magi); any such identification must cite a document \
that states it. The Level 1 description contains only the palette (hex codes with approximate colour names), \
brightness, contrast, warm/cool colour shares, a one-line visual description and the emotion estimates: cite it only \
for those, and for colour names only those it lists. Its \
emotion percentages are the emotion model's estimate of how ArtEmis annotators would respond: always describe them \
that way, never as what viewers feel, experience or perceive. If the documents do not support a point, write that \
the sources do not say. Plain prose: no headings, lists, bold or links, except the section markers."""

TASK_MATCHED = """The artwork was identified as: {who}. If the image plainly shows a different work, say so in one \
sentence at the start of Level 2 and continue only with what the documents say.

Write two sections, each starting with its marker on its own line:
{l2}
Level 2, iconographic analysis, for an ordinary museum visitor: 3 to 5 short, plain sentences (about 60-100 words, \
no jargon): who or what is shown, their attributes or symbols, and the story or theme, each identified from the \
documents and related to what is visible in the image.
{l3}
Level 3, iconological interpretation: one short draft paragraph of 2 to 4 plain sentences (about 50-80 words): \
patron or commission, place, period, and the devotional or cultural meaning, as far as the documents state them.
{lang}"""

TASK_UNMATCHED = """The artwork was not identified. The only document is the app's automatic Level 1 description.
Write one section starting with its marker on its own line:
{l2}
Unconfirmed hypotheses (about 60-120 words): what the visible figures, objects and attributes could suggest about \
subject or theme, each phrased as a possibility ("could", "may"), never as a fact, ending sentences about what you \
see with [image] and citing the Level 1 description [{n}] only for its measurements. Do not name a specific artwork, \
artist, patron, date or place.
{lang}"""

ID_NOTE = {  # build_prompt, for a work the AI model identified from the image (art["identified_by"])
    "candidate": "This identification was made by an AI model, which confirmed from the image one of the image "
                 "index's near matches; the index alone was not sure enough.",
    "web": "This identification comes from a reverse image search that found the image on a web page (see the "
           "documents), confirmed by an AI model from the image; it is not an image index match.",
    "link": "The viewer identified this artwork by giving its page (see the documents); it is not an image index "
            "match. Check that the image fits the documents; if it plainly does not, say so at the start of Level 2.",
    "checked": "This identification was made by an AI model from the image and then found in Wikidata; it is not an "
               "image index match.",
    "unchecked": "This identification was made by an AI model from the image and could not be checked: no document "
                 "confirms it. Say so at the start of Level 2, and state no fact that the documents do not give.",
}

LANG_NOTE = {"en": "Write in English.",
             "zh": "Write in Traditional Chinese as used in Taiwan (繁體中文). Cite only with [1], [2] after the "
                   "sentence; never name a document by its number in the text (not 文件1, 文件[1], 來源2 or 第1份文件)."}


@dataclass
class Segment:
    text: str
    cites: list               # 0-based indices into the documents list (sources, then Level 1 last)
    label: str | None = None  # template facts: a FACT_SLUGS entry, shown as "<label>: text"
    image: bool = False       # marked [image]: described from the image itself, no document states it
    flags: list = field(default_factory=list)  # post-check findings, e.g. "emotion" (wording about viewers' feelings)


@dataclass
class Analysis:
    level2: list = field(default_factory=list)  # [Segment]
    level3: list = field(default_factory=list)
    unconfirmed: bool = False
    template: bool = False   # Level 2 assembled from source facts, no model
    provider: str = "template"
    error: str | None = None  # "refused" | "auth" | "billing" | "rate" | "busy" | "connection" | "api" | "truncated"
    #                           | "empty"
    detail: str = ""          # the error's HTTP status or exception class, never the key or the prompt


def jpeg_bytes(img) -> bytes:
    """The image as JPEG, at most IMAGE_MAX_PX on its longer side (EXIF and file name dropped)."""
    im = img.convert("RGB")
    im.thumbnail((IMAGE_MAX_PX, IMAGE_MAX_PX))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=88)
    return b.getvalue()


def documents(level1: str, sources: list) -> list:
    return list(sources) + [Source("level1", "Level 1: automatic pre-iconographic description (ArtFAE-Net)", "",
                                   level1)]


def build_prompt(level1: str, sources: list, art: dict | None, lang: str) -> tuple[str, list]:
    """-> (the user prompt with numbered documents and the task, the documents in number order)."""
    docs = documents(level1, sources)
    blocks = "\n\n".join(f"[{i}] {d.title}" + (f" ({d.url})" if d.url else "") + f"\n{d.text}"
                         for i, d in enumerate(docs, 1))
    if art:
        who = f"{art['artist']}, {art['title']}" + (f" ({art['year']})" if art.get("year") else "")
        task = TASK_MATCHED.format(who=who, l2=L2, l3=L3, lang=LANG_NOTE[lang])
        if art.get("identified_by"):  # not an image-index match: say how it was identified, and how sure that is
            how = art["identified_by"] if art["identified_by"] in ("candidate", "web", "link") else \
                "checked" if art.get("verified") else "unchecked"
            task = ID_NOTE[how] + "\n" + task
    else:
        task = TASK_UNMATCHED.format(l2=L2, n=len(docs), lang=LANG_NOTE[lang])
    return f"Documents:\n\n{blocks}\n\nTask:\n{task}", docs


_CITE = re.compile(r"((?:\s*\[\s*(?:\d+(?:\s*(?:[,;，、]|[-–])\s*\d+)*|image|IMAGE|Image)\s*\])+)")


def _numbers(group: str, n_docs: int) -> list:
    out = []
    for inner in re.findall(r"\[([^\]]*)\]", group):
        for part in re.split(r"[,;，、]", inner):
            m = re.fullmatch(r"\s*(\d+)\s*(?:[-–]\s*(\d+)\s*)?", part)
            if not m:
                continue
            a, b = int(m.group(1)), int(m.group(2) or m.group(1))
            out += [k - 1 for k in range(a, min(b, a + 20) + 1) if 1 <= k <= n_docs]
    return sorted(set(out))


# a sentence ends at . ! ? (or 。！？), but not after an initial ("Abraham A. Manievich"), "St." or "c. 1512"
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])(?<!\b[A-Z]\.)(?<!\bSt\.)(?!(?<=\bc\.)\s*\d)(?=\s|[^\s.!?。！？\d])")


def parse_cited(text: str, n_docs: int) -> list:
    """Model text with [n] markers -> [Segment]: each run of text keeps the valid citations that follow it; numbers
    outside 1..n_docs are dropped, and a run with none left is uncited. Punctuation after a marker stays with the
    sentence it ends."""
    parts = _CITE.split(text)
    segs: list = []
    for i, p in enumerate(parts):
        if i % 2:  # a citation group
            if segs:
                segs[-1].cites = sorted(set(segs[-1].cites) | set(_numbers(p, n_docs)))
                segs[-1].image = segs[-1].image or "image" in p.lower()
            continue
        if segs and p and p[0] in ".,;:。，；：!?！？":  # p may be "" when a citation ends the text
            m = re.match(r"[.,;:。，；：!?！？]+", p)
            segs[-1].text += m.group(0)
            p = p[m.end():]
        if p.strip():
            segs.append(Segment(p, []))
    out = []  # a citation covers only the sentence it ends: earlier sentences of the same run are uncited
    for sg in segs:
        sents = [x for x in _SENTENCE_END.split(sg.text) if x.strip()]
        out += [Segment(x, []) for x in sents[:-1]] + [Segment(sents[-1] if sents else sg.text, sg.cites,
                                                                image=sg.image)]
    if out:
        out[0].text = out[0].text.lstrip()
    return out


# "文件1將此作品標示為自畫像" / "根據文件[2]，…": a document named by its number inside a Chinese sentence (the model
# should only cite [n] after the sentence). The number becomes that sentence's citation and the word stays as the
# subject ("文件將此作品標示為自畫像。[1]"), so the page shows only the small number, never "文件1".
_INLINE_REF = re.compile(r"(文件|來源|文獻|資料|文檔)\s*(?:第\s*)?(?:\[\s*)?(\d+(?:\s*(?:[,，、]|及|和|與)\s*\d+)*)"
                         r"(?:\s*\])?(?:\s*(?:號|份|中|裡|內))?")
_ZH_SENTENCE = re.compile(r"[^。！？\n]*(?:[。！？]+|\n|$)")


def inline_refs_to_citations(text: str) -> str:
    out = []
    for sent in _ZH_SENTENCE.findall(text):
        if not sent:
            continue
        nums: list = []

        def take(m):
            nums.extend(int(n) for n in re.findall(r"\d+", m.group(2)))
            return m.group(1)
        body = _INLINE_REF.sub(take, sent)
        if nums:
            have = {int(n) for g in re.findall(r"\[([\d,\s，、-]+)\]", body) for n in re.findall(r"\d+", g)}
            add = [n for n in dict.fromkeys(nums) if n not in have]
            if add:
                m = re.search(r"((?:\s*\[[^\]]*\])*)([。！？]*\s*)$", body)
                body = body[:m.start()].rstrip() + m.group(1) + "".join(f"[{n}]" for n in add) + m.group(2)
        out.append(body)
    return "".join(out)


def split_levels(text: str, n_docs: int) -> tuple[list, list]:
    t = inline_refs_to_citations(text.replace("**", ""))
    if L3 in t:
        a, b = t.split(L3, 1)
    else:
        a, b = t, ""
    a = a.replace(L2, "")
    return parse_cited(a.strip(), n_docs), parse_cited(b.replace(L2, "").strip(), n_docs)


# ---- post-checks on the model's text (heuristic; the prompt states the same rules)
_STOP = set("""a an the and or but nor of in on at to for from by with as is are was were be been being this that these
those its it it's their there here which who whom whose what while than then also both each such into onto over under
about across against between through during within without per not no only very more most less least much many some
any all other another same own can could may might would should will shall does do did has have had""".split())
# what Level 1 is about: its measurements, generic words for them, colour names, the emotion names
_L1_WORDS = set("""palette palettes colour colours color colors coloured colored colouring coloring hue hues tone tones
tonal shade shades tint tints share shares percent percentage proportion proportions portion area areas cover covers
covering covered account accounts accounting dominate dominates dominated dominating dominant dominance predominantly
predominant mostly mainly largely primary primarily secondary main overall general generally total image images
painting paintings artwork artworks work works picture composition surface brightness bright brighter darkness dark
darker light lighter lightness luminance luminous contrast contrasts contrasting low high moderate medium muted
saturated saturation desaturated vivid pale value values warm warmer warmth cool cooler cold measure measured
measurements measurement attribute attributes visual description described describes shows show showing displays
display displayed features feature exhibits exhibit has have presents present level emotion emotions emotional
expressional qualities quality estimate estimates estimated estimation model models predicted prediction predicts
annotator annotators artemis respond responses response would reaction reactions distribution followed next highest
lower higher strongest top rank ranked ranks second third amusement awe contentment excitement anger disgust fear
sadness something else noticeable slightly somewhat fairly relatively rather strongly strong weak weakly consist consists consisting comprise comprises including include includes contain
contains containing specific particular respectively combined together range ranges ranging indicate indicates
indicated indicating suggest suggests suggested reveal reveals revealed according based result results report reports
reported note notes noted analysis analyses predict""".split())
# colour words, by base name: allowed in a sentence citing Level 1 only if Level 1 names that colour (visual.colour_name)
_COLOUR_BASE = {w: b for b, forms in {
    "red": "red reds reddish crimson scarlet maroon", "orange": "orange oranges orangish",
    "yellow": "yellow yellows yellowish gold golden ochre beige cream", "green": "green greens greenish olive",
    "blue": "blue blues bluish navy teal cyan turquoise", "purple": "purple purples purplish violet",
    "magenta": "magenta pink pinks pinkish", "brown": "brown browns brownish tan umber sienna",
    "black": "black blacks blackish", "white": "white whites whitish", "grey": "grey greys greyish gray grays grayish",
}.items() for w in forms.split()}
_ZH_COLOUR = {"紅": "red", "橙": "orange", "橘": "orange", "黃": "yellow", "金": "yellow", "綠": "green", "藍": "blue",
              "青": "blue", "紫": "purple", "粉": "magenta", "褐": "brown", "棕": "brown", "咖啡": "brown", "黑": "black",
              "白": "white", "灰": "grey"}
_ABSENCE = re.compile(r"(do(es)? not (say|state|mention|specify|identify|describe|give|record|indicate)|"
                      r"sources? (do(es)? not|don't|say nothing)|not (stated|mentioned|recorded) in|no (document|source)|"
                      r"cannot be established|來源(並)?未|文件(並)?未|資料(並)?未|未(提及|說明|記載|指出))", re.I)
_ZH_L1 = ("色彩", "顏色", "色調", "色盤", "調色盤", "主色", "色", "亮度", "明度", "明暗", "對比", "暖色", "冷色", "比例",
          "佔", "占", "約", "整體", "偏", "暗", "亮", "高", "低", "中等", "適中", "主要", "其次", "飽和度", "飽和",
          "情緒", "估計", "預測", "標註者", "標註", "模型", "反應", "回應", "為主", "畫面", "作品", "圖像", "此", "這幅",
          "該", "的", "為", "與", "和", "及", "其", "在", "中", "呈現", "顯示", "以", "有", "是", "屬", "並", "而", "了",
          "分別", "百分之", "趣味", "敬畏", "滿足", "興奮", "憤怒", "厭惡", "恐懼", "悲傷", "其他", "紅", "綠", "藍", "黃",
          "褐", "棕", "黑", "白", "灰", "金", "最", "較", "略", "相對", "視覺", "描述", "屬性", "數值")
_EMOTION_FRAMING = [
    re.compile(r"\b(viewers?|audiences?|spectators?|observers?|onlookers?|beholders?|people|the public)\b[^.;]{0,50}?"
               r"\b(feel|feels|felt|feeling|experience|experiences|experienced|experiencing|sense|senses|perceive|"
               r"perceives|are (moved|struck)|would feel)\b", re.I),
    re.compile(r"\b(evokes?|evoking|elicits?|eliciting|induces?|inducing|inspires?|inspiring|arouses?|provokes?)\b"
               r"[^.;]{0,40}?\b(in|among|for|from) (the |its |many )?(viewers?|audiences?|spectators?|people|observers?)\b",
               re.I),
    re.compile(r"\b(viewers?|audiences?|spectators?)['’]?s? (feelings?|emotions?|emotional (response|reaction)s?|"
               r"responses?|reactions?)\b", re.I),
    re.compile(r"(觀者|觀眾|觀賞者|觀看者|欣賞者|人們|大眾)[^。；]{0,12}?(感受|感到|體驗|覺得|感覺|產生)"),
    re.compile(r"令(人|觀者|觀眾|觀賞者)[^。；]{0,4}?(感到|感受|覺得|體驗)"),
]


def emotion_framing(text: str) -> bool:
    """True when a sentence states the emotion estimates as what viewers feel or experience."""
    return any(r.search(text) for r in _EMOTION_FRAMING)


def beyond_level1(text: str, level1: str) -> bool:
    """True when a sentence states more than Level 1 contains (palette, brightness, contrast, warm/cool shares, the
    one-line description, emotion estimates): two or more content words outside that vocabulary (English), or six or
    more Chinese characters left after removing it (Traditional Chinese)."""
    l1_colours = {_COLOUR_BASE[w] for w in re.findall(r"[a-z]+", level1.lower()) if w in _COLOUR_BASE}
    if re.search(r"[一-鿿]", text):
        if any(c in text and base not in l1_colours for c, base in _ZH_COLOUR.items()):
            return True  # a colour Level 1 does not name: the model's own description
        rest = re.sub(r"[0-9.,%#A-Fa-f]+|[^一-鿿]", "", text)
        for t in _ZH_COLOUR:
            rest = rest.replace(t, "")
        for t in sorted(_ZH_L1, key=len, reverse=True):
            rest = rest.replace(t, "")
        return len(rest) >= 6
    own = set(re.findall(r"[a-z]+", level1.lower()))
    known = _STOP | _L1_WORDS | own

    def supported(w):  # plurals and verb forms of a known word count as known ("predictions", "dominating")
        return any(v in known for v in (w, w[:-1], w[:-2], w[:-3], w[:-3] + "e", w[:-2] + "e", w[:-1] + "ion"))
    framing = {"viewer", "viewers", "audience", "audiences", "feel", "feels", "experience", "experiences", "evoke",
               "evokes", "perceive", "people", "spectators", "observers"}  # judged by emotion_framing() instead
    words = {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3}
    if any(_COLOUR_BASE[w] not in l1_colours for w in words if w in _COLOUR_BASE):
        return True  # a colour Level 1 does not name: the model's own description
    return len({w for w in words - framing if not supported(w) and w not in _COLOUR_BASE}) >= 2


_ICON_WORDS_EN = re.compile(
    r"\b(virgin|madonna|christ|jesus|saints?|st\.|magi|magus|apostles?|evangelists?|angels?|archangels?|cherubs?|"
    r"cherubim|putt[io]|halos?|haloes|nimbus|god|holy|trinity|annunciation|nativity|adoration|crucifixion|"
    r"resurrection|pietà|pieta|venus|apollo|cupid|mercury|jupiter|zeus|athena|minerva|diana|hercules|bacchus|"
    r"dionysus|nymphs?|satyrs?|buddha|bodhisattva)\b", re.I)
_ICON_WORDS_ZH = re.compile(r"聖母|瑪利亞|馬利亞|基督|耶穌|聖子|聖嬰|聖家|約瑟|博士|三賢|三王|聖人|聖徒|使徒|天使|"
                            r"光環|光輪|上帝|天主|維納斯|阿波羅|邱比特|丘比特|佛陀|菩薩|聖[一-鿿]")
_CAPS_OK = {"I", "AI", "ArtEmis", "Level", "CLIP"}


def named_terms(docs: list) -> list:
    """The sources' named figures and subjects: depicts / main subject / Iconclass / museum subject terms whose label
    is capitalised (a proper name such as "Biblical Magi" or "Mary"; lower-case labels such as "ox" are objects)."""
    out = []
    for d in docs:
        for slug, value in d.facts:
            if slug in ("depicts", "main_subject", "iconclass", "museum_subjects"):
                out += [t.strip() for t in re.split(r"[;,]", value) if len(t.strip()) >= 3 and t.strip()[0].isupper()]
    return out


def names_a_figure(text: str, terms: list) -> bool:
    """True when a sentence names a figure, saint, story, subject or symbol: a term from named_terms(), a known
    iconographic name, or a proper name (a capitalised word that does not start the sentence)."""
    t = text.strip()
    if any(re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", t, re.I) for x in terms):
        return True
    if _ICON_WORDS_EN.search(t) or _ICON_WORDS_ZH.search(t):
        return True
    words = re.findall(r"[A-Za-z][\w'’-]*", t)
    return any(w[0].isupper() and w not in _CAPS_OK for w in words[1:])


def check_segments(segs: list, docs: list) -> list:
    """Post-checks, in place: a sentence citing the Level 1 description but stating more than it contains loses that
    citation and is marked [image]; an [image] sentence (no document cited) that names a figure, saint, story,
    subject or symbol loses the marker and is shown uncited (identifications need a source); wording that turns the
    emotion estimates into viewers' feelings is flagged."""
    l1 = next((i for i, d in enumerate(docs) if d.kind == "level1"), None)
    terms = named_terms(docs)
    for s in segs:
        if s.label:
            continue
        if l1 is not None and l1 in s.cites and not _ABSENCE.search(s.text) and beyond_level1(s.text, docs[l1].text):
            s.cites = [c for c in s.cites if c != l1]
            s.image = True
            s.flags.append("level1")
        if s.image and not s.cites and names_a_figure(s.text, terms):
            s.image = False
            s.flags.append("named")
        if emotion_framing(s.text):
            s.flags.append("emotion")
    return segs


def template_level2(sources: list) -> list:
    """Level 2 without a model: the sources' facts in FACT_SLUGS order, each citing its source."""
    order = {s: i for i, s in enumerate(FACT_SLUGS)}
    items = [(order[slug], i, slug, value) for i, src in enumerate(sources) for slug, value in src.facts
             if value and slug in order]
    return [Segment(value, [i], slug) for _, i, slug, value in sorted(items)]


def _client(key: str):
    """The Anthropic client: the SDK's timeout and retries (with backoff) for 429, 5xx, 529 and connection errors."""
    import anthropic
    return anthropic.Anthropic(api_key=key, timeout=LLM_TIMEOUT, max_retries=MAX_RETRIES)


def _status_error(code, etype, ecode) -> str:
    """An API error -> the app's error kind, from the status, error.type and error.details.error_code (never from the
    message text, whose wording can change)."""
    if code in (401, 403) or etype in ("authentication_error", "permission_error"):
        return "auth"
    if code == 402 or etype == "billing_error" or (ecode or "").endswith("spend_limit_reached"):
        return "billing"  # out of credit, payment problem, or the organisation's spend limit
    if code == 429 or etype == "rate_limit_error":
        return "rate"
    if code in (500, 502, 503, 504, 529) or etype in ("overloaded_error", "api_error", "timeout_error"):
        return "busy"
    return "api"


def ask_claude(p: Provider, image: bytes, prompt: str, client_factory=None, system: str = SYSTEM,
               max_tokens: int = MAX_OUTPUT_TOKENS, output_config: dict | None = None) -> tuple[str, str | None]:
    """One Messages API request: the system prompt, the JPEG (prompt-cache breakpoint) and the prompt; output_config
    for a JSON schema (identify_unmatched). -> (text, error). Never raises."""
    try:
        import anthropic
    except ImportError:
        LOG.warning("Claude request not sent: the anthropic package is not installed")
        _LAST_ERROR.detail = "anthropic not installed"
        return "", "api"
    # Prompt caching: SYSTEM alone (about 450 tokens) is below the model's minimum cacheable prefix (512 tokens on
    # Haiku 5.5), so the breakpoint goes on the image: the cached prefix is SYSTEM + the image, reused when the same
    # image is asked again with another prompt (the other language, or changed sources). Identical requests never
    # reach the API at all (_ANSWERS).
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.standard_b64encode(image).decode("ascii")},
                "cache_control": {"type": "ephemeral"}},
               {"type": "text", "text": prompt}]
    try:
        client = (client_factory or _client)(p.key)
        extra = {"output_config": output_config} if output_config else {}
        with timed("claude", model=p.model, kind="identify" if output_config else "analysis"):
            msg = client.messages.create(
                model=p.model, max_tokens=max_tokens, thinking=THINKING, system=system,
                messages=[{"role": "user", "content": content}], **extra)
    except anthropic.APIStatusError as e:
        etype, ecode = getattr(e, "type", None), getattr(e, "error_code", None)
        LOG.warning("Claude %s request failed: HTTP %s %s%s (request %s)", p.model, e.status_code, etype or "",
                    f" {ecode}" if ecode else "", getattr(e, "request_id", None))
        _LAST_ERROR.detail = f"HTTP {e.status_code} {etype or ''}".strip()
        return "", _status_error(e.status_code, etype, ecode)
    except anthropic.APIConnectionError as e:  # network, TLS, timeout (APITimeoutError is a subclass)
        LOG.warning("Claude %s request did not complete: %s", p.model, type(e).__name__)
        _LAST_ERROR.detail = type(e).__name__
        return "", "connection"
    except Exception as e:  # noqa: BLE001  (anything else: never crash the page)
        LOG.warning("Claude %s request failed: %s", p.model, type(e).__name__)
        _LAST_ERROR.detail = type(e).__name__
        return "", "api"
    u = getattr(msg, "usage", None)
    if u is not None:  # token counts only, for the cost; never the prompt or the answer
        LOG.info("Claude %s: input %s (cache read %s, cache write %s), output %s tokens, stop %s", p.model,
                 getattr(u, "input_tokens", None), getattr(u, "cache_read_input_tokens", None),
                 getattr(u, "cache_creation_input_tokens", None), getattr(u, "output_tokens", None), msg.stop_reason)
    if msg.stop_reason == "refusal":
        return "", "refused"
    text = "".join(b.text for b in (msg.content or []) if getattr(b, "type", None) == "text")
    if not text.strip():
        return "", "empty"
    return text, ("truncated" if msg.stop_reason == "max_tokens" else None)


_ANSWERS: OrderedDict = OrderedDict()  # answer_key -> (model text, error): complete or cut-off answers, no failures
_ANSWERS_LOCK = threading.Lock()


def answer_key(image_sha256: str, prov: Provider, prompt: str) -> tuple:
    """The image's SHA-256, provider, model and PROMPT_VERSION, plus a hash of the prompt (it holds the language, the
    sources and the Level 1 text, so an answer is reused only for exactly the same request)."""
    return (image_sha256, prov.name, prov.model, PROMPT_VERSION,
            hashlib.sha256((SYSTEM + "\n" + prompt).encode("utf-8")).hexdigest())


def clear_answer_cache() -> None:
    with _ANSWERS_LOCK:
        _ANSWERS.clear()


def _ask_cached(prov: Provider, image: bytes, image_sha256: str, prompt: str, client_factory, store=True):
    key = answer_key(image_sha256, prov, prompt)
    with _ANSWERS_LOCK:
        if key in _ANSWERS:
            _ANSWERS.move_to_end(key)
            return _ANSWERS[key]
    text, err = ask_claude(prov, image, prompt, client_factory)
    # a cut-off answer is kept too: asking again would bill the same request and most likely be cut off again;
    # failures and empty answers are asked again next time
    if store and text.strip() and err in (None, "truncated"):
        with _ANSWERS_LOCK:
            _ANSWERS[key] = (text, err)
            while len(_ANSWERS) > ANSWER_CACHE_MAX:
                _ANSWERS.popitem(last=False)
    return text, err


def analyse(img, level1: str, sources: list, art: dict | None, lang: str, prov: Provider,
            client_factory=None, image_sha256: str | None = None,
            sources_complete: bool = True) -> tuple[Analysis, list]:
    """One request to the provider, or its cached answer. -> (Analysis, the documents in citation order). Never raises.
    With the template provider, or when the model fails, Level 2 is the sources' facts and there is no Level 3.
    image_sha256: the uploaded file's hash (the app passes it); else the hash of the JPEG sent.
    sources_complete: False when a source lookup failed; the answer is then not cached (asked again next time)."""
    prompt, docs = build_prompt(level1, sources, art, lang)
    fallback = Analysis(level2=template_level2(sources), template=True, unconfirmed=art is None, provider=prov.name)
    if prov.name == "template":
        return fallback, docs
    image = jpeg_bytes(img)
    _LAST_ERROR.detail = ""
    text, err = _ask_cached(prov, image, image_sha256 or hashlib.sha256(image).hexdigest(), prompt, client_factory,
                            store=sources_complete)
    if not text.strip():
        fallback.error = err or "empty"
        fallback.detail = getattr(_LAST_ERROR, "detail", "") if err else ""
        return fallback, docs
    l2, l3 = split_levels(text, len(docs))
    check_segments(l2, docs); check_segments(l3, docs)
    if art is None:  # unmatched: hypotheses only, never a Level 3 draft
        l3 = []
    return Analysis(level2=l2, level3=l3, unconfirmed=art is None, provider=prov.name, error=err), docs


# --- Identification of an artwork the image index did not confirm ------------------------------------------------
# One small structured-output request before the Level 2/3 analysis, only after the viewer's opt-in: the index's
# near matches (CANDIDATE_MIN <= similarity < the threshold) are offered by title (the index holds no images), and the
# model either confirms one of them or names the work itself. Only a "high" confidence answer is used; a work it names
# itself is then looked up in Wikidata by title and artist (gather_sources), and shown as unverified if not found.

ID_SYSTEM = """You identify artworks from images for an art-history teaching app. You receive one image and, \
possibly, a numbered list of candidate artworks: web pages on which a reverse image search found this image (with \
the artist and title read from the page, or only the page title), and works that an image-similarity search over \
an art index found. A reverse-search page is strong evidence but can still show a different work, and \
similar-looking index works are often a different work by the same artist, a copy or a similar composition, so \
check each candidate against what the image actually shows. A candidate's title may name a person (a portrait of \
someone): that is not evidence that this image shows that person or is by them. Answer only with the JSON object \
asked for.
- candidate: the number of the candidate that is this very artwork (the same composition and figures, possibly \
cropped or photographed differently), or 0 if none is.
- artist, title, date: the artwork's artist, its usual English title and its date, copied from the candidate when \
one matches; otherwise the work as you recognise it from the image. Empty strings if you do not recognise it. Name \
the specific work, never a whole cycle or building, for example a single panel of a ceiling fresco by that panel's \
own title.
- confidence: "high" only when you are sure of this specific artwork; "medium" when it is probably this work or \
another version of it; "low" when you are guessing or do not recognise it.
- reasoning: one or two short sentences on the visible features that decided it."""

ID_TASK = """{cands}
Identify the artwork in the image. Write the reasoning {lang_short}; keep artist and title in English."""

ID_LANG = {"en": "in English", "zh": "in Traditional Chinese as used in Taiwan (繁體中文)"}

ID_SCHEMA = {
    "type": "object",
    "properties": {
        "candidate": {"type": "integer"},
        "artist": {"type": "string"},
        "title": {"type": "string"},
        "date": {"type": "string"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reasoning": {"type": "string"},
    },
    "required": ["candidate", "artist", "title", "date", "confidence", "reasoning"],
    "additionalProperties": False,
}


@dataclass
class AiIdent:
    """The identification step's outcome. via: "candidate" (the model confirmed an index near match), "ai" (it named
    the work itself; art has no artwork_id) or "" (nothing identified, or the step failed: error)."""
    via: str = ""
    art: dict | None = None
    confidence: str = ""
    reasoning: str = ""
    candidate_score: float | None = None  # via "candidate": that work's image similarity
    error: str | None = None              # as Analysis.error
    detail: str = ""
    title_guess: bool = False             # the model's answer only repeated a similar work's title: not used
    pointed: dict | None = None           # the candidate the model picked, whatever its confidence (probable())


def probable(ident: dict, min_score: float = PROBABLE_MIN, min_gap: float = PROBABLE_GAP) -> dict | None:
    """The index's most similar work for an image it did not confirm, when it is at least min_score similar and at
    least min_gap ahead of the next different work (match()'s gap); else None. A suggestion, never verified."""
    if not ident or ident.get("recognised") or ident.get("score") is None or ident.get("gap") is None:
        return None
    near = ident.get("neighbours") or []
    if not near or ident["score"] < min_score or ident["gap"] < min_gap:
        return None
    return {**near[0], "score": ident["score"], "gap": ident["gap"]}


def candidates(ident: dict) -> list:
    """The index's near matches for an image it did not confirm: neighbours with similarity >= CANDIDATE_MIN, most
    similar first. Empty for a confirmed match (>= the threshold) and when nothing comes close (< CANDIDATE_MIN)."""
    if not ident or ident.get("recognised"):
        return []
    return [n for n in ident.get("neighbours") or [] if (n.get("score") or 0.0) >= CANDIDATE_MIN]


def id_prompt(cands: list, lang: str) -> str:
    if cands:
        def line(i, c):
            if c.get("found_url"):  # a reverse-image-search hit
                what = (f"{c['artist']}, {c['title']}" + (f" ({c['year']})" if c.get("year") else "")
                        if c.get("artist") and c.get("title") else f'page titled "{c.get("page_title") or ""}"')
                return f"{i}. {what} - reverse image search: the image is on {c['found_url']}"
            return (f"{i}. {c.get('artist', '')}, {c.get('title', '')}" + (f" ({c['year']})" if c.get("year") else "")
                    + f" - image similarity {c['score']:.2f}")
        head = ("Candidates (reverse image search hits, then index works none of which was similar enough to be "
                "confirmed):\n" + "\n".join(line(i, c) for i, c in enumerate(cands, 1)))
    else:
        head = "Candidates: none (the image-similarity search found nothing close); answer with candidate 0."
    return ID_TASK.format(cands=head, lang_short=ID_LANG.get(lang, ID_LANG["en"]))


_IDENTS: "OrderedDict[tuple, AiIdent]" = OrderedDict()
_IDENTS_LOCK = threading.Lock()


def clear_ident_cache() -> None:
    with _IDENTS_LOCK:
        _IDENTS.clear()


def _parse_ident(text: str, cands: list) -> AiIdent:
    try:
        d = json.loads(text)
        assert isinstance(d, dict)
    except (ValueError, AssertionError):
        LOG.warning("identification: the answer was not valid JSON (%d characters)", len(text))
        return AiIdent()
    conf = d.get("confidence") if d.get("confidence") in ("high", "medium", "low") else "low"
    out = AiIdent(confidence=conf, reasoning=str(d.get("reasoning") or "").strip())
    try:
        k = int(d.get("candidate") or 0)
    except (TypeError, ValueError):
        k = 0
    if 1 <= k <= len(cands):
        out.pointed = dict(cands[k - 1])
    if conf != "high":  # a probable or guessed identification is not used (except to confirm probable())
        return out
    if 1 <= k <= len(cands):
        c = dict(cands[k - 1])
        if c.get("found_url"):  # a reverse-image-search page, confirmed by the model
            out.via = "web"
            if c.get("artwork_id"):  # the WikiArt page of a work that is in the index
                out.art = {**c, "identified_by": "web", "verified": True}
                return out
            artist = str(d.get("artist") or "").strip() or c.get("artist") or ""
            title = str(d.get("title") or "").strip() or c.get("title") or ""
            if not (artist and title):
                out.via = ""
                return out
            out.art = {"artist": artist, "title": title, "year": str(d.get("date") or "").strip() or c.get("year", ""),
                       "style": "", "identified_by": "web", "verified": False,
                       **{k2: c[k2] for k2 in ("found_url", "found_site", "found_kind", "page_title") if c.get(k2)}}
            return out
        out.via, out.candidate_score = "candidate", c.get("score")
        out.art = {**c, "identified_by": "candidate", "verified": True}
        return out
    artist, title = str(d.get("artist") or "").strip(), str(d.get("title") or "").strip()
    if artist and title:
        out.via = "ai"
        out.art = {"artist": artist, "title": title, "year": str(d.get("date") or "").strip(), "style": "",
                   "identified_by": "ai", "verified": False}
        if named_in_titles(artist, cands):  # the name may come from a similar work's title, not from the image
            out.art["from_title"] = True
    return out


def _fuzzy_in(word: str, words) -> bool:
    import difflib
    return any(w == word or (len(word) >= 5 and difflib.SequenceMatcher(None, word, w).ratio() >= 0.85)
               for w in words)


def named_in_titles(name: str, cands: list) -> bool:
    """True when a candidate's title names this person ("Artist Abraham Manievitch", a portrait by David Burliuk)
    while the candidate is by someone else: an AI answer naming that person may just repeat the title (app: such an
    answer is used only when Wikidata confirms the work). Spelling variants count (Manievich / Manievitch)."""
    want = [w for w in re.findall(r"\w+", _plain(name)) if len(w) >= 3]
    if not want:
        return False
    for c in cands:
        t = re.findall(r"\w+", _plain(c.get("title") or ""))
        by = re.findall(r"\w+", _plain(c.get("artist") or ""))
        if all(_fuzzy_in(w, t) for w in want) and not all(_fuzzy_in(w, by) for w in want):
            return True
    return False


def identify_unmatched(img, cands: list, lang: str, prov: Provider, client_factory=None,
                       image_sha256: str | None = None) -> AiIdent:
    """Ask the model which artwork the image shows: one of cands (index near matches) or one it recognises. One
    structured-output request of at most ID_MAX_TOKENS, cached per image, candidates and language. Never raises.
    The template provider identifies nothing."""
    if prov.name == "template":
        return AiIdent()
    image = jpeg_bytes(img)
    prompt = id_prompt(cands, lang)
    key = (image_sha256 or hashlib.sha256(image).hexdigest(), prov.name, prov.model, ID_VERSION,
           hashlib.sha256((ID_SYSTEM + "\n" + prompt).encode("utf-8")).hexdigest())
    with _IDENTS_LOCK:
        if key in _IDENTS:
            _IDENTS.move_to_end(key)
            return copy.deepcopy(_IDENTS[key])
    _LAST_ERROR.detail = ""
    text, err = ask_claude(prov, image, prompt, client_factory, system=ID_SYSTEM, max_tokens=ID_MAX_TOKENS,
                           output_config={"format": {"type": "json_schema", "schema": ID_SCHEMA}})
    if not text.strip() or err not in (None, "truncated"):
        return AiIdent(error=err or "empty", detail=getattr(_LAST_ERROR, "detail", "") if err else "")
    out = _parse_ident(text, cands)
    LOG.info("identification: via=%s confidence=%s candidates=%d", out.via or "none", out.confidence, len(cands))
    with _IDENTS_LOCK:
        _IDENTS[key] = copy.deepcopy(out)
        while len(_IDENTS) > ANSWER_CACHE_MAX:
            _IDENTS.popitem(last=False)
    return out


# --- Reverse image search (Google Cloud Vision WEB_DETECTION), only after the viewer's opt-in ---------------------
# Asked when the index did not confirm the image, before the identification request: pages showing the same image
# become candidates for the model (WikiArt first, then museum sites, then Wikipedia / Wikimedia Commons). A missing
# key or a failed request skips it quietly (the identification then works as without it).

def vision_key(secrets=None) -> str | None:
    """GOOGLE_VISION_API_KEY: Streamlit secrets first, then the environment; empty counts as missing."""
    v = None
    if secrets is not None:
        try:
            v = secrets.get("GOOGLE_VISION_API_KEY")
        except Exception:  # noqa: BLE001
            v = None
    if not v:
        v = os.environ.get("GOOGLE_VISION_API_KEY")
    return str(v).strip() or None if v else None


def http_post_json(url: str, body: dict, headers: dict, timeout: float):
    """POST JSON -> (HTTP status, parsed JSON or {}). Raises on network errors. Monkeypatched in the tests."""
    import requests
    r = requests.post(url, json=body, headers={"User-Agent": USER_AGENT, **headers}, timeout=timeout)
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, {}


def web_detection(image: bytes, key: str, post=None) -> tuple[dict | None, str]:
    """One images:annotate request with WEB_DETECTION. -> (webDetection dict, "") or (None, a short reason: the HTTP
    status and Google's error status, or the exception class). The key goes in the x-goog-api-key header, never in a
    URL, and is never logged."""
    body = {"requests": [{"image": {"content": base64.b64encode(image).decode("ascii")},
                          "features": [{"type": "WEB_DETECTION", "maxResults": VISION_MAX_RESULTS}]}]}
    try:
        status, data = (post or http_post_json)(VISION_URL, body, {"x-goog-api-key": key}, VISION_TIMEOUT)
    except Exception as e:  # noqa: BLE001
        return None, type(e).__name__
    err = (data.get("error") or {}) if isinstance(data, dict) else {}
    first = ((data.get("responses") or [{}])[0] if isinstance(data, dict) else {}) or {}
    err = err or first.get("error") or {}
    if status != 200 or err:
        return None, f"HTTP {status} {err.get('status') or ''}".strip()
    return first.get("webDetection") or {}, ""


def _host(url: str) -> str:
    m = re.match(r"https?://([^/?#]+)", url or "")
    return (m.group(1).lower().split("@")[-1].split(":")[0]) if m else ""


def page_kind(url: str) -> str:
    """'wikiart' | 'museum' | 'wiki' (Wikipedia, Wikimedia Commons) | '' for any other site."""
    h = _host(url)
    on = lambda d: h == d or h.endswith("." + d)  # noqa: E731
    if on("wikiart.org"):
        return "wikiart"
    if any(on(d) for d in MUSEUM_DOMAINS):
        return "museum"
    if on("wikipedia.org") or on("wikimedia.org"):
        return "wiki"
    return ""


_WIKIART_PAGE = re.compile(r"https?://(?:www\.)?wikiart\.org/[a-z]{2}(?:-[a-z]+)?/([a-z0-9-]+)/([a-z0-9-]+)/?(?:[?#].*)?$")
_WIKIART_IMAGE = re.compile(r"https?://uploads\d*\.wikiart\.org/(?:\d+/)?images/([a-z0-9-]+)/([a-z0-9-]+?)(?:\(\d+\))?"
                            r"\.(?:jpe?g|png)(?:!\w+\.(?:jpe?g|png))?$", re.I)
_SLUG_SKIP = {"all-works", "text-list", "mode", "chronological-view"}


def _unslug(slug: str) -> str:
    words = slug.split("-")
    return " ".join(w[:1].upper() + w[1:] for w in words if w)


def wikiart_parts(url: str, page_title: str = "") -> dict | None:
    """A WikiArt artwork page or image URL -> {artist, title, year, slug} (slug: "artist-slug/title-slug", as in the
    ArtEmis artwork IDs). The page title ("Self-Portrait, 1910 - Egon Schiele - WikiArt.org") is used for the names
    when it has that form; else the URL's slugs. None for an artist or listing page."""
    m = _WIKIART_PAGE.match(url or "") or _WIKIART_IMAGE.match(url or "")
    if not m or m.group(2) in _SLUG_SKIP:
        return None
    a_slug, t_slug = m.group(1).lower(), m.group(2).lower()
    y = re.search(r"-(\d{4})$", t_slug)
    artist, title, year = _unslug(a_slug), _unslug(t_slug[:y.start()] if y else t_slug), y.group(1) if y else ""
    parts = [x.strip() for x in _strip_html(page_title or "").split(" - ")]
    if len(parts) >= 3 and parts[-1].lower().startswith("wikiart"):
        title, artist = " - ".join(parts[:-2]), parts[-2]
        ty = re.search(r",\s*(?:c\.\s*)?(\d{4})\s*$", title)
        if ty:
            title, year = title[:ty.start()].strip(), ty.group(1)
    return {"artist": artist, "title": title, "year": year, "slug": f"{a_slug}/{t_slug}"}


def web_candidates(web: dict | None, index: "Index | None" = None, k: int = WEB_CANDIDATES) -> list:
    """Pages showing the same image -> candidates for the identification request, best first: WikiArt artwork pages
    (artist and title from the page; the index row when the work is in the index, by its WikiArt slug), then museum
    sites, then Wikipedia / Wikimedia Commons (page title only). Pages with only a partial match come after full ones.
    Each: {found_url, found_site, found_kind, page_title[, artist, title, year][, the index row's fields]}."""
    if not web:
        return []
    rank = {"wikiart": 0, "museum": 1, "wiki": 2}
    found = []
    for p in web.get("pagesWithMatchingImages") or []:
        url = p.get("url") or ""
        full = bool(p.get("fullMatchingImages"))
        kind = page_kind(url)
        imgs = [i.get("url") or "" for i in (p.get("fullMatchingImages") or []) + (p.get("partialMatchingImages") or [])]
        title, file = _strip_html(p.get("pageTitle") or ""), False
        if kind == "":  # another site (Pinterest, a blog): a WikiArt image file on it still names the work
            hit = next((u for u in imgs if _WIKIART_IMAGE.match(u)), None)
            if not hit:
                continue
            kind, url, title, file = "wikiart", hit, "", True  # that site's page title says nothing about the work
        found.append((rank[kind], file, not full, len(found), kind, url, title))
    for i in web.get("fullMatchingImages") or []:  # image files on WikiArt's servers, with no page listed
        u = i.get("url") or ""
        if _WIKIART_IMAGE.match(u):
            found.append((0, True, False, len(found), "wikiart", u, ""))
    out, seen = [], set()  # WikiArt's own pages before bare image files (their page title names the work)
    for *_, kind, url, title in sorted(found):
        c = {"found_url": url, "found_site": _host(url).removeprefix("www."), "found_kind": kind, "page_title": title}
        if kind == "wikiart":
            parts = wikiart_parts(url, title)
            if not parts:
                continue
            row = index_row_by_slug(index, parts["slug"]) if index is not None else None
            c.update({k2: parts[k2] for k2 in ("artist", "title", "year")})
            if row:
                c.update(row)
                c["found_site"] = "wikiart.org"
            key = parts["slug"].rsplit("-", 1)[0] if re.search(r"-\d{4}$", parts["slug"]) else parts["slug"]
        else:
            key = url
        if key in seen:
            continue
        seen.add(key)
        if kind == "wikiart" and c["found_url"].startswith(("http://uploads", "https://uploads")):
            c["found_url"] = f"https://www.wikiart.org/en/{parts['slug']}"  # cite the artwork's page, not the file
        out.append(c)
        if len(out) == k:
            break
    return out


def _index_tables(index: "Index") -> tuple[dict, dict, dict]:
    """(WikiArt slug "<artist>/<title>" -> row, curated Wikidata QID -> row, artwork ID -> row), built once per index
    (one pass over its artwork IDs) and kept on it."""
    tables = getattr(index, "_tables", None)
    if tables is None:
        by_slug, by_qid, by_id = {}, {}, {}
        for i, aid in enumerate(index.artwork_ids()):
            by_id.setdefault(aid, i)
            a, t = slugs(aid)
            if aid.startswith("Wikidata/") and _QID.fullmatch(t):  # a curated work (add_extra_works.py)
                by_qid.setdefault(t, i)
            else:
                by_slug.setdefault(f"{a}/{t}", i)
        tables = index._tables = (by_slug, by_qid, by_id)
    return tables


def index_row_by_slug(index: "Index", slug: str) -> dict | None:
    """The index row whose ArtEmis ID is "<Style>/<artist-slug>_<title-slug>" for this WikiArt slug, or None."""
    i = _index_tables(index)[0].get(slug)
    return index.row(i) if i is not None else None


def index_row_by_qid(index: "Index", qid: str | None) -> dict | None:
    """The curated index row (source "wikidata") for this Wikidata item, or None."""
    i = _index_tables(index)[1].get(qid or "")
    return index.row(i) if i is not None else None


def index_position(index: "Index | None", artwork_id: str) -> int | None:
    """The row number of this artwork ID in the index (for its embedding), or None."""
    return None if index is None else _index_tables(index)[2].get(artwork_id or "")


def with_index_row(art: dict, index: "Index | None") -> dict:
    """A work a viewer's Wikipedia or Wikidata link named, with its index row when the index has it: a curated work
    by its QID, a WikiArt work by the item's WikiArt ID (P6002). The link's own names are kept (as for a WikiArt
    link); art["artwork_id"] then says the work is in the index."""
    if index is None:
        return art
    row = index_row_by_qid(index, art.get("link_qid")) or (
        index_row_by_slug(index, art["wikiart_id"]) if art.get("wikiart_id") else None)
    if not row:
        return art
    row = {k: v for k, v in row.items() if k != "score"}
    return {**art, **row, **{k: art[k] for k in ("artist", "title") if art.get(k)},
            "year": art.get("year") or row.get("year") or "", "verified": True}


def found_page_source(art: dict) -> Source:
    """The page a reverse image search found the image on, as a document the analysis may cite (what it records:
    the page title, and the artist and title read from it)."""
    rows = [("Page", art.get("page_title")), ("Title", art.get("title")), ("Artist", art.get("artist")),
            ("Date", art.get("year"))]
    head = (f"The viewer gave this page as the artwork's own page: {art['found_url']}." if
            art.get("identified_by") == "link" else f"A reverse image search found this image on {art['found_url']}.")
    text = head + "\n" + "\n".join(f"{k}: {v}" for k, v in rows if v)
    if art.get("page_text"):
        text += "\n" + art["page_text"]
    name = {"wikiart": "WikiArt", "wikipedia": "Wikipedia", "wikidata": "Wikidata"}.get(
        art.get("found_kind") or "", art.get("found_site") or "museum")
    return Source(art.get("found_kind") or "web", f"{name}: {art.get('artist', '')}, {art.get('title', '')}",
                  art["found_url"], text)


_WEB: "OrderedDict[tuple, dict]" = OrderedDict()
_WEB_LOCK = threading.Lock()
WEB_VERSION = "2026-12-18.1"


def clear_web_cache() -> None:
    with _WEB_LOCK:
        _WEB.clear()


def reverse_search(img, key: str | None, image_sha256: str | None = None, post=None) -> dict | None:
    """Google Vision web detection for the image, cached per image (memory, this process; successful answers only).
    None when there is no key or the request failed (logged with the status only)."""
    if not key:
        return None
    image = jpeg_bytes(img)
    ck = (image_sha256 or hashlib.sha256(image).hexdigest(), WEB_VERSION)
    with _WEB_LOCK:
        if ck in _WEB:
            _WEB.move_to_end(ck)
            return copy.deepcopy(_WEB[ck])
    web, err = web_detection(image, key, post)
    if web is None:
        LOG.warning("reverse image search skipped: %s", err)
        return None
    LOG.info("reverse image search: %d pages with the image", len(web.get("pagesWithMatchingImages") or []))
    with _WEB_LOCK:
        _WEB[ck] = copy.deepcopy(web)
        while len(_WEB) > ANSWER_CACHE_MAX:
            _WEB.popitem(last=False)
    return web


# ---- "Know the artwork? Paste its WikiArt or Wikipedia link": the viewer names the work. Only these sites are
# accepted, and the request URLs are built here from the parts read out of the link (never the link itself).
LINK_DOMAINS = {"wikiart.org": "wikiart", "wikipedia.org": "wikipedia", "wikidata.org": "wikidata"}
LINK_MAX = 500             # characters; a longer "link" is refused
PAGE_TEXT_MAX = 1500       # characters of the linked page's summary given to the model as a document
_WIKI_LANG = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")
_QID = re.compile(r"Q[1-9]\d{0,11}")


@dataclass
class LinkResult:
    art: dict | None = None
    error: str = ""  # "domain" (not one of LINK_DOMAINS), "not_artwork" (an artist's or list page), "fetch"


def http_get_text(url: str, max_bytes: int = 400_000) -> str:
    """GET -> text (an HTML page), at most max_bytes. Raises on any network or HTTP error. Monkeypatched in the tests."""
    import requests
    with timed("http", host=urlsplit(url).hostname or "?"), \
            requests.get(url, timeout=TIMEOUT, stream=True, allow_redirects=False,
                         headers={"User-Agent": USER_AGENT, "Accept": "text/html"}) as r:
        r.raise_for_status()
        raw = r.raw.read(max_bytes, decode_content=True)
    return raw.decode(r.encoding or "utf-8", errors="replace")


def link_kind(url: str) -> str:
    """'wikiart' | 'wikipedia' | 'wikidata' for an http(s) link on those sites (any subdomain), else ''. Links with
    a user name, password or unusual port are refused."""
    url = (url or "").strip()
    if not url or len(url) > LINK_MAX or any(c.isspace() for c in url):
        return ""
    try:
        u = urlsplit(url)
        port = u.port
    except ValueError:
        return ""
    if u.scheme not in ("http", "https") or u.username or u.password or port not in (None, 80, 443):
        return ""
    host = (u.hostname or "").rstrip(".")
    for dom, kind in LINK_DOMAINS.items():
        if host == dom or host.endswith("." + dom):
            return kind
    return ""


def _same_page(url: str) -> str:
    """A URL compared without scheme, "www."/"m." and a trailing slash (to avoid listing one page twice)."""
    try:
        u = urlsplit(url or "")
    except ValueError:
        return url or ""
    host = (u.hostname or "").removeprefix("www.").replace(".m.wikipedia.org", ".wikipedia.org")
    return f"{host}{unquote(u.path).rstrip('/')}".replace(" ", "_").lower()


def _entity(qid: str, get) -> dict:
    d = get(WIKIDATA_API, {"action": "wbgetentities", "ids": qid, "props": "labels|claims",
                           "languages": "en", "format": "json"})
    return (d.get("entities") or {}).get(qid) or {}


def _claim_ids(ent: dict, prop: str) -> list:
    out = []
    for c in (ent.get("claims") or {}).get(prop) or []:
        v = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value")
        if isinstance(v, dict) and v.get("id"):
            out.append(v["id"])
    return out


def _claim_year(ent: dict, prop: str = "P571") -> str:
    for c in (ent.get("claims") or {}).get(prop) or []:
        v = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value")
        m = re.match(r"[+-]?0*(\d{3,4})-", (v or {}).get("time", "") if isinstance(v, dict) else "")
        if m:
            return m.group(1)
    return ""


def _label(ent: dict) -> str:
    return ((ent.get("labels") or {}).get("en") or {}).get("value", "")


def _from_wikidata(qid: str, get) -> dict | None:
    """An artwork's Wikidata item -> {title, artist, year, link_qid, link_artist_qid}; None when the item records no
    creator (P170), e.g. an artist or a place."""
    ent = _entity(qid, get)
    creators = _claim_ids(ent, "P170")
    if not ent or not creators:
        return None
    artist = _label(_entity(creators[0], get))
    title = _label(ent)
    if not (artist and title):
        return None
    wikiart = [((c.get("mainsnak") or {}).get("datavalue") or {}).get("value")
               for c in (ent.get("claims") or {}).get("P6002") or []]
    wikiart = [w for w in wikiart if isinstance(w, str) and "/" in w]  # an artwork's ID: "<artist>/<title>"
    return {"title": title, "artist": artist, "year": _claim_year(ent), "link_qid": qid, "qid": qid,
            "link_artist_qid": creators[0], **({"wikiart_id": wikiart[0]} if wikiart else {})}


# ---------------------------------------------------------------- suggested works (the viewer's links -> the curated list)
SUGGEST_TAG = "SUGGESTED_EXTRA_WORK"
SUGGEST = logging.getLogger("artfae.suggest")  # one INFO line per work a viewer's link identified (server log only)
SUGGEST_MAX = 2000  # links remembered as already logged (this process)
_SUGGESTED: OrderedDict = OrderedDict()
_SUGGESTED_LOCK = threading.Lock()


def commons_page(file_name: str) -> str:
    """A Wikimedia Commons file name (Wikidata's P18 value) -> its file page URL (add_extra_works.py reads it)."""
    return "https://commons.wikimedia.org/wiki/File:" + quote(file_name.strip().replace(" ", "_"), safe="(),'!-._~")


def suggested_work(art: dict, qid: str | None, get=None) -> dict:
    """The work a viewer's link identified, as a row for scripts/extra_works.csv: {link, wikidata_id, artist, title,
    date, image_url, in_index}. image_url: the Commons file page of the item's image (P18), when get is given and
    Wikidata records one; date: the link's year, else the item's inception (P571); in_index: the index row's
    artwork ID when the work is already in the index."""
    year = str(art.get("year") or "")
    row = {"link": art.get("found_url") or "", "wikidata_id": qid if qid and _QID.fullmatch(qid) else "",
           "artist": art.get("artist") or "", "title": art.get("title") or "",
           "date": year if re.fullmatch(r"\d{3,4}", year) else "", "image_url": "", "in_index": art.get("artwork_id") or ""}
    if row["wikidata_id"] and get is not None:
        ent = _entity(row["wikidata_id"], get)
        files = [((c.get("mainsnak") or {}).get("datavalue") or {}).get("value")
                 for c in (ent.get("claims") or {}).get("P18") or []]
        files = [f for f in files if isinstance(f, str) and f.strip()]
        row["image_url"] = commons_page(files[0]) if files else ""
        row["date"] = row["date"] or _claim_year(ent)
    return row


def log_suggested_work(art: dict, qid: str | None = None, get=None) -> dict | None:
    """Write the work a viewer's "Know the artwork?" link identified to the server log, once per link per process:
    "SUGGESTED_EXTRA_WORK {json}" (suggested_work; one line, ASCII). Only the public artwork page and what the
    sources record about the work; nothing about the viewer or the upload. scripts/import_suggested_works.py reads
    these lines into scripts/extra_works.csv. -> the row logged, or None (not a link, or logged already)."""
    link = art.get("found_url") or ""
    if art.get("identified_by") != "link" or not link:
        return None
    with _SUGGESTED_LOCK:
        if link in _SUGGESTED:
            return None
        _SUGGESTED[link] = True
        while len(_SUGGESTED) > SUGGEST_MAX:
            _SUGGESTED.popitem(last=False)
    try:
        row = suggested_work(art, qid, get)
    except Exception as e:  # noqa: BLE001  Wikidata unreachable: the row without its image
        LOG.warning("suggested work: Wikidata image lookup failed (%s)", type(e).__name__)
        row = suggested_work(art, qid, None)
    SUGGEST.info("%s %s", SUGGEST_TAG, json.dumps(row, ensure_ascii=True, sort_keys=True))
    return row


def clear_suggested() -> None:
    with _SUGGESTED_LOCK:
        _SUGGESTED.clear()


def resolve_link(url: str, index: "Index | None" = None, get=None, get_text=None) -> LinkResult:
    """The viewer's link -> the artwork it names: WikiArt (title, artist and date from the page title; the index row
    when the work is in the index), Wikipedia (the article's Wikidata item, and its summary as text) or Wikidata (the
    item). Never raises."""
    get, get_text = get or http_get, get_text or http_get_text
    kind = link_kind(url)
    if not kind:
        return LinkResult(error="domain")
    u = urlsplit(url.strip())
    base = {"identified_by": "link", "verified": False, "style": "", "found_kind": kind}
    try:
        if kind == "wikiart":
            parts = wikiart_parts(f"https://www.wikiart.org{u.path}")
            if not parts:
                return LinkResult(error="not_artwork")
            page = f"https://www.wikiart.org/en/{parts['slug']}"
            try:
                m = re.search(r"<title>([^<]{1,400})</title>", get_text(page), re.I)
                parts = wikiart_parts(page, m.group(1) if m else "") or parts
            except Exception as e:  # noqa: BLE001  the page did not answer: the names in the link itself
                LOG.warning("link: WikiArt page not read (%s)", type(e).__name__)
            row = index_row_by_slug(index, parts["slug"]) if index is not None else None
            art = {**base, "artist": parts["artist"], "title": parts["title"], "year": parts["year"],
                   "found_url": page, "found_site": "wikiart.org",
                   "page_title": f"{parts['title']} - {parts['artist']} - WikiArt.org"}
            if row:  # a work in the index: its own row (WikiArt ID, style), with the page's own names
                art = {**art, **row, "verified": True, "found_url": page,
                       **{k: v for k, v in (("artist", parts["artist"]), ("title", parts["title"]),
                                            ("year", parts["year"] or row.get("year") or "")) if v}}
            return LinkResult(art)
        if kind == "wikipedia":
            lang = (u.hostname or "").split(".")[0]
            m = re.match(r"/wiki/([^?#]+)$", u.path)
            if not _WIKI_LANG.fullmatch(lang) or not m:
                return LinkResult(error="not_artwork")
            title = unquote(m.group(1)).replace(" ", "_")
            d = get(f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(title, safe='')}")
            qid = d.get("wikibase_item") or ""
            art = _from_wikidata(qid, get) if _QID.fullmatch(qid) else None
            if not art:
                return LinkResult(error="not_artwork")
            page = f"https://{lang}.wikipedia.org/wiki/{quote(title, safe='')}"
            art.update(base, found_url=page, found_site=f"{lang}.wikipedia.org", verified=True,
                       page_title=d.get("title") or title.replace("_", " "),
                       page_text=(d.get("extract") or "")[:PAGE_TEXT_MAX])
            return LinkResult(with_index_row(art, index))
        m = re.match(r"/(?:wiki|entity)/(Q[1-9]\d{0,11})/?$", u.path)  # wikidata.org
        art = _from_wikidata(m.group(1), get) if m else None
        if not art:
            return LinkResult(error="not_artwork")
        art.update(base, found_url=f"https://www.wikidata.org/wiki/{art['link_qid']}", found_site="wikidata.org",
                   verified=True, page_title=art["title"])
        return LinkResult(with_index_row(art, index))
    except Exception as e:  # noqa: BLE001  network, HTTP or decoding error: logged with its type only
        LOG.warning("link: %s lookup failed (%s)", kind, type(e).__name__)
        return LinkResult(error="fetch")
