"""The compact artwork index for Streamlit Cloud (scripts/build_cloud_index.py, iconography.CLOUD_INDEX): its file
format, the pinned download (commit + SHA-256), and what an upload shows with it in cloud_live mode: an identified
upload gets the same summary card and sources as the gallery example; an unidentified one the 3 most similar works.

  pytest tests/test_cloud_index.py -v
The app tests need torch, the cached CLIP checkpoint and a copy of the published index (the Hugging Face cache, or
app/assets/wikiart_index.npz, which is the same file); they are skipped otherwise. test_published_file_matches_the_pin
downloads the file once (171 MB) when it is not cached.
"""
import hashlib
import io
import re
import shutil
import sys
from html import escape
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
import core  # noqa: E402
import i18n  # noqa: E402
import iconography as icon  # noqa: E402
import ui  # noqa: E402

EXAMPLES = core.load_examples()
CLIP = "openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
LOCAL_BUILD = icon.INDEX_FILE  # the published file is this local index, byte for byte


def published_copy(tmp_dir: Path | None = None) -> Path | None:
    """A copy of the published Cloud index with the pinned SHA-256, outside the repository when tmp_dir is given:
    the Hugging Face cache, else the local build (copied to tmp_dir). None when neither is there."""
    spec = icon.CLOUD_INDEX
    try:
        from huggingface_hub import try_to_load_from_cache
        p = try_to_load_from_cache(spec["repo"], spec["file"], revision=spec["revision"], repo_type="dataset")
        if isinstance(p, str) and icon.file_sha256(p) == spec["sha256"]:
            return Path(p)
    except Exception:  # noqa: BLE001
        pass
    if LOCAL_BUILD.exists() and icon.file_sha256(LOCAL_BUILD) == spec["sha256"]:
        if tmp_dir is None:
            return LOCAL_BUILD
        dst = Path(tmp_dir) / spec["file"]
        shutil.copyfile(LOCAL_BUILD, dst)
        return dst
    return None


def small_index(path, n=5, fields=icon.CLOUD_FIELDS):
    rng = np.random.default_rng(0)
    E = rng.normal(size=(n, 768)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    rows = [{"artwork_id": f"Baroque/artist-{i}_work-{i}-1650", "artist": f"Artist {i}", "title": f"Work {i}",
             "year": "1650", "style": "Baroque", "url": f"https://www.wikiart.org/en/artist-{i}/work-{i}-1650"}
            for i in range(n)]
    icon.save_index(path, E, rows, CLIP, "2026-12-09", fields=fields)
    return E, rows


# ================================================================ the file
def test_cloud_index_file_format_round_trips_and_is_deterministic(tmp_path):
    E, rows = small_index(tmp_path / "a.npz")
    small_index(tmp_path / "b.npz")
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()  # same input, same bytes
    idx = icon.load_index(tmp_path / "a.npz", clip=CLIP)
    assert idx.fields == icon.CLOUD_FIELDS and idx.built == "2026-12-09" and idx.embeddings.dtype == np.float16
    assert idx.row(3) == {**rows[3], "score": None}
    with np.load(tmp_path / "a.npz", allow_pickle=False) as z:  # plain numpy can read it (the dataset card)
        assert [str(f) for f in z["fields"]] == list(icon.CLOUD_FIELDS)


def test_older_index_files_without_fields_still_load(tmp_path):
    rows = [json_row := ["Baroque/a_b-1650", "A", "B", "1650", "Baroque"]]
    line = __import__("json").dumps(json_row).encode()
    np.savez_compressed(tmp_path / "old.npz", embeddings=np.ones((1, 768), np.float16), meta=np.frombuffer(line, np.uint8),
                        offsets=np.array([0, len(line)], np.int64), clip=np.array(CLIP), built=np.array("2026-12-05"))
    idx = icon.load_index(tmp_path / "old.npz", clip=CLIP)
    assert idx.fields == icon.META_FIELDS and idx.row(0)["title"] == "B" and rows


def test_fetch_checks_the_pinned_sha256(tmp_path, caplog):
    small_index(tmp_path / "i.npz")
    sha = hashlib.sha256((tmp_path / "i.npz").read_bytes()).hexdigest()
    good = {**icon.CLOUD_INDEX, "sha256": sha}
    assert len(icon.fetch_cloud_index(CLIP, good, path=tmp_path / "i.npz")) == 5
    with caplog.at_level("WARNING", logger="artfae.iconography"):
        assert icon.fetch_cloud_index(CLIP, {**good, "sha256": "0" * 64}, path=tmp_path / "i.npz") is None
        assert icon.fetch_cloud_index(CLIP, good, path=tmp_path / "absent.npz") is None
        assert icon.fetch_cloud_index("other@clip", good, path=tmp_path / "i.npz") is None
    text = caplog.text
    assert "does not match the pinned" in text and "download failed" in text and "another CLIP" in text


def test_the_download_is_pinned_to_a_commit_and_a_sha256():
    spec = icon.CLOUD_INDEX
    assert spec["repo"] == "nawazishpatana/artfae-wikiart-index" and spec["file"] == "wikiart_index_full.npz"
    assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"]) and re.fullmatch(r"[0-9a-f]{64}", spec["sha256"])


def test_index_mode_and_where_the_index_comes_from(tmp_path, monkeypatch):
    for raw, want in ((None, "auto"), ("OFF", "off"), ("hub", "hub"), ("local", "local"), ("nonsense", "auto")):
        if raw is None:
            monkeypatch.delenv("ICON_INDEX", raising=False)
        else:
            monkeypatch.setenv("ICON_INDEX", raw)
        assert icon.index_mode() == want
    small_index(tmp_path / "local.npz", fields=icon.META_FIELDS)
    small_index(tmp_path / "cloud.npz")
    monkeypatch.setattr(icon, "INDEX_FILE", tmp_path / "local.npz")
    monkeypatch.setitem(icon.CLOUD_INDEX, "sha256", icon.file_sha256(tmp_path / "cloud.npz"))
    monkeypatch.setenv("ICON_INDEX_PATH", str(tmp_path / "cloud.npz"))
    assert icon.index_for("gallery", "auto") is None and icon.index_for("cloud_live", "off") is None
    assert icon.index_for("full", "auto").fields == icon.META_FIELDS        # full mode: the local file
    assert icon.index_for("cloud_live", "auto").fields == icon.CLOUD_FIELDS  # Cloud: the pinned hub file
    assert icon.index_for("full", "hub").fields == icon.CLOUD_FIELDS
    monkeypatch.setattr(icon, "INDEX_FILE", tmp_path / "absent.npz")
    assert icon.index_for("full", "auto").fields == icon.CLOUD_FIELDS       # no local file: the hub file


@pytest.mark.skipif(not icon.INDEX_FILE.exists(), reason="app/assets/wikiart_index.npz not built")
def test_a_rebuild_from_the_local_index_gives_the_published_bytes():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_cloud_index
    data = build_cloud_index.build()
    assert hashlib.sha256(data).hexdigest() == icon.CLOUD_INDEX["sha256"] and len(data) < 180_000_000


def test_published_file_matches_the_pin():
    """The file on the hub at the pinned commit has the pinned SHA-256 and the expected content."""
    path = published_copy()
    if path is None or path == LOCAL_BUILD:
        try:
            from huggingface_hub import hf_hub_download
            spec = icon.CLOUD_INDEX
            path = Path(hf_hub_download(spec["repo"], spec["file"], repo_type="dataset", revision=spec["revision"]))
        except Exception as e:  # noqa: BLE001  (offline)
            pytest.skip(f"the hub is not reachable: {type(e).__name__}")
    assert icon.file_sha256(path) == icon.CLOUD_INDEX["sha256"]
    idx = icon.load_index(path, clip=CLIP)
    assert len(idx) == 117_713 and idx.embeddings.shape == (117_713, 768) and idx.fields == icon.FULL_FIELDS
    rows = [idx.row(i) for i in (0, 58_000, 117_711)]
    assert all(r["url"].startswith("https://www.wikiart.org/en/") and r["title"] and r["artist"] for r in rows)
    sources = [idx.row(i)["source"] for i in range(len(idx))]
    assert sources.count("artemis") == 80_031 and sources.count("wikiart") == 37_681 and sources.count("wikidata") == 1
    assert icon.curated_qid(idx.row(117_712)) == "Q124151522"  # the curated Manievich Self-Portrait
    n = np.linalg.norm(idx.embeddings[:2000].astype(np.float32), axis=1)
    assert np.allclose(n, 1, atol=2e-3)  # L2-normalised
    ids = {e["artwork_id"] for e in EXAMPLES}
    assert ids <= set(idx.artwork_ids())  # the 12 gallery examples are in it


# ================================================================ the app (cloud_live)
def _live_ready():
    try:
        import torch  # noqa: F401
        import inference as inf
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(inf.CLIP_MODEL, "pytorch_model.bin", revision=inf.CLIP_REVISION)
        return isinstance(cached, str) and published_copy() is not None
    except Exception:  # noqa: BLE001
        return False


needs_live = pytest.mark.skipif(not _live_ready(), reason="needs torch, the cached CLIP checkpoint and the Cloud index")
EX = 5  # Modigliani, Portrait of Paul Alexandre


def html_of(at):
    return " ".join(m.value for m in at.markdown)


def with_genre(get):
    """fake_web plus a Wikidata genre statement (P136) for the work."""
    def g(url, params=None):
        out = get(url, params)
        if url == icon.WIKIDATA_SPARQL and "VALUES ?p" in (params or {}).get("query", ""):
            out["results"]["bindings"].append({"p": {"value": "http://www.wikidata.org/prop/direct/P136"},
                                               "v": {"value": "http://www.wikidata.org/entity/Q134307"},
                                               "vl": {"value": "portrait"}})
        return out
    return g


@pytest.fixture
def cloud_app(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    from test_iconography import fake_web
    monkeypatch.setenv("APP_MODE", "cloud_live"); monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ICON_INDEX", "hub"); monkeypatch.setenv("ICON_INDEX_PATH", str(published_copy(tmp_path)))
    monkeypatch.setenv("ICON_SOURCES", "on")
    monkeypatch.setattr(icon, "http_get", with_genre(fake_web([])))
    st.cache_data.clear()
    icon._SOURCES.clear()  # the faked sources (with a genre), not ones cached by another test

    def start(lang):
        at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=900); at.run()
        if lang != "en":
            at.radio(key="lang").set_value(lang).run()
        assert not at.exception, at.exception
        return at
    return start


def level2(at):
    return next(m.value for m in at.markdown if '<div class="af-summary">' in m.value)


def resaved(i):
    from PIL import Image
    b = io.BytesIO(); Image.open(EXAMPLES[i]["path"]).convert("RGB").save(b, "JPEG", quality=90)
    return b.getvalue()


@needs_live
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_identified_upload_shows_the_examples_summary_card_and_sources(cloud_app, lang):
    at = cloud_app(lang)
    at.button(key=f"ex_{EX}").click().run()
    example = level2(at)
    at = cloud_app(lang)
    at.file_uploader(key="upload").set_value(("photo.jpg", resaved(EX), "image/jpeg")).run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    upload = level2(at)
    card = lambda h: re.search(r'<div class="af-summary">.*?</div>', h, re.S).group(0)  # noqa: E731
    assert card(upload) == card(example)  # title, artist · date, "Matched in collection"
    assert escape(i18n.t(lang, "icon_badge_matched")) in card(upload)
    facts = lambda h: h[h.index(card(h)) + len(card(h)):h.index("</ol>")]  # noqa: E731
    assert facts(upload) == facts(example)  # the same cited sentences and sources
    page = "https://www.wikiart.org/en/amedeo-modigliani/portrait-of-paul-alexandre-1909"
    assert f'<a href="{page}" target="_blank" rel="noopener">' in upload  # in the numbered sources
    html = html_of(at)  # the similarity is under "How this was found", not in Level 2
    assert re.search(re.escape(escape(i18n.t(lang, "icon_match", who="X", score="0")).split("X")[0]), html)
    assert not re.search(re.escape(escape(i18n.t(lang, "icon_match", who="X", score="0")).split("X")[0]), upload)
    assert escape(i18n.t(lang, "icon_no_index")) not in html
    rec = next(v for k, v in at.session_state._state.filtered_state.items() if k.startswith("icon_record_"))
    assert page in {u for _, u in rec.sources}  # listed once: as the WikiArt source, or as "Metadata: WikiArt"


@needs_live
def test_unidentified_upload_lists_the_three_most_similar_works_under_how_this_was_found(cloud_app):
    from PIL import Image
    at = cloud_app("en")
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8))
    b = io.BytesIO(); noise.save(b, "PNG")
    at.file_uploader(key="upload").set_value(("noise.png", b.getvalue(), "image/png")).run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    html = level2(at)
    card = re.search(r'<div class="af-summary">.*?</div>', html, re.S).group(0)
    assert f"<h5>{escape(i18n.t('en', 'icon_not_recognised'))}</h5>" in card
    assert escape(i18n.t("en", "icon_sum_similar", k=3)) not in html  # not in Level 2 itself
    how = " ".join(m.value for e in at.expander if e.label == i18n.t("en", "icon_how_h") for m in e.markdown)
    assert escape(i18n.t("en", "icon_sum_similar", k=3)) in how
    items = re.findall(r'<li><a href="(https://www\.wikiart\.org/en/[^"]+)" target="_blank" rel="noopener">([^<]+)</a>'
                       r' · similarity (0\.\d{3})</li>', how)
    assert len(items) == 3 and [float(s) for *_, s in items] == sorted((float(s) for *_, s in items), reverse=True)
    assert escape(i18n.t("en", "icon_no_index")) not in how


def test_gallery_card_tag_style_is_not_overridden():
    """.af-tag is the gallery card's viewers line; the summary card's chips have their own class."""
    css = ui.css("light")
    assert css.count(".af-tag {") == 1 and ".af-badge {" in css
