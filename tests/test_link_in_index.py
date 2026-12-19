"""A viewer's Wikipedia or Wikidata link that names a work already in the image index: a curated work by its
Wikidata QID, a WikiArt work by the item's WikiArt ID (P6002). The link then carries the index row, so the
SUGGESTED_EXTRA_WORK log line has in_index set, the sources use the linked item directly, and Level 2 says the work is
in the index, with the upload's similarity to it. An unidentified upload's top scores go to the server log.
No network: Wikidata and Wikipedia are faked.

  artfae_demo/.venv/bin/python -m pytest tests/test_link_in_index.py -v
"""
import json
import logging
import re
import sys
from html import escape
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tests")]
import i18n  # noqa: E402
import iconography as icon  # noqa: E402
from test_ai_identification import level2, needs_clip, upload_app  # noqa: E402,F401
from test_iconography import claude, no_real_network  # noqa: E402,F401
from test_viewer_link import manievich  # noqa: E402

CLIP = "openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
QID = "Q124151522"
CURATED = {"artwork_id": f"Wikidata/abraham-manievich_{QID}", "artist": "Abraham Manievich", "title": "Self-Portrait",
           "year": "1924", "style": "", "url": f"https://www.wikidata.org/wiki/{QID}", "source": "wikidata",
           "viewer_top": "", "viewer_share": "", "n_votes": ""}
OLD_JEW = {"artwork_id": "Baroque/rembrandt_portrait-of-an-old-jew-1654", "artist": "Rembrandt",
           "title": "Portrait of an Old Jew", "year": "1654", "style": "Baroque",
           "url": "https://www.wikiart.org/en/rembrandt/portrait-of-an-old-jew-1654", "source": "artemis",
           "viewer_top": "sadness", "viewer_share": "0.4", "n_votes": "5"}
OTHER = {**OLD_JEW, "artwork_id": "Realism/someone_work-1900", "artist": "Someone", "title": "Work", "year": "1900"}


def small_index(path, rows=(OTHER, OLD_JEW, CURATED), seed=0):
    E = np.random.default_rng(seed).normal(size=(len(rows), 768)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    icon.save_index(path, E, list(rows), CLIP, "2026-12-19", fields=icon.FULL_FIELDS)
    return icon.load_index(path), E


def entity(label, creator="Q2", year="", wikiart=""):
    claims = {"P170": [{"mainsnak": {"datavalue": {"value": {"id": creator}}}}]}
    if year:
        claims["P571"] = [{"mainsnak": {"datavalue": {"value": {"time": f"+{year}-00-00T00:00:00Z"}}}}]
    if wikiart:
        claims["P6002"] = [{"mainsnak": {"datavalue": {"value": wikiart}}}]
    return {"labels": {"en": {"value": label}}, "claims": claims}


ENTITIES = {QID: entity("Self-portrait", "Q1978510", "1924"), "Q1978510": entity("Abraham Manievich", creator=""),
            "Q9001": entity("Portrait of an Old Jew", "Q5598", "1654", wikiart="rembrandt/portrait-of-an-old-jew-1654"),
            "Q5598": entity("Rembrandt", creator=""), "Q9002": entity("Unindexed Work", "Q5598", "1650")}
for k in ("Q1978510", "Q5598"):
    ENTITIES[k]["claims"].pop("P170")


def fake_get(calls=None):
    def get(url, params=None):
        params = params or {}
        if calls is not None:
            calls.append((url, dict(params)))
        if url == icon.WIKIDATA_API and params.get("action") == "wbgetentities":
            return {"entities": {params["ids"]: ENTITIES.get(params["ids"], {})}}
        if "/api/rest_v1/page/summary/" in url:
            return {"title": "Portrait of an Old Jew", "extract": "A 1654 painting by Rembrandt.", "wikibase_item": "Q9001"}
        if url == icon.WIKIDATA_SPARQL:
            return {"results": {"bindings": []}}
        if url.startswith(icon.WIKIPEDIA_SUMMARY):
            return {"title": "x", "extract": "x.", "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/x"}}}
        return {"search": []}
    return get


# ---------------------------------------------------------------- lookups
def test_from_wikidata_reads_the_wikiart_id():
    assert icon._from_wikidata("Q9001", fake_get())["wikiart_id"] == "rembrandt/portrait-of-an-old-jew-1654"
    assert "wikiart_id" not in icon._from_wikidata(QID, fake_get())


def test_index_lookups(tmp_path):
    idx, _ = small_index(tmp_path / "i.npz")
    assert icon.index_row_by_qid(idx, QID)["artwork_id"] == CURATED["artwork_id"]
    assert icon.index_row_by_qid(idx, "Q1") is None and icon.index_row_by_qid(idx, None) is None
    assert icon.index_row_by_slug(idx, "rembrandt/portrait-of-an-old-jew-1654")["title"] == "Portrait of an Old Jew"
    assert icon.index_row_by_slug(idx, f"abraham-manievich/{QID}") is None  # curated rows only by their QID
    assert icon.index_position(idx, OLD_JEW["artwork_id"]) == 1 and icon.index_position(idx, "x") is None
    assert icon.index_position(None, OLD_JEW["artwork_id"]) is None


def test_with_index_row_keeps_the_links_names(tmp_path):
    idx, _ = small_index(tmp_path / "i.npz")
    art = {"identified_by": "link", "found_url": "u", "title": "Self-portrait", "artist": "Abraham Manievich",
           "year": "", "link_qid": QID}
    out = icon.with_index_row(art, idx)
    assert out["artwork_id"] == CURATED["artwork_id"] and out["title"] == "Self-portrait" and out["year"] == "1924"
    assert out["found_url"] == "u" and out["verified"] and "score" not in out
    assert icon.with_index_row({**art, "link_qid": "Q1"}, idx) == {**art, "link_qid": "Q1"}
    assert icon.with_index_row(art, None) == art


# ---------------------------------------------------------------- links
def test_a_wikidata_link_to_a_curated_work_is_in_the_index(tmp_path):
    idx, _ = small_index(tmp_path / "i.npz")
    a = icon.resolve_link(f"https://www.wikidata.org/wiki/{QID}", idx, get=fake_get()).art
    assert a["artwork_id"] == CURATED["artwork_id"] and icon.curated_qid(a) == QID
    assert icon.suggested_work(a, QID, None)["in_index"] == CURATED["artwork_id"]  # the live log had ""


def test_a_wikipedia_link_to_a_wikiart_work_is_in_the_index_by_its_wikiart_id(tmp_path):
    idx, _ = small_index(tmp_path / "i.npz")
    a = icon.resolve_link("https://en.wikipedia.org/wiki/Portrait_of_an_Old_Jew", idx, get=fake_get()).art
    assert a["artwork_id"] == OLD_JEW["artwork_id"] and a["link_qid"] == "Q9001" and a["source"] == "artemis"
    calls = []
    src = icon.gather_sources(a, fake_get(calls))
    assert src.qid == "Q9001" and src.items[0].kind == "wikiart"
    assert not any('P6002 "' in (p.get("query") or "") for _, p in calls)  # the linked item is used directly


def test_a_link_to_a_work_not_in_the_index_is_unchanged(tmp_path):
    idx, _ = small_index(tmp_path / "i.npz")
    a = icon.resolve_link("https://www.wikidata.org/wiki/Q9002", idx, get=fake_get()).art
    assert "artwork_id" not in a and icon.suggested_work(a, "Q9002", None)["in_index"] == ""


def test_the_suggested_log_line_has_in_index(tmp_path):
    idx, _ = small_index(tmp_path / "i.npz")
    lines = []
    h = logging.Handler(); h.emit = lambda r: lines.append(r.getMessage())
    lg = logging.getLogger("artfae.suggest"); lg.addHandler(h); lg.setLevel(logging.INFO)
    try:
        a = icon.resolve_link(f"https://www.wikidata.org/wiki/{QID}", idx, get=fake_get()).art
        icon.log_suggested_work(a, QID, fake_get())
    finally:
        lg.removeHandler(h)
    assert json.loads(lines[0].split(" ", 1)[1])["in_index"] == CURATED["artwork_id"]


# ---------------------------------------------------------------- the app
@pytest.fixture
def indexed_app(upload_app, monkeypatch, tmp_path):
    import streamlit as st
    idx, E = small_index(tmp_path / "local.npz")
    monkeypatch.setattr(icon, "INDEX_FILE", tmp_path / "local.npz")
    monkeypatch.setenv("ICON_INDEX", "local")
    st.cache_resource.clear()
    yield upload_app
    st.cache_resource.clear()


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_says_a_linked_work_is_already_in_the_index(indexed_app, claude, monkeypatch, lang):
    at, _ = indexed_app(manievich(0.754, 0.74, 0.73), lang, opt_in=False, wrap=lambda get: fake_get())
    box = [t for t in at.text_input if t.key.startswith("icon_link_")][0]
    box.input(f"https://www.wikidata.org/wiki/{QID}").run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    html = level2(at)
    pre, _, post = i18n.t(lang, "icon_link_in_index", n="3", score="@", t="0.95").partition("@")
    m = re.search(re.escape(escape(pre)) + r"(-?\d\.\d{3})" + re.escape(escape(post)), html)
    assert m, html  # with the upload's own similarity to that work
    assert -1 <= float(m.group(1)) <= 1


@needs_clip
def test_app_says_nothing_for_a_link_to_a_work_not_in_the_index(indexed_app, claude):
    at, _ = indexed_app(manievich(0.754, 0.74, 0.73), "en", opt_in=False, wrap=lambda get: fake_get())
    [t for t in at.text_input if t.key.startswith("icon_link_")][0].input("https://www.wikidata.org/wiki/Q9002").run()
    assert not at.exception
    html = level2(at)
    assert "Unindexed Work" in html and "already in the image index" not in html


@needs_clip
def test_an_unidentified_upload_logs_its_top_scores(indexed_app, claude):
    lines = []
    h = logging.Handler(); h.emit = lambda r: lines.append(r.getMessage())
    lg = logging.getLogger("artfae.app"); lg.addHandler(h)
    try:
        at, _ = indexed_app(manievich(0.754, 0.74, 0.73), "en", opt_in=False, wrap=lambda get: fake_get())
    finally:
        lg.removeHandler(h)
    miss = [x for x in lines if x.startswith("identification: not identified")]
    assert len(miss) == 1, lines
    assert re.fullmatch(r"identification: not identified \(threshold\) best=0\.754 gap=\S+ top=\S+=0\.754 \S+=0\.740 "
                        r"\S+=0\.730", miss[0]), miss[0]
