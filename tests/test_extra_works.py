"""scripts/add_extra_works.py and curated index works (source "wikidata", not on WikiArt): the list is validated,
each row is checked against its Wikidata item, the merge never adds a work twice, and an identified upload is
labelled "checked on Wikidata" with the Wikidata item as its source (no WikiArt page is made up).

The last tests need the local index with the curated works, torch and the cached CLIP checkpoint: a 474 px
Pinterest-size copy of Abraham Manievich's 1924 charcoal Self-Portrait (Q124151522; the Wikimedia Commons file,
public domain, resized and saved as JPEG quality 80, as Pinterest serves pins) must match it at >= 0.95.
No network: every request is faked.

  artfae_demo/.venv/bin/python -m pytest tests/test_extra_works.py -v
"""
import hashlib
import io
import json
import re
import sys
from html import escape
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts" / "add_extra_works.py").exists():
    pytest.skip("scripts are not in the app bundle", allow_module_level=True)
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "app")]
import add_extra_works as extra  # noqa: E402
import iconography as icon  # noqa: E402

QID, CREATOR = "Q124151522", "Q1978510"
FILE = "Abraham Manievich. Self-Portrait.jpg"
ROW = {"wikidata_id": QID, "image_url": "https://commons.wikimedia.org/wiki/File:Abraham_Manievich._Self-Portrait.jpg",
       "artist": "Abraham Manievich", "title": "Self-Portrait", "date": "1924"}
PIN = ROOT / "tests" / "fixtures" / "manievich_self_portrait_pin474.jpg"
USER_PIN = ROOT / "tests" / "fixtures" / "manievich_self_portrait_pinterest.jpg"  # the copy a viewer uploaded


def entity(qid=QID, creator=CREATOR, year="1924", p18=FILE, label="Self-portrait"):
    claims = {}
    if creator:
        claims["P170"] = [{"mainsnak": {"datavalue": {"value": {"id": creator}}}}]
    if year:
        claims["P571"] = [{"mainsnak": {"datavalue": {"value": {"time": f"+{year}-00-00T00:00:00Z"}}}}]
    if p18:
        claims["P18"] = [{"mainsnak": {"datavalue": {"value": p18}}}]
    return {"id": qid, "labels": {"en": {"value": label}}, "claims": claims}


# ---------------------------------------------------------------- the list
def test_the_curated_list_starts_with_the_manievich_self_portrait():
    rows = extra.read_list(extra.CSV)
    assert rows[0] == ROW


@pytest.mark.parametrize("body, msg", [
    ("wikidata_id,image_url,artist,title\nQ1,u,a,t\n", "columns"),
    ("wikidata_id,image_url,artist,title,date\nX1,u,a,t,1900\n", "not a Wikidata item id"),
    ("wikidata_id,image_url,artist,title,date\nQ1,u,,t,1900\n", "every column"),
    ("wikidata_id,image_url,artist,title,date\nQ1,u,a,t,c. 1900\n", "must be a year"),
    ("wikidata_id,image_url,artist,title,date\nQ1,u,a,t,1900\nQ1,v,b,s,1901\n", "listed twice"),
])
def test_a_bad_list_is_refused(tmp_path, body, msg):
    p = tmp_path / "l.csv"
    p.write_text(body)
    with pytest.raises(ValueError, match=msg):
        extra.read_list(p)


@pytest.mark.parametrize("url, name", [
    ("https://commons.wikimedia.org/wiki/File:Abraham_Manievich._Self-Portrait.jpg", FILE),
    ("https://commons.wikimedia.org/wiki/Special:FilePath/Abraham%20Manievich.%20Self-Portrait.jpg", FILE),
    ("https://upload.wikimedia.org/wikipedia/commons/8/89/Abraham_Manievich._Self-Portrait.jpg", FILE),
    ("https://upload.wikimedia.org/wikipedia/commons/thumb/8/89/Abraham_Manievich._Self-Portrait.jpg/474px-x.jpg", FILE),
    ("http://commons.wikimedia.org/wiki/File:A.jpg", None),
    ("https://example.org/wiki/File:A.jpg", None),
    ("https://commons.wikimedia.org/wiki/Main_Page", None),
])
def test_commons_file_names(url, name):
    assert extra.commons_file(url) == name


# ---------------------------------------------------------------- the Wikidata check
def test_check_item_accepts_the_matching_item():
    assert extra.check_item(ROW, entity(), "Abraham Manievich") == []
    assert extra.check_item(ROW, entity(p18="abraham_Manievich._Self-Portrait.jpg"), "Abraham Manievitch") == []


@pytest.mark.parametrize("ent, creator, problem", [
    ({}, "", "does not exist"),
    (entity(creator=None), "", "no creator"),
    (entity(), "David Burliuk", "not 'Abraham Manievich'"),
    (entity(year="1925"), "Abraham Manievich", "dates it 1925"),
    (entity(p18="Other.jpg"), "Abraham Manievich", "is not the item's image"),
    (entity(p18=None), "Abraham Manievich", "is not the item's image"),
])
def test_check_item_refuses_a_mismatch(ent, creator, problem):
    assert any(problem in p for p in extra.check_item(ROW, ent, creator))


def test_no_image_check_for_a_url_outside_commons():
    row = {**ROW, "image_url": "https://example.org/a.jpg"}
    assert extra.check_item(row, entity(p18=None), "Abraham Manievich") == []


class FakeGet:
    def __init__(self, ent, img=b"jpeg-bytes", sha1=None, creator_label="Abraham Manievich"):
        self.ent, self.img, self.creator_label, self.urls = ent, img, creator_label, []
        self.sha1 = sha1 if sha1 is not None else hashlib.sha1(img).hexdigest()

    def __call__(self, url, params=None):
        self.urls.append((url, params))
        if url == icon.WIKIDATA_API:
            q = params["ids"]
            e = self.ent if q == QID else {"id": q, "labels": {"en": {"value": self.creator_label}}}
            return json.dumps({"entities": {q: e or {"id": q, "missing": ""}}}).encode()
        if url == extra.COMMONS_API:
            assert params["titles"] == f"File:{FILE}"
            return json.dumps({"query": {"pages": {"1": {"imageinfo": [{
                "url": "https://upload.wikimedia.org/wikipedia/commons/8/89/x.jpg?utm_source=c", "sha1": self.sha1}]}}}}).encode()
        if url == "https://upload.wikimedia.org/wikipedia/commons/8/89/x.jpg":
            return self.img
        raise AssertionError(url)


def test_fetch_checks_then_downloads_the_commons_file_once(tmp_path):
    g = FakeGet(entity())
    problems, img = extra.fetch(ROW, g, tmp_path)
    assert problems == [] and img.read_bytes() == b"jpeg-bytes"
    n = len(g.urls)
    assert extra.fetch(ROW, g, tmp_path) == ([], img) and len(g.urls) == n  # cached: no request


def test_fetch_refuses_a_wrong_item_without_downloading(tmp_path):
    g = FakeGet(entity(), creator_label="David Burliuk")
    problems, img = extra.fetch(ROW, g, tmp_path)
    assert img is None and "David Burliuk" in problems[0]
    assert not any("upload.wikimedia.org" in u for u, _ in g.urls)
    problems, img = extra.fetch({**ROW, "wikidata_id": QID}, FakeGet(None), tmp_path / "b")
    assert img is None and "does not exist" in problems[0]


def test_fetch_refuses_an_image_with_the_wrong_sha1(tmp_path):
    problems, img = extra.fetch(ROW, FakeGet(entity(), sha1="0" * 40), tmp_path)
    assert img is None and "SHA-1" in problems[0] and not (tmp_path / "img" / f"{QID}.jpg").exists()


def test_getter_keeps_the_delay():
    t, slept = [0.0], []
    g = extra.Getter(1.0, opener=lambda u: u.encode(), sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)),
                     clock=lambda: t[0])
    assert g.get("https://x/a", {"q": "1 2"}) == b"https://x/a?q=1+2"
    g.get("https://x/b")
    assert slept == [1.0] and g.requests == 2


# ---------------------------------------------------------------- the averaged embedding
def test_small_copies_are_pinterest_sizes():
    from PIL import Image
    data = PIN.read_bytes()
    out = extra.variants(data)
    assert out[0] == data and len(out) == 1 + len(extra.PIN_WIDTHS)
    sizes = [Image.open(io.BytesIO(b)).size for b in out[1:]]
    assert sizes == [(236, 282), (474, 566)]  # aspect kept; an image no wider is only re-encoded
    assert extra.VARIANTS == "avg-full-236-474q80"


def test_averaged_is_the_normalised_mean():
    m = extra.averaged(np.stack([unit(1), unit(0, 1), unit(1, 1)]))
    assert np.isclose(np.linalg.norm(m), 1) and np.allclose(m, unit(1, 1))
    assert np.allclose(extra.averaged(np.stack([unit(0, 0, 2)])), unit(0, 0, 1))


# ---------------------------------------------------------------- the merge
def unit(*v):
    e = np.zeros(4, np.float32)
    e[: len(v)] = v
    return e / np.linalg.norm(e)


def index_of(*vecs):
    rows = [{"artwork_id": f"Realism/someone_work-{i}", "artist": "Someone", "title": f"Work {i}", "year": "",
             "style": "Realism", "url": f"https://www.wikiart.org/en/someone/work-{i}", "source": "wikiart",
             "viewer_top": "", "viewer_share": "", "n_votes": ""} for i in range(len(vecs))]
    return rows, np.stack(vecs)


def test_merge_appends_a_curated_work_as_source_wikidata():
    rows, E = index_of(unit(1), unit(0, 1))
    out, E2, rep = extra.merge(rows, E, [ROW], unit(0, 0, 1)[None], 0.95)
    assert rep == {"added": [QID], "updated": [], "skipped": []} and len(out) == 3 and E2.shape == (3, 4)
    new = out[-1]
    assert new == {"artwork_id": f"Wikidata/abraham-manievich_{QID}", "artist": "Abraham Manievich",
                   "title": "Self-Portrait", "year": "1924", "style": "", "url": f"https://www.wikidata.org/wiki/{QID}",
                   "source": "wikidata", "viewer_top": "", "viewer_share": "", "n_votes": ""}
    assert set(new) == set(icon.FULL_FIELDS) and icon.curated_qid(new) == QID
    assert icon.artist_slug(new["artwork_id"]) == "abraham-manievich"  # the artist fallback counts it
    assert rows == index_of(unit(1), unit(0, 1))[0]  # the input is not changed


def test_merge_never_adds_a_work_twice():
    rows, E = index_of(unit(1))
    rows, E, _ = extra.merge(rows, E, [ROW], unit(0, 1)[None], 0.95)
    again, E2, rep = extra.merge(rows, E, [ROW], unit(0, 1)[None], 0.95)  # a rerun
    assert rep["added"] == [] and rep["skipped"][0][0] == QID and len(again) == 2
    upd, E3, rep = extra.merge(rows, E, [{**ROW, "title": "Self-portrait"}], unit(0, 0, 1)[None], 0.95)
    assert rep["updated"] == [QID] and len(upd) == 2 and upd[1]["title"] == "Self-portrait"
    assert np.allclose(E3[1], unit(0, 0, 1))
    one, _, rep = extra.merge(index_of(unit(1))[0], index_of(unit(1))[1], [ROW, ROW], np.stack([unit(0, 1)] * 2), 0.95)
    assert rep["added"] == [QID] and len(one) == 2  # listed twice in one run (read_list refuses that anyway)


def test_merge_skips_a_picture_that_is_already_in_the_index():
    rows, E = index_of(unit(1), unit(0, 1))
    out, _, rep = extra.merge(rows, E, [ROW], unit(0.02, 1)[None], 0.95)
    assert out == rows and rep["skipped"] == [(QID, "same picture as Realism/someone_work-1 (cosine 1.000)")]


def test_add_wikiart_artists_does_not_take_a_curated_work_for_a_wikiart_title():
    """A later WikiArt "Self-Portrait (1912)" by the same artist is another work: only the picture decides."""
    import add_wikiart_artists as add
    rows, E = index_of(unit(1))
    rows, E, _ = extra.merge(rows, E, [ROW], unit(0, 1)[None], 0.95)
    w = {"slug": "self-portrait-1912", "title": "Self-Portrait", "year": "1912", "artist": "Abraham Manievich",
         "url": "https://www.wikiart.org/en/abraham-manievich/self-portrait-1912", "style": "Expressionism"}
    out, _, rep = add.merge(rows, E, set(), [w], unit(0, 0, 1)[None], "abraham-manievich", 0.95)
    assert rep["added"] == ["self-portrait-1912"] and len(out) == 3
    out, _, rep = add.merge(rows, E, set(), [w], unit(0, 1)[None], "abraham-manievich", 0.95)  # the same picture
    assert rep["added"] == [] and "same picture" in rep["skipped"][0][1]


# ---------------------------------------------------------------- the app: sources and wording
def curated_web(calls):
    """icon.http_get for the curated work: its Wikidata item, creator and facts; nothing on WikiArt."""
    def get(url, params=None):
        calls.append((url, params))
        q = (params or {}).get("query", "")
        if url == icon.WIKIDATA_API and params.get("action") == "wbgetentities":
            i = params["ids"]
            e = entity() if i == QID else {"id": i, "labels": {"en": {"value": "Abraham Manievich"}}}
            return {"entities": {i: e}}
        if url == icon.WIKIDATA_SPARQL:
            if "VALUES ?p" in q:
                return {"results": {"bindings": [{"p": {"value": "http://www.wikidata.org/prop/direct/P571"},
                                                  "v": {"value": "1924-01-01T00:00:00Z"}}]}}
            if f"schema:about wd:{CREATOR}" in q:
                return {"results": {"bindings": [{"n": {"value": "Abraham Manievich"}}]}}
            return {"results": {"bindings": []}}
        if url.startswith(icon.WIKIPEDIA_SUMMARY):
            name = url.rsplit("/", 1)[-1]
            return {"title": name.replace("_", " "), "extract": "Abraham Manievich was a painter.",
                    "content_urls": {"desktop": {"page": f"https://en.wikipedia.org/wiki/{name}"}}}
        raise AssertionError(f"unexpected URL {url}")
    return get


def test_sources_of_a_curated_work_are_its_wikidata_item_not_wikiart():
    art = extra.index_row(ROW)
    calls = []
    src = icon.gather_sources(art, curated_web(calls))
    assert src.qid == QID and not src.failed
    assert [s.kind for s in src.items][0] == "wikidata" and src.items[0].url == f"https://www.wikidata.org/wiki/{QID}"
    assert not any("wikiart" in (s.url or "") or s.kind == "wikiart" for s in src.items)
    assert any("Abraham_Manievich" in (s.url or "") for s in src.items)  # the artist's Wikipedia article
    assert not any('P6002 "' in str(p) for _, p in calls)  # never searched by a WikiArt ID it does not have


def test_curated_qid_only_for_curated_rows():
    assert icon.curated_qid(extra.index_row(ROW)) == QID
    assert icon.curated_qid({"artwork_id": f"Realism/a_{QID}", "source": "wikiart"}) is None
    assert icon.curated_qid({"artwork_id": "Wikidata/a_b", "source": "wikidata"}) is None
    assert icon.curated_qid(None) is None


def test_wording_in_both_languages():
    import i18n
    for lang in ("en", "zh"):
        assert "Wikidata" in i18n.t(lang, "icon_badge_matched_wd")
        assert QID in i18n.t(lang, "icon_wikidata_only", qid=QID)
    assert i18n.t("en", "icon_badge_matched_wd") == "Matched in collection, checked on Wikidata"


# ---------------------------------------------------------------- with the real index and CLIP
def _local_ready():
    try:
        import torch  # noqa: F401
        import inference as inf
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(inf.CLIP_MODEL, "pytorch_model.bin", revision=inf.CLIP_REVISION)
        if not (isinstance(cached, str) and icon.INDEX_FILE.exists()):
            return False
        idx = icon.load_index(icon.INDEX_FILE)
        return any(icon.curated_qid(idx.row(i)) == QID for i in range(len(idx) - 50, len(idx)))
    except Exception:  # noqa: BLE001
        return False


needs_index = pytest.mark.skipif(not _local_ready(), reason="needs torch, the cached CLIP checkpoint and the local "
                                                            "index with the curated works (scripts/add_extra_works.py)")


@needs_index
def test_the_pinterest_copy_matches_the_curated_work_at_095():
    from PIL import Image
    import inference as inf
    eng = inf.load_engine(vision_only=True)
    with Image.open(PIN) as im:
        assert im.size == (474, 566)
        g = inf.encode(eng, im.convert("RGB"))["g"][0].cpu().numpy()
    idx = icon.load_index(icon.INDEX_FILE)
    m = icon.match(idx, g, icon.DEFAULT_THRESHOLD, icon.DEFAULT_MARGIN, k=3)
    assert m["recognised"] and m["score"] >= 0.95 and m["gap"] >= icon.DEFAULT_MARGIN, (m["score"], m["gap"])
    assert icon.curated_qid(m["artwork"]) == QID and m["artwork"]["title"] == "Self-Portrait"


def _score(img_bytes):
    from PIL import Image
    import inference as inf
    eng = inf.load_engine(vision_only=True)
    with Image.open(io.BytesIO(img_bytes)) as im:
        g = inf.encode(eng, im.convert("RGB"))["g"][0].cpu().numpy()
    return icon.match(icon.load_index(icon.INDEX_FILE), g, icon.DEFAULT_THRESHOLD, icon.DEFAULT_MARGIN, k=3)


@needs_index
@pytest.mark.parametrize("width, quality", [(236, 80), (236, 60)])  # 180 px from the pin: 0.943, below (README)
def test_a_smaller_copy_made_from_the_pin_still_matches(width, quality):
    """Copies made from the 474 px pin (not from the file the index averaged): Pinterest's 236 px grid size, also
    with harder JPEG."""
    m = _score(extra.small_copy(PIN.read_bytes(), width, quality))
    assert m["recognised"] and m["score"] >= 0.95 and icon.curated_qid(m["artwork"]) == QID, (m["score"], m["gap"])


@needs_index
@pytest.mark.skipif(not USER_PIN.exists(), reason=f"{USER_PIN.name} (the viewer's own Pinterest copy) is not there")
def test_the_viewers_own_pinterest_copy_matches():
    m = _score(USER_PIN.read_bytes())
    assert m["recognised"] and m["score"] >= 0.95 and icon.curated_qid(m["artwork"]) == QID, (m["score"], m["gap"])


@pytest.fixture
def fresh_resources():
    """This app runs in full mode on the GPU: its cached engine and index must not reach later tests (cloud_live
    expects its own CPU engine), so Streamlit's resource cache is cleared before and after."""
    import streamlit as st
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@needs_index
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_an_upload_of_the_pinterest_copy_says_checked_on_wikidata(monkeypatch, fresh_resources, lang):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    import i18n
    monkeypatch.setenv("APP_MODE", "full"); monkeypatch.setenv("ICON_INDEX", "local")
    monkeypatch.setenv("ICON_SOURCES", "on"); monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(icon, "http_get", curated_web([]))
    st.cache_data.clear()
    icon._SOURCES.clear()
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=900); at.run()
    if lang != "en":
        at.radio(key="lang").set_value(lang).run()
    at.file_uploader(key="upload").set_value(("pin.jpg", PIN.read_bytes(), "image/jpeg")).run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    l2 = next(m.value for m in at.markdown if '<div class="af-summary">' in m.value)
    card = re.search(r'<div class="af-summary">.*?</div>', l2, re.S).group(0)
    assert escape(i18n.t(lang, "icon_badge_matched_wd")) in card and "Abraham Manievich" in card
    assert f"https://www.wikidata.org/wiki/{QID}" in l2  # cited: the Wikidata item
    assert "wikiart.org" not in l2  # no WikiArt page is made up for a work that is not there
    html = " ".join(m.value for m in at.markdown)
    assert escape(i18n.t(lang, "icon_wikidata_only", qid=QID)) in html
