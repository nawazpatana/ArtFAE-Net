"""The extended artwork index (scripts/build_wikiart_full_index.py): ArtEmis works carry their viewer votes, WikiArt-
only works none; an upload the index identifies as an ArtEmis work gets the "Real viewers chose" line, a WikiArt-only
work does not. Also: Chinese answers that name a document by its number ("文件1將…") show only the small number.
All web and model requests are faked.

  artfae_demo/.venv/bin/python -m pytest tests/test_extended_index.py -v
"""
import re
import sys
from html import escape
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tests"))
import i18n  # noqa: E402
import iconography as icon  # noqa: E402
from test_ai_identification import how_of, level2, needs_clip, unmatched, upload_app  # noqa: E402,F401
from test_iconography import ART, claude, html_of, no_real_network  # noqa: E402,F401

LANGS = ["en", "zh"]
ARTEMIS_ROW = {**ART, "url": "https://www.wikiart.org/en/amedeo-modigliani/portrait-of-paul-alexandre-1909",
               "source": "artemis", "viewer_top": "contentment", "viewer_share": "0.600", "n_votes": "5"}
WIKIART_ROW = {**ART, "artwork_id": "Expressionism/someone_new-work-2019", "artist": "Someone", "title": "New Work",
               "year": "2019", "url": "https://www.wikiart.org/en/someone/new-work-2019", "source": "wikiart",
               "viewer_top": "", "viewer_share": "", "n_votes": ""}


def matched(row, score=0.97):
    return {**unmatched(score, 0.80), "recognised": True, "artwork": {**row, "score": score}, "reason": None}


# ================================================================ the file
def test_full_fields_round_trip(tmp_path):
    assert icon.FULL_FIELDS[:len(icon.CLOUD_FIELDS)] == icon.CLOUD_FIELDS
    assert icon.FULL_FIELDS[len(icon.CLOUD_FIELDS):] == ("source", "viewer_top", "viewer_share", "n_votes")
    E = np.eye(2, 768, dtype=np.float32)
    f = tmp_path / "ix.npz"
    icon.save_index(f, E, [ARTEMIS_ROW, WIKIART_ROW], "clip@rev", fields=icon.FULL_FIELDS)
    idx = icon.load_index(f)
    assert idx.fields == icon.FULL_FIELDS and idx.embeddings.dtype == np.float16
    assert idx.row(0)["source"] == "artemis" and idx.row(0)["viewer_top"] == "contentment"
    assert idx.row(1)["source"] == "wikiart" and idx.row(1)["n_votes"] == ""


def test_build_helpers(tmp_path):
    if not (ROOT / "scripts" / "build_wikiart_full_index.py").exists():
        pytest.skip("build script is not in the app bundle")
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_wikiart_full_index as b
    assert b.slug("Portrait of the Artist`s Wife") == "portrait-of-the-artist-s-wife"
    assert b.slug("Sistine Chapel Ceiling: Creation of Adam") == "sistine-chapel-ceiling-creation-of-adam"
    assert b.work_key("abraham-manievich", "portrait-of-the-artist-s-wife-1929") == \
        "abraham-manievich_portrait-of-the-artist-s-wife"
    assert b.work_key("x", "untitled(1)") == b.work_key("x", "untitled") == "x_untitled"
    csv = tmp_path / "artemis.csv"
    csv.write_text("art_style,painting,emotion,utterance,repetition\n"
                   + "".join(f"Realism,a_b,{e},u,5\n" for e in ["something else"] * 3 + ["awe", "fear"]))
    v = b.artemis_votes(csv)
    assert v == {"Realism/a_b": ("something_else", "0.600", "5")}
    row = b.with_votes(b.local_row("Realism/a_b", {}, {}), v)
    assert row["source"] == "artemis" and row["url"] == "https://www.wikiart.org/en/a/b"
    assert b.with_votes({"artwork_id": "Realism/c_d"}, v)["source"] == "wikiart"


# ================================================================ viewer votes for uploads
@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_upload_matched_to_an_artemis_work_names_the_viewers(upload_app, claude, lang):
    at, _ = upload_app(matched(ARTEMIS_ROW), lang, opt_in=False)
    lines = [m.value for m in at.markdown if 'class="af-vsline"' in m.value]
    assert len(lines) == 1
    want = i18n.t(lang, "viewers_vs_model", viewers=i18n.emotion(lang, "contentment"), vpct="60%", model="@",
                  mpct="@")
    assert re.search(re.escape(escape(want)).replace("@", ".+?"), lines[0]), lines[0]
    assert escape(i18n.t(lang, "icon_in_artemis", n="5")) in how_of(at, lang)


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_upload_matched_to_a_wikiart_only_work_has_no_viewers_line(upload_app, claude, lang):
    at, _ = upload_app(matched(WIKIART_ROW), lang, opt_in=False)
    assert not [m for m in at.markdown if 'class="af-vsline"' in m.value]
    assert escape(i18n.t(lang, "icon_wikiart_only")) in how_of(at, lang)


@needs_clip
def test_old_index_rows_without_votes_have_no_line(upload_app, claude):
    at, _ = upload_app(matched(ART), opt_in=False)  # the 49k index: no "source" field
    assert not [m for m in at.markdown if 'class="af-vsline"' in m.value]
    how = how_of(at)
    assert escape(i18n.t("en", "icon_wikiart_only")) not in how and "ArtEmis:" not in how


@needs_clip
def test_ai_identifications_never_get_viewer_votes(upload_app, claude):
    from test_ai_identification import id_json
    claude.id_text = id_json(1, ART["artist"], ART["title"], "1909", "high")
    at, _ = upload_app(unmatched(0.84, 0.81, rows=[ARTEMIS_ROW, WIKIART_ROW, ART]))  # a candidate, not a match
    assert not [m for m in at.markdown if 'class="af-vsline"' in m.value]


def test_match_wording_has_the_index_size_not_a_fixed_number():
    for lang in LANGS:
        text = i18n.t(lang, "icon_match_x", t="0.95", m="0.02", n="123,456")
        assert "123,456" in text and "49,000" not in text
        assert "49,000" not in i18n.t(lang, "about_panofsky")


# ================================================================ 文件1 -> the small number only
@pytest.mark.parametrize("text,want", [
    ("文件1將此作品標示為自畫像，完成年份為1924年。", [("文件將此作品標示為自畫像，完成年份為1924年。", [0])]),
    ("文件2指出這位藝術家是美國表現主義畫家[2]。", [("文件指出這位藝術家是美國表現主義畫家。", [1])]),
    ("根據文件[2]，此畫收藏於博物館。", [("根據文件，此畫收藏於博物館。", [1])]),
    ("來源1與2都未說明委託人。", [("來源都未說明委託人。", [0, 1])]),
    ("第1份文件記載此事。文件3顯示年代為1924年", [("第1份文件記載此事。", []), ("文件顯示年代為1924年", [2])]),
    ("文件並未說明此事[1]。", [("文件並未說明此事。", [0])]),  # no number: untouched
])
def test_zh_document_numbers_become_citations(text, want):
    segs = icon.split_levels(text, 3)[0]
    assert [(s.text.strip(), s.cites) for s in segs] == want
    assert not re.search(r"(文件|來源)\s*\[?\d", "".join(s.text for s in segs))


def test_zh_prompt_forbids_numbered_documents_and_old_answers_are_not_reused():
    note = icon.LANG_NOTE["zh"]
    assert "[1], [2]" in note and "文件1" in note
    assert icon.PROMPT_VERSION == "2026-12-18.2"


@needs_clip
def test_app_zh_answer_shows_no_numbered_document(upload_app, claude):
    claude.text = (icon.L2 + "\n文件1將此作品標示為肖像，完成於1909年。畫中男子穿著深色外套[image]。\n"
                   + icon.L3 + "\n文件2記載畫家為義大利人。")
    at, _ = upload_app(matched(ARTEMIS_ROW), "zh")
    html = level2(at)
    assert "文件1" not in html and "文件將此作品標示為肖像" in html
    assert re.search(r"完成於1909年。<sup><a [^>]+>\d</a></sup>", html), html
    l3 = next(m.value for m in at.markdown if escape(i18n.t("zh", "icon_l3_h")) in m.value)
    assert "文件2" not in l3 and "<sup>" in l3


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_an_identified_work_is_not_in_its_own_similar_works_list(upload_app, claude, lang):
    ident = {**matched(ARTEMIS_ROW), "neighbours": [{**ARTEMIS_ROW, "score": 0.97}, {**WIKIART_ROW, "score": 0.80}]}
    at, _ = upload_app(ident, lang, opt_in=False)
    how = how_of(at, lang)
    similar = how.split(escape(i18n.t(lang, "icon_sum_similar")))[1]
    assert "Portrait of Paul Alexandre" not in similar and "New Work" in similar


# --- Wikidata for WikiArt titles: "Sistine Chapel Ceiling Creation of Adam" is "The Creation of Adam" (Q500242) -----

ADAM_ROW = {"artwork_id": "High_Renaissance/michelangelo_sistine-chapel-ceiling-creation-of-adam-1510",
            "artist": "Michelangelo", "title": "Sistine Chapel Ceiling Creation of Adam", "year": "1510",
            "style": "High Renaissance", "score": None, "source": "artemis"}
E = "http://www.wikidata.org/entity/"


def wd_web(calls, label_hits=("Q500242", "Q3696830"), fulltext_hits=(), works=None):
    """Wikidata only: no WikiArt ID link (P6002), the label search (exact cleaned title only), the full-text search,
    the creator + label check. works: QID -> (creator QID, creator name, English label, inception year)."""
    works = works or {"Q500242": ("Q5592", "Michelangelo", "The Creation of Adam", "1512"),
                      "Q3696830": ("Q1", "Jacopo della Quercia", "Creation of Adam", "1425"),
                      "Q102218999": ("Q5577", "Salvador Dalí", "The Creation of Adam", "1964")}

    def get(url, params=None):
        params = params or {}
        if url == icon.WIKIDATA_API:
            calls.append(("api", params.get("action"), params.get("search") or params.get("srsearch")))
            if params.get("action") == "wbsearchentities":
                return {"search": [{"id": q} for q in label_hits] if params["search"] == "Creation of Adam" else []}
            assert "haswbstatement:P170" in params["srsearch"] and "Michelangelo" in params["srsearch"]
            return {"query": {"search": [{"title": q} for q in fulltext_hits]}}
        q = params.get("query", "")
        calls.append(("sparql", q))
        if "VALUES ?i" in q and "wdt:P170 ?c" in q:
            ids = re.findall(r"wd:(Q\d+)", q)
            return {"results": {"bindings": [
                {"i": {"value": E + i}, "c": {"value": E + works[i][0]}, "cl": {"value": works[i][1]},
                 "il": {"value": works[i][2]}, "y": {"value": works[i][3]}} for i in ids if i in works]}}
        if "VALUES ?p" in q:  # the work's facts
            return {"results": {"bindings": [{"p": {"value": "http://www.wikidata.org/prop/direct/P571"},
                                              "v": {"value": "1512-01-01T00:00:00Z"}}]}}
        return {"results": {"bindings": []}}  # P6002 lookups: nothing
    return get


@pytest.mark.parametrize("title, clean", [
    ("Sistine Chapel Ceiling Creation of Adam", "Creation of Adam"),
    ("Sistine Chapel Ceiling: Creation of Adam, 1510", "Creation of Adam"),
    ("Sistine Chapel Ceiling the Flood 1512", "the Flood"),
    ("Brancacci Chapel - Tribute Money", "Tribute Money"),
    ("Christ's Arrest, c. 1538", "Christ's Arrest"),
    ("Self-Portrait (2)", "Self Portrait"),
    ("Sistine Chapel Ceiling", "Sistine Chapel Ceiling"),        # nothing after the place: kept
    ("Interior of a Church at Night", "Interior of a Church at Night"),  # not a place prefix
])
def test_clean_title(title, clean):
    assert icon.clean_title(title) == clean


def test_wikiart_title_is_found_by_its_cleaned_title_and_creator():
    calls = []
    assert icon.wikidata_search(ADAM_ROW, wd_web(calls), strict=True) == ("Q500242", "Q5592")  # not della Quercia
    assert ("api", "wbsearchentities", "Creation of Adam") in calls  # the place prefix and the date are not searched


def test_full_text_search_with_the_artist_finds_it_when_the_label_search_does_not():
    calls = []
    got = icon.wikidata_search(ADAM_ROW, wd_web(calls, label_hits=(), fulltext_hits=("Q102218999", "Q500242")),
                               strict=True)
    assert got == ("Q500242", "Q5592")  # the Dalí has the same title but another creator
    assert ("api", "query", "Creation of Adam Michelangelo haswbstatement:P170") in calls


def test_a_full_text_hit_needs_the_titles_words():
    works = {"Q7": ("Q5592", "Michelangelo", "David", "1504")}  # same artist, another work
    get = wd_web([], label_hits=(), fulltext_hits=("Q7",), works=works)
    assert icon.wikidata_search(ADAM_ROW, get) == (None, None)
    assert icon.wikidata_search(ADAM_ROW, get, strict=True) == (None, None)


def test_strict_refuses_an_ambiguous_title():
    works = {"Q8": ("Q5592", "Michelangelo", "Creation of Adam", ""), "Q9": ("Q5592", "Michelangelo", "Creation of Adam", "")}
    get = wd_web([], label_hits=("Q8", "Q9"), works=works)
    assert icon.wikidata_search({**ADAM_ROW, "year": ""}, get, strict=True) == (None, None)
    assert icon.wikidata_search({**ADAM_ROW, "year": ""}, get)[0] == "Q8"  # an AI-named work: the best label match


def test_sources_for_the_index_row_fall_back_to_the_cleaned_title():
    src = icon.gather_sources(ADAM_ROW, wd_web([]))
    assert src.qid == "Q500242" and "Wikidata" not in src.failed
    assert src.items[0].kind == "wikiart"


def test_no_fallback_search_when_wikidata_is_unreachable():
    calls = []

    def down(url, params=None):
        calls.append(url)
        raise ConnectionError("offline")
    src = icon.gather_sources(ADAM_ROW, down)
    assert src.qid is None and "Wikidata" in src.failed
    assert icon.WIKIDATA_API not in calls


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_app_adam_candidate_is_checked_on_wikidata(upload_app, claude, lang):
    """The Adam crop (0.929 in the extended index, a candidate): confirmed by the model, then Wikidata Q500242."""
    from test_ai_identification import badge, id_json
    claude.id_text = id_json(1, "Michelangelo", "The Creation of Adam", "1512", "high", "God reaching to Adam.")
    at, _ = upload_app(unmatched(0.929, 0.84, rows=[ADAM_ROW, ART, {**ART, "artwork_id": "x/y"}]), lang,
                       wrap=lambda get: wd_web([]))
    html, how = level2(at), how_of(at, lang)
    assert badge(lang, "ai_checked") in html and badge(lang, "ai_unverified") not in html
    assert "https://www.wikidata.org/wiki/Q500242" in html + how
