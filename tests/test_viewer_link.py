"""An upload the index does not identify (e.g. Abraham Manievich's charcoal self-portrait, 1924):
- the index's most similar works are "Visually similar works (not this artwork)", never sources;
- "Know the artwork? Paste its WikiArt or Wikipedia link": only wikiart.org / wikipedia.org / wikidata.org, read for
  title, artist and date, marked "Identified from your link", then the normal cited Level 2/3 with that page as a
  source;
- an AI answer that only repeats a person named in a similar work's title ("Artist Abraham Manievitch", a portrait
  by David Burliuk) is not used unless Wikidata records the work.
All web and model requests are faked.

  artfae_demo/.venv/bin/python -m pytest tests/test_viewer_link.py -v
"""
import re
import sys
from html import escape
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tests"))
import i18n  # noqa: E402
import iconography as icon  # noqa: E402
from test_ai_identification import (badge, how_of, id_json, level2, needs_clip, unmatched,  # noqa: E402,F401
                                    upload_app)
from test_iconography import claude, html_of, no_real_network, prompt_of  # noqa: E402,F401

LANGS = ["en", "zh"]
BURLIUK = {"artwork_id": "Realism/david-burliuk_artist-abraham-manievitch-1925", "artist": "David Burliuk",
           "title": "Artist Abraham Manievitch", "year": "1925", "style": "Realism"}
WIFE = {"artwork_id": "Expressionism/abraham-manievich_portrait-of-the-artist-s-wife-1929",
        "artist": "Abraham Manievich", "title": "Portrait of the Artist S Wife", "year": "1929", "style": "Expressionism"}
AUTUMN = {"artwork_id": "Post_Impressionism/abraham-manievich_autumn", "artist": "Abraham Manievich",
          "title": "Autumn", "year": "", "style": "Post-Impressionism"}
NEAR = [BURLIUK, WIFE, AUTUMN]
SELF = "https://www.wikiart.org/en/abraham-manievich/self-portrait-1924"
SELF_HTML = "<html><head><title>Self-Portrait, 1924 - Abraham Manievich - WikiArt.org</title></head></html>"


def manievich(*scores):
    return unmatched(*scores, rows=NEAR)


def wiki_get(calls, inner=None, artwork=True):
    """icon.http_get for a Wikipedia / Wikidata link: the summary API and wbgetentities (artwork Q1001 by Q1002)."""
    def get(url, params=None):
        params = params or {}
        calls.append((url, dict(params)))
        if "/api/rest_v1/page/summary/" in url:
            return {"title": "Self-Portrait (Manievich)", "extract": "A 1924 charcoal self-portrait by Abraham "
                    "Manievich.", "wikibase_item": "Q1001" if artwork else "Q1002"}
        if url == icon.WIKIDATA_API and params.get("action") == "wbgetentities":
            q = params["ids"]
            if q == "Q1001":
                return {"entities": {q: {"labels": {"en": {"value": "Self-Portrait"}}, "claims": {
                    "P170": [{"mainsnak": {"datavalue": {"value": {"id": "Q1002"}}}}],
                    "P571": [{"mainsnak": {"datavalue": {"value": {"time": "+1924-00-00T00:00:00Z"}}}}]}}}}
            return {"entities": {q: {"labels": {"en": {"value": "Abraham Manievich"}}, "claims": {}}}}
        if inner is not None:
            return inner(url, params)
        return {"results": {"bindings": []}, "search": []}
    return get


# ================================================================ 1. the similar works are not sources
@pytest.mark.parametrize("lang,want", [("en", "Visually similar works (not this artwork):"),
                                       ("zh", "外觀相似的作品（並非此作品）：")])
def test_similar_works_heading(lang, want):
    assert i18n.t(lang, "icon_sum_similar") == want


@pytest.mark.parametrize("lang", LANGS)
def test_about_text_no_longer_says_similar_works_are_looked_up(lang):
    text = i18n.t(lang, "about_panofsky")
    assert "for the most similar WikiArt works" not in text and "若未辨識出，則為最相似" not in text
    assert ("never as sources" in text) if lang == "en" else ("絕不作為來源" in text)


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_unidentified_lists_the_similar_works_only_as_visually_similar(upload_app, claude, lang):
    claude.id_text = id_json(0, "", "", "", "low", "A charcoal portrait of a man; I do not recognise it.")
    at, calls = upload_app(manievich(0.754, 0.74, 0.73), lang)
    html, how = level2(at), how_of(at, lang)
    assert escape(i18n.t(lang, "icon_sum_similar")) in how and "Artist Abraham Manievitch" in how
    assert "Manievi" not in html and 'class="af-srclist"' not in html  # nothing named, no source list in Level 2
    assert badge(lang, "none") in html
    assert len(claude.requests) == 1  # the identification only: no analysis of an unidentified image
    assert not any("wikiart.org/en/" in u for u, _ in calls)  # the similar works' pages are not looked up


# ================================================================ 3. no guessing from a similar work's title
def test_named_in_titles_catches_a_name_taken_from_a_portrait_title():
    assert icon.named_in_titles("Abraham Manievich", NEAR)       # "Artist Abraham Manievitch" by David Burliuk
    assert icon.named_in_titles("Abraham A. Manievich", NEAR)
    assert not icon.named_in_titles("David Burliuk", NEAR)       # the portrait's own artist
    assert not icon.named_in_titles("Michelangelo", NEAR)
    assert not icon.named_in_titles("Abraham Manievich", [WIFE, AUTUMN])  # titles that name nobody


def test_identification_prompt_says_a_title_naming_a_person_is_not_evidence():
    assert "not evidence that this image shows that person or is by them" in icon.ID_SYSTEM


def test_parse_marks_an_answer_that_repeats_a_title():
    cands = [{**c, "score": s} for c, s in zip(NEAR, (0.84, 0.82, 0.81))]
    out = icon._parse_ident(id_json(0, "Abraham Manievich", "Self-Portrait", "1924", "high"), cands)
    assert out.via == "ai" and out.art["from_title"] is True
    out = icon._parse_ident(id_json(0, "Abraham Manievich", "Self-Portrait", "1924", "low"), cands)
    assert out.art is None  # low confidence: never used


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_a_title_guess_not_in_wikidata_is_not_used(upload_app, claude, lang):
    claude.id_text = id_json(0, "Abraham Manievich", "Self-Portrait", "1924", "high", "Looks like the man named.")
    at, _ = upload_app(manievich(0.84, 0.82, 0.81), lang)  # adam_web: Wikidata finds no such work
    html, how = level2(at), how_of(at, lang)
    assert badge(lang, "none") in html and "Manievich" not in html and "Self-Portrait" not in html
    assert escape(i18n.t(lang, "icon_ai_id_title_guess", model=icon.CLAUDE_MODEL)) in how
    assert "Artist Abraham Manievitch" in how  # still in the similar-works list
    assert len(claude.requests) == 1


# ================================================================ 2. the viewer's link
@pytest.mark.parametrize("url,kind", [
    ("https://www.wikiart.org/en/abraham-manievich/self-portrait-1924", "wikiart"),
    ("http://wikiart.org/en/a/b", "wikiart"),
    ("https://zh.wikipedia.org/wiki/%E8%87%AA%E7%94%BB%E5%83%8F", "wikipedia"),
    ("https://en.m.wikipedia.org/wiki/The_Starry_Night", "wikipedia"),
    ("https://www.wikidata.org/wiki/Q45585", "wikidata"),
    ("https://evil.example/?u=wikiart.org", ""),
    ("https://wikiart.org.evil.example/en/a/b", ""),
    ("https://notwikipedia.org/wiki/X", ""),
    ("https://user:pw@www.wikiart.org/en/a/b", ""),
    ("https://www.wikiart.org:8443/en/a/b", ""),
    ("ftp://www.wikiart.org/en/a/b", ""),
    ("javascript:alert(1)//wikiart.org", ""),
    ("www.wikiart.org/en/a/b", ""),
    ("", ""),
])
def test_only_the_three_sites_are_accepted(url, kind):
    assert icon.link_kind(url) == kind


def test_a_refused_link_is_never_fetched(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("fetched")
    monkeypatch.setattr(icon, "http_get", boom)
    monkeypatch.setattr(icon, "http_get_text", boom)
    assert icon.resolve_link("https://evil.example/painting").error == "domain"
    assert icon.resolve_link("https://www.wikiart.org/en/abraham-manievich").error == "not_artwork"  # artist page


def test_wikiart_link_reads_the_page_title_from_a_url_built_here():
    seen = []
    res = icon.resolve_link(SELF + "?utm=x#top", get=lambda *a, **k: {},
                            get_text=lambda u: seen.append(u) or SELF_HTML)
    assert seen == [SELF]  # the request URL is rebuilt from the slugs, not the pasted string
    a = res.art
    assert (a["artist"], a["title"], a["year"]) == ("Abraham Manievich", "Self-Portrait", "1924")
    assert a["identified_by"] == "link" and a["found_url"] == SELF and "artwork_id" not in a


def test_wikiart_link_to_an_indexed_work_uses_the_index_row_and_the_page_names():
    class Ix:
        def artwork_ids(self):
            return [WIFE["artwork_id"]]

        def row(self, i, score=None):
            return {**WIFE, "score": score}
    url = "https://www.wikiart.org/en/abraham-manievich/portrait-of-the-artist-s-wife-1929"
    html = "<title>Portrait of the Artist`s Wife, 1929 - Abraham Manievich - WikiArt.org</title>"
    a = icon.resolve_link(url, Ix(), get=lambda *a, **k: {}, get_text=lambda u: html).art
    assert a["artwork_id"] == WIFE["artwork_id"] and a["title"] == "Portrait of the Artist`s Wife" and a["verified"]


def test_wikiart_page_unreachable_falls_back_to_the_link_itself():
    def down(u):
        raise ConnectionError("offline")
    a = icon.resolve_link(SELF, get=lambda *a, **k: {}, get_text=down).art
    assert (a["artist"], a["title"], a["year"]) == ("Abraham Manievich", "Self Portrait", "1924")


def test_wikipedia_link_reads_its_wikidata_item():
    calls = []
    a = icon.resolve_link("https://en.wikipedia.org/wiki/Self-Portrait_(Manievich)", get=wiki_get(calls)).art
    assert (a["artist"], a["title"], a["year"], a["link_qid"]) == ("Abraham Manievich", "Self-Portrait", "1924", "Q1001")
    assert a["found_kind"] == "wikipedia" and "charcoal" in a["page_text"]
    assert calls[0][0] == "https://en.wikipedia.org/api/rest_v1/page/summary/Self-Portrait_%28Manievich%29"


def test_wikipedia_page_about_an_artist_is_not_an_artwork():
    res = icon.resolve_link("https://en.wikipedia.org/wiki/Abraham_Manievich", get=wiki_get([], artwork=False))
    assert res.art is None and res.error == "not_artwork"


def test_wikidata_link_and_a_failed_lookup():
    a = icon.resolve_link("https://www.wikidata.org/wiki/Q1001", get=wiki_get([])).art
    assert a["title"] == "Self-Portrait" and a["found_url"] == "https://www.wikidata.org/wiki/Q1001"

    def down(*a, **k):
        raise ConnectionError("offline")
    assert icon.resolve_link("https://www.wikidata.org/wiki/Q1001", get=down).error == "fetch"


def test_the_linked_page_is_a_cited_source_and_its_qid_is_used_directly():
    calls = []
    a = icon.resolve_link("https://en.wikipedia.org/wiki/Self-Portrait_(Manievich)", get=wiki_get(calls)).art
    out = icon.gather_sources(a, wiki_get(calls))
    page = [s for s in out.items if s.url == a["found_url"]]
    assert len(page) == 1 and "The viewer gave this page as the artwork's own page" in page[0].text
    assert "charcoal" in page[0].text and out.qid == "Q1001"
    assert not any(p.get("action") == "wbsearchentities" for _, p in calls)  # no title search: the link named it


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_app_link_with_the_ai_gives_the_normal_cited_levels(upload_app, claude, monkeypatch, lang):
    monkeypatch.setattr(icon, "http_get_text", lambda u: SELF_HTML)
    at, _ = upload_app(manievich(0.754, 0.74, 0.73), lang)
    assert len(claude.requests) == 1  # the identification: nothing found
    box = [t for t in at.text_input if t.key.startswith("icon_link_")]
    assert len(box) == 1 and box[0].label == i18n.t(lang, "icon_link_label")
    box[0].input(SELF).run()
    assert not at.exception, at.exception
    html, how = level2(at), how_of(at, lang)
    assert badge(lang, "link") in html and "Self-Portrait" in html and "Abraham Manievich" in html
    assert '<ol class="af-srclist">' in html and re.search(r"<sup><a [^>]+>\d+</a>", html)
    assert escape(i18n.t(lang, "icon_link_id", who="Abraham Manievich — Self-Portrait (1924)")) in how or \
        "Self-Portrait" in how
    assert len(claude.requests) == 2  # no second identification: the analysis only
    p = prompt_of(claude.requests[-1])
    assert "The viewer gave this page as the artwork's own page: " + SELF in p and icon.ID_NOTE["link"] in p
    assert at.text_area[0].label == i18n.t(lang, "icon_l3_box")  # Level 3 as usual


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_app_link_without_the_ai_still_names_the_work(upload_app, claude, monkeypatch, lang):
    monkeypatch.setattr(icon, "http_get_text", lambda u: SELF_HTML)
    at, _ = upload_app(manievich(0.754, 0.74, 0.73), lang, opt_in=False)
    [t for t in at.text_input if t.key.startswith("icon_link_")][0].input(SELF).run()
    html = level2(at)
    assert badge(lang, "link") in html and "Self-Portrait" in html
    srcs = html.split('<ol class="af-srclist">')[1]
    assert f'href="{SELF}"' in srcs  # the linked page, in the numbered source list
    assert claude.requests == []  # nothing goes to Anthropic without the tickbox


@needs_clip
@pytest.mark.parametrize("url,err", [("https://example.com/self-portrait", "domain"),
                                     ("https://www.wikiart.org/en/abraham-manievich", "not_artwork")])
@pytest.mark.parametrize("lang", LANGS)
def test_app_refuses_other_sites_and_artist_pages(upload_app, claude, monkeypatch, lang, url, err):
    def boom(u):
        raise AssertionError("fetched")
    monkeypatch.setattr(icon, "http_get_text", boom)
    at, _ = upload_app(manievich(0.754, 0.74, 0.73), lang, opt_in=False)
    [t for t in at.text_input if t.key.startswith("icon_link_")][0].input(url).run()
    assert escape(i18n.t(lang, f"icon_link_err_{err}")) in html_of(at)
    assert badge(lang, "none") in level2(at)


@needs_clip
def test_app_link_field_is_not_offered_for_a_confirmed_match(upload_app, claude):
    from test_iconography import ART
    ident = {**unmatched(0.97, 0.80), "recognised": True, "artwork": {**ART, "score": 0.97}, "reason": None}
    at, _ = upload_app(ident, opt_in=False)
    assert not [t for t in at.text_input if t.key.startswith("icon_link_")]


# ================================================================ 4. the reverse image search, once a key is set
COMMONS = "https://commons.wikimedia.org/wiki/File:Abraham_Manievich._Self-Portrait.jpg"
COMMONS_FILE = "https://upload.wikimedia.org/wikipedia/commons/8/89/Abraham_Manievich._Self-Portrait.jpg"


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_vision_hit_on_commons_is_offered_and_named(upload_app, claude, lang):
    """What Google Vision returns for this image: its Wikimedia Commons file page (checked by hand, 2026-12-18:
    the file is "Abraham Manievich. Self-Portrait.jpg", 1924, public domain). The model confirms the page."""
    from test_reverse_search import vision, wd
    claude.id_text = id_json(1, "Abraham Manievich", "Self-Portrait", "1924", "high", "Signed A. Manievich 1924.")
    calls = []
    at, _ = upload_app(manievich(0.754, 0.74, 0.73), lang, vision=vision(wd(
        (COMMONS, "File:Abraham Manievich. Self-Portrait.jpg - Wikimedia Commons", True, [COMMONS_FILE])), calls=calls))
    assert len(calls) == 1  # one reverse search
    idp = prompt_of(claude.requests[0])
    assert COMMONS in idp and "Burliuk" not in idp  # the hit; the index works (0.754) are below CANDIDATE_MIN
    html = level2(at)
    assert "Self-Portrait" in html and "Abraham Manievich" in html
    assert badge(lang, "ai_unverified") in html  # Wikidata records no such work (adam_web): not verified


def test_an_initial_does_not_end_a_sentence():
    """"Abraham A. Manievich" stays one cited sentence (it was split at "A.", leaving half of it grey)."""
    segs = icon.parse_cited("The sitter is Abraham A. Manievich, an American artist [1]. Made c. 1924 for St. Paul "
                            "[2]. It is a portrait. So the sources say [1].", 3)
    assert [(s.text.strip(), s.cites) for s in segs] == [
        ("The sitter is Abraham A. Manievich, an American artist.", [0]), ("Made c. 1924 for St. Paul.", [1]),
        ("It is a portrait.", []), ("So the sources say.", [0])]
