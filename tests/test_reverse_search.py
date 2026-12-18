"""Reverse image search before the identification request (app/iconography.py: vision_key, web_detection,
web_candidates, wikiart_parts, reverse_search, found_page_source; the app's icon_ai and identification line).
Google Cloud Vision WEB_DETECTION runs only after the viewer's opt-in, only when the index did not confirm the
image, and only with GOOGLE_VISION_API_KEY; a missing key or a failed request is skipped quietly. Every request is
faked (icon.http_post_json, icon.http_get, the Anthropic client); tests/conftest.py refuses a real Anthropic client
and test_iconography.no_real_network any real HTTP request.

  artfae_demo/.venv/bin/python -m pytest tests/test_reverse_search.py -v
"""
import json
import logging
import sys
from html import escape
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tests"))
import i18n  # noqa: E402
import iconography as icon  # noqa: E402
import ui  # noqa: E402
from test_ai_identification import (ADAM, adam_web, badge, how_of, id_json, image, level2, needs_clip,  # noqa: E402,F401
                                    unmatched, upload_app)
from test_iconography import ART, CLAUDE, FakeAnthropic, claude, no_real_network, prompt_of, tiny_index  # noqa: E402,F401

SCHIELE_PAGE = "https://www.wikiart.org/en/egon-schiele/self-portrait-1910"
SCHIELE_FILE = "https://uploads4.wikiart.org/images/egon-schiele/self-portrait-1910.jpg!Large.jpg"
PIN = "https://www.pinterest.com/pin/123/"
MET = "https://www.metmuseum.org/art/collection/search/436532"


def wd(*pages, full=()):
    """A webDetection answer: pages as (url, pageTitle, full match?, [image URLs])."""
    return {"pagesWithMatchingImages": [
        {"url": u, "pageTitle": t, ("fullMatchingImages" if f else "partialMatchingImages"): [{"url": i} for i in imgs]}
        for u, t, f, imgs in pages], "fullMatchingImages": [{"url": u} for u in full]}


def vision(answer=None, status=200, raises=None, calls=None):
    """A fake icon.http_post_json: records (url, body, headers) and answers with this webDetection (or an error)."""
    def post(url, body, headers, timeout):
        if calls is not None:
            calls.append((url, body, headers))
        if raises:
            raise raises
        if status != 200:
            return status, {"error": {"code": status, "status": "PERMISSION_DENIED", "message": "denied"}}
        return 200, {"responses": [{"webDetection": answer or {}}]}
    return post


SCHIELE_HIT = wd((PIN, "Pinterest", True, [SCHIELE_FILE]),
                 (SCHIELE_PAGE, "<b>Self-Portrait</b>, 1910 - Egon Schiele - WikiArt.org", False, [SCHIELE_FILE]))


# ================================================================ the request
def test_key_from_secrets_then_environment(monkeypatch):
    assert icon.vision_key({"GOOGLE_VISION_API_KEY": " s "}) == "s"
    monkeypatch.setenv("GOOGLE_VISION_API_KEY", "e")
    assert icon.vision_key({}) == "e" and icon.vision_key(None) == "e"
    monkeypatch.setenv("GOOGLE_VISION_API_KEY", "")
    assert icon.vision_key({"GOOGLE_VISION_API_KEY": ""}) is None


def test_request_sends_the_key_in_a_header_never_in_the_url():
    calls = []
    web, err = icon.web_detection(b"jpeg-bytes", "secret-key", vision(SCHIELE_HIT, calls=calls))
    assert err == "" and web == SCHIELE_HIT
    url, body, headers = calls[0]
    assert url == icon.VISION_URL and "secret-key" not in url and headers == {"x-goog-api-key": "secret-key"}
    req = body["requests"][0]
    assert req["features"] == [{"type": "WEB_DETECTION", "maxResults": icon.VISION_MAX_RESULTS}]
    assert req["image"]["content"] == "anBlZy1ieXRlcw=="  # base64 of the JPEG sent


@pytest.mark.parametrize("post,reason", [
    (vision(status=403), "HTTP 403 PERMISSION_DENIED"),
    (vision(raises=ConnectionError("https://vision.googleapis.com/?key=secret-key")), "ConnectionError"),
    (lambda *a: (200, {"responses": [{"error": {"code": 3, "status": "INVALID_ARGUMENT"}}]}), "HTTP 200 INVALID_ARGUMENT"),
])
def test_api_errors_give_a_short_reason_without_the_key(post, reason):
    web, err = icon.web_detection(b"x", "secret-key", post)
    assert web is None and err == reason and "secret-key" not in err


def test_reverse_search_without_key_makes_no_request():
    calls = []
    assert icon.reverse_search(image(), None, post=vision(SCHIELE_HIT, calls=calls)) is None
    assert icon.reverse_search(image(), "", post=vision(SCHIELE_HIT, calls=calls)) is None and calls == []


def test_reverse_search_is_cached_but_failures_are_not(caplog):
    calls = []
    caplog.set_level(logging.INFO, "artfae.iconography")
    assert icon.reverse_search(image(), "secret-key", "s1", vision(status=403, calls=calls)) is None
    assert icon.reverse_search(image(), "secret-key", "s1", vision(SCHIELE_HIT, calls=calls)) == SCHIELE_HIT
    assert icon.reverse_search(image(), "secret-key", "s1", vision(SCHIELE_HIT, calls=calls)) == SCHIELE_HIT
    assert len(calls) == 2  # the failure was asked again; the answer is reused
    assert "reverse image search skipped: HTTP 403 PERMISSION_DENIED" in caplog.text
    assert "secret-key" not in caplog.text


# ================================================================ pages -> candidates
def test_wikiart_names_from_the_page_title_or_the_url():
    assert icon.wikiart_parts(SCHIELE_PAGE, "<b>Self-Portrait</b>, 1910 - Egon Schiele - WikiArt.org") == {
        "artist": "Egon Schiele", "title": "Self-Portrait", "year": "1910", "slug": "egon-schiele/self-portrait-1910"}
    assert icon.wikiart_parts(SCHIELE_FILE) == {"artist": "Egon Schiele", "title": "Self Portrait", "year": "1910",
                                                "slug": "egon-schiele/self-portrait-1910"}
    assert icon.wikiart_parts("https://www.wikiart.org/de/egon-schiele/all-works") is None
    assert icon.wikiart_parts("https://www.wikiart.org/en/egon-schiele") is None
    assert icon.wikiart_parts("https://wikiart.org.evil.example/en/a/b") is None


def test_wikiart_hit_first_then_museum_then_wikipedia():
    web = wd(("https://en.wikipedia.org/wiki/Self-portrait", "Self-portrait - Wikipedia", True, []),
             (MET, "Self-Portrait | Egon Schiele | The Met", True, []),
             ("https://www.example.com/blog", "My blog", True, []),
             (SCHIELE_PAGE, "Self-Portrait, 1910 - Egon Schiele - WikiArt.org", False, []))
    c = icon.web_candidates(web)
    assert [x["found_kind"] for x in c] == ["wikiart", "museum", "wiki"]  # the blog is not offered
    assert c[0] == {"found_url": SCHIELE_PAGE, "found_site": "wikiart.org", "found_kind": "wikiart",
                    "page_title": "Self-Portrait, 1910 - Egon Schiele - WikiArt.org", "artist": "Egon Schiele",
                    "title": "Self-Portrait", "year": "1910"}
    assert c[1]["found_site"] == "metmuseum.org" and "artist" not in c[1]  # the model reads the page title


def test_a_wikiart_image_on_another_site_names_the_work_and_duplicates_are_dropped():
    c = icon.web_candidates(SCHIELE_HIT)  # WikiArt's own page wins over its image file on Pinterest
    assert len(c) == 1 and c[0]["found_url"] == SCHIELE_PAGE and c[0]["title"] == "Self-Portrait"
    only_pin = icon.web_candidates(wd((PIN, "Pinterest", True, [SCHIELE_FILE])))
    assert [(x["found_url"], x["title"], x["page_title"]) for x in only_pin] == [(SCHIELE_PAGE, "Self Portrait", "")]


def test_at_most_three_candidates_and_full_matches_first():
    pages = [(f"https://www.metmuseum.org/art/{i}", f"Work {i}", i % 2 == 0, [f"https://x/{i}.jpg"]) for i in range(6)]
    c = icon.web_candidates(wd(*pages))
    assert len(c) == icon.WEB_CANDIDATES == 3 and [x["page_title"] for x in c] == ["Work 0", "Work 2", "Work 4"]
    assert icon.web_candidates(None) == [] and icon.web_candidates({}) == []


def test_a_wikiart_hit_in_the_index_brings_its_index_row(tmp_path):
    tiny_index(tmp_path / "i.npz")
    idx = icon.load_index(tmp_path / "i.npz")  # IDs "Style_i/artist-i_title-i-190i"
    c = icon.web_candidates(wd(("https://www.wikiart.org/en/artist-2/title-2-1902", "", True, [])), idx)
    assert c[0]["artwork_id"] == "Style_2/artist-2_title-2-1902" and c[0]["title"] == "Title 2"


# ================================================================ the identification request with web candidates
def test_the_model_confirms_a_wikiart_hit(claude):
    claude.id_text = id_json(1, "Egon Schiele", "Self-Portrait", "1910", "high", "Same drawing.")
    cands = icon.web_candidates(SCHIELE_HIT) + icon.candidates(unmatched(0.82))
    out = icon.identify_unmatched(image(), cands, "en", CLAUDE)
    assert out.via == "web" and out.art["found_url"] == SCHIELE_PAGE and out.art["found_kind"] == "wikiart"
    assert out.art["identified_by"] == "web" and "artwork_id" not in out.art
    p = prompt_of(claude.requests[0])
    assert f"1. Egon Schiele, Self-Portrait (1910) - reverse image search: the image is on {SCHIELE_PAGE}" in p
    assert "2. Amedeo Modigliani, Portrait of Paul Alexandre (1909) - image similarity 0.82" in p


def test_the_model_reads_a_museum_page_title(claude):
    claude.id_text = id_json(1, "Egon Schiele", "Self-Portrait", "1911", "high")
    cands = icon.web_candidates(wd((MET, "Self-Portrait | The Met", True, [])))
    out = icon.identify_unmatched(image(), cands, "en", CLAUDE)
    assert out.via == "web" and (out.art["artist"], out.art["title"], out.art["year"]) == \
        ("Egon Schiele", "Self-Portrait", "1911")
    assert f'1. page titled "Self-Portrait | The Met" - reverse image search: the image is on {MET}' in \
        prompt_of(claude.requests[0])


def test_a_web_hit_the_model_does_not_confirm_is_not_used(claude):
    claude.id_text = id_json(1, "Egon Schiele", "Self-Portrait", "1910", "medium")
    assert icon.identify_unmatched(image(), icon.web_candidates(SCHIELE_HIT), "en", CLAUDE).art is None


def test_the_found_page_is_a_source_with_or_without_wikidata():
    art = {"artist": "Egon Schiele", "title": "Self-Portrait", "year": "1910", "identified_by": "web",
           "found_url": SCHIELE_PAGE, "found_site": "wikiart.org", "found_kind": "wikiart", "page_title": "P"}
    src = icon.gather_sources(art, adam_web([]))  # Wikidata knows no Schiele "Self-Portrait" here
    assert src.qid is None and [(s.kind, s.url) for s in src.items] == [("wikiart", SCHIELE_PAGE)]
    assert "A reverse image search found this image on " + SCHIELE_PAGE in src.items[0].text
    adam = {**art, **ADAM, "found_url": "https://www.wikiart.org/en/michelangelo/the-creation-of-adam-1510"}
    both = icon.gather_sources(adam, adam_web([]))
    assert both.qid == "Q500242" and both.items[-1].url == adam["found_url"]
    other = icon.gather_sources({**art, "found_kind": "wiki"}, adam_web([]))
    assert other.items == []  # a Wikipedia hit is not itself cited (Wikidata gives the article when it knows it)


def test_analysis_prompt_says_the_work_was_found_by_reverse_search():
    prompt, _ = icon.build_prompt("L1", [], {"artist": "Egon Schiele", "title": "Self-Portrait", "year": "1910",
                                            "identified_by": "web"}, "en")
    assert icon.ID_NOTE["web"] in prompt


# ================================================================ the app
def who(a):
    return ui.caption_text(a["artist"], a["title"], a["year"])


SCHIELE = {"artist": "Egon Schiele", "title": "Self-Portrait", "year": "1910"}


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_wikiart_hit(upload_app, claude, lang):
    claude.id_text = id_json(1, "Egon Schiele", "Self-Portrait", "1910", "high", "Same charcoal drawing.")
    calls = []
    at, _ = upload_app(unmatched(0.754), lang, vision=vision(SCHIELE_HIT, calls=calls))
    assert len(calls) == 1 and calls[0][2] == {"x-goog-api-key": "vision-test-key"}
    ident_req, analysis_req = claude.requests
    assert f"reverse image search: the image is on {SCHIELE_PAGE}" in prompt_of(ident_req)
    assert icon.ID_NOTE["web"] in prompt_of(analysis_req) and SCHIELE_PAGE in prompt_of(analysis_req)
    html, how = level2(at), how_of(at, lang)
    assert badge(lang, "ai_unverified") in html  # Wikidata does not record it
    assert f'<a href="{SCHIELE_PAGE}" target="_blank" rel="noopener">' in html  # the page: a numbered source
    assert escape(i18n.t(lang, "icon_ai_id_web", site="wikiart.org", who=who(SCHIELE))) in how
    assert escape(i18n.t(lang, "icon_ai_id_web_page", site="wikiart.org")) in how  # not in Wikidata: the page
    assert escape(i18n.t(lang, "icon_subj_h")) not in html
    rec = next(v for k, v in at.session_state._state.filtered_state.items() if k.startswith("icon_record_"))
    assert dict(rec.artwork)[i18n.t(lang, "dl_ident")] == i18n.t(lang, "icon_ai_id_web", site="wikiart.org",
                                                                  who=who(SCHIELE))
    assert SCHIELE_PAGE in {u for _, u in rec.sources}


@needs_clip
def test_app_wikiart_hit_checked_in_wikidata(upload_app, claude):
    page = "https://www.wikiart.org/en/michelangelo/the-creation-of-adam-1510"
    claude.id_text = id_json(1, "Michelangelo", "The Creation of Adam", "c. 1512", "high")
    at, _ = upload_app(unmatched(0.70), vision=vision(wd((page, "The Creation of Adam, 1510 - Michelangelo - "
                                                                "WikiArt.org", True, []))))
    html, how = level2(at), how_of(at)
    assert badge("en", "ai_checked") in html
    assert escape(i18n.t("en", "icon_ai_id_web", site="wikiart.org", who=who(ADAM))) in how
    assert escape(i18n.t("en", "icon_ai_id_web_wd", qid="Q500242")) in how


@needs_clip
def test_app_museum_hit(upload_app, claude):
    claude.id_text = id_json(1, "Egon Schiele", "Self-Portrait", "1910", "high")
    at, _ = upload_app(unmatched(0.754), vision=vision(wd((MET, "Self-Portrait | The Met", True, []))))
    how = how_of(at)
    assert escape(i18n.t("en", "icon_ai_id_web", site="metmuseum.org", who=who(SCHIELE))) in how
    assert escape(i18n.t("en", "icon_ai_id_web_x", url=MET, model=icon.CLAUDE_MODEL)) in how
    assert f'<a href="{MET}" target="_blank" rel="noopener">' in level2(at)
    assert MET in prompt_of(claude.requests[1])  # the museum page is a document the analysis can cite


@needs_clip
def test_app_no_hit_keeps_todays_behaviour(upload_app, claude):
    calls = []
    at, _ = upload_app(unmatched(0.754), vision=vision(wd(("https://www.example.com/x", "x", True, [])), calls=calls))
    assert len(calls) == 1 and "Candidates: none" in prompt_of(claude.requests[0])
    html = level2(at)
    assert escape(i18n.t("en", "icon_not_recognised")) in html and "reverse image search" not in html.lower()
    assert "reverse image search" not in how_of(at).lower()


@needs_clip
def test_app_missing_key_makes_no_vision_request_and_keeps_the_old_wording(upload_app, claude, monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("Vision called without a key")
    monkeypatch.setattr(icon, "http_post_json", refuse)
    at, _ = upload_app(unmatched(0.754))
    box = " ".join(m.value for m in at.markdown)
    assert escape(i18n.t("en", "icon_ai_x_google")) not in box
    assert [c.label for c in at.checkbox if c.key.startswith("icon_ai_")] == \
        [i18n.t("en", "icon_ai_opt_in")]
    assert len(claude.requests) == 1  # the identification (nothing identified: no analysis)


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_with_key_says_the_image_also_goes_to_google(upload_app, claude, lang):
    at, _ = upload_app(unmatched(0.754), lang, vision=vision({}), opt_in=False)
    page = " ".join(m.value for m in at.markdown)
    assert escape(i18n.t(lang, "icon_ai_x_google")) in page
    assert [c.label for c in at.checkbox if c.key.startswith("icon_ai_")] == \
        [i18n.t(lang, "icon_ai_opt_in_google")]
    assert escape(i18n.t(lang, "privacy_ai_google")) in page or i18n.t(lang, "privacy_ai_google") in page


@needs_clip
def test_app_vision_error_is_skipped_quietly(upload_app, claude):
    at, _ = upload_app(unmatched(0.84), vision=vision(status=403))
    assert len(claude.requests) == 1  # the identification as before (nothing identified: no analysis)
    html = level2(at)
    assert "403" not in html and "PERMISSION_DENIED" not in html
    assert not at.warning and not at.error


@needs_clip
def test_app_confirmed_match_makes_no_vision_request(upload_app, claude):
    calls = []
    ident = {**unmatched(0.97), "recognised": True, "artwork": {**ART, "score": 0.97}, "reason": None}
    upload_app(ident, vision=vision(SCHIELE_HIT, calls=calls))
    assert calls == [] and len(claude.requests) == 1
