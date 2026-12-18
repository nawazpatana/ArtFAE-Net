"""Tiered identification of an upload (app/iconography.py: candidates, identify_unmatched, wikidata_search; the app's
icon_ai and identification line):
  similarity >= the threshold        confirmed by the image index (no identification request);
  CANDIDATE_MIN <= similarity < it   candidates, offered to the model by title to confirm or reject;
  below CANDIDATE_MIN                no candidates; the model may still name the work from the image, which is then
                                     looked up in Wikidata by title and artist ("checked") or shown as not verified.
The identification request runs only after the viewer's opt-in. Every model request goes to a fake client
(test_iconography.FakeAnthropic) and every web request to a fake; tests/conftest.py refuses a real client.

  artfae_demo/.venv/bin/python -m pytest tests/test_ai_identification.py -v
"""
import io
import json
import sys
from html import escape
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tests"))
import i18n  # noqa: E402
import iconography as icon  # noqa: E402
import ui  # noqa: E402
from test_iconography import (ART, CLAUDE, EX, EXAMPLES, NOT_IDENTIFIED, TEMPLATE, FakeAnthropic,  # noqa: E402,F401
                              ai_box, api_error, claude, fake_web, html_of, no_real_network, prompt_of, tiny_index,
                              unit, with_claude, with_similarity)

ADAM = {"artist": "Michelangelo", "title": "The Creation of Adam", "year": "c. 1512"}
OTHER = {"artwork_id": "High_Renaissance/michelangelo_creation-of-the-sun-and-moon-1512", "artist": "Michelangelo",
         "title": "Creation of the Sun and Moon", "year": "1512", "style": "High Renaissance"}


def id_json(candidate=0, artist="", title="", date="", confidence="low", reasoning="Because."):
    return json.dumps({"candidate": candidate, "artist": artist, "title": title, "date": date,
                       "confidence": confidence, "reasoning": reasoning})


def adam_web(calls, found=True, creator="Michelangelo"):
    """fake_web plus Wikidata's title search (wbsearchentities) and the creator check for The Creation of Adam."""
    base = fake_web(calls)

    def get(url, params=None):
        params = params or {}
        if url == icon.WIKIDATA_API:
            calls.append((url, params.get("search", "")))
            hits = [{"id": "Q99999"}, {"id": "Q500242"}] if found and "Creation of Adam" in params["search"] else []
            return {"search": hits}
        q = params.get("query", "")
        if url == icon.WIKIDATA_SPARQL and "VALUES ?i" in q and "wdt:P170 ?c" in q:  # wikidata_search's check
            calls.append((url, q))
            e = "http://www.wikidata.org/entity/"
            return {"results": {"bindings": [
                {"i": {"value": e + "Q99999"}, "c": {"value": e + "Q1"}, "cl": {"value": "Someone Else"}},
                {"i": {"value": e + "Q500242"}, "c": {"value": e + "Q5592"}, "cl": {"value": creator},
                 "y": {"value": "1512"}}]}}
        return base(url, params)
    return get


def unmatched(*scores, rows=None):
    """A match() result below the threshold, with these neighbour scores (most similar first)."""
    rows = rows or [ART, OTHER, {**OTHER, "artwork_id": "x/y", "title": "Third"}]
    near = [{**rows[i], "score": s} for i, s in enumerate(scores)]
    return {"recognised": False, "score": scores[0] if scores else None, "artwork": None,
            "next": near[1] if len(near) > 1 else None, "gap": None, "reason": "threshold", "neighbours": near}


def image():
    return Image.new("RGB", (64, 48), (120, 80, 40))


# ================================================================ the tiers
def test_candidates_are_the_near_matches_between_the_two_thresholds():
    assert icon.CANDIDATE_MIN == 0.80 and icon.DEFAULT_THRESHOLD == 0.95
    assert [c["score"] for c in icon.candidates(unmatched(0.94, 0.85, 0.79))] == [0.94, 0.85]
    assert icon.candidates(unmatched(0.79, 0.70)) == []  # below 0.80: no candidates
    confirmed = {**unmatched(0.97, 0.85), "recognised": True, "artwork": ART, "reason": None}
    assert icon.candidates(confirmed) == []  # a confirmed match needs no candidates
    assert icon.candidates({}) == [] and icon.candidates(None) == []


def test_tiers_from_a_real_index(tmp_path):
    E = tiny_index(tmp_path / "i.npz")
    idx = icon.load_index(tmp_path / "i.npz")
    hi = icon.match(idx, with_similarity(unit(E[0]), 0.97), 0.95)
    assert hi["recognised"] and icon.candidates(hi) == []
    mid = icon.match(idx, with_similarity(unit(E[0]), 0.88), 0.95)
    assert not mid["recognised"] and [c["title"] for c in icon.candidates(mid)] == ["Title 0"]
    lo = icon.match(idx, with_similarity(unit(E[0]), 0.60), 0.95)
    assert icon.candidates(lo) == []


# ================================================================ the identification request
def test_candidate_confirmed_by_the_model(claude):
    claude.id_text = id_json(1, ART["artist"], ART["title"], "1909", "high", "Same sitter and pose.")
    cands = icon.candidates(unmatched(0.84, 0.81))
    out = icon.identify_unmatched(image(), cands, "en", CLAUDE)
    assert out.via == "candidate" and out.error is None and out.candidate_score == 0.84
    assert out.art["artwork_id"] == ART["artwork_id"] and out.art["identified_by"] == "candidate"
    req, = claude.requests
    assert req["system"] == icon.ID_SYSTEM and req["max_tokens"] == icon.ID_MAX_TOKENS <= 300
    assert req["output_config"] == {"format": {"type": "json_schema", "schema": icon.ID_SCHEMA}}
    assert req["thinking"] == {"type": "disabled"} and req["model"] == icon.CLAUDE_MODEL
    assert req["messages"][0]["content"][0]["type"] == "image"  # the image, then the candidates by title
    p = prompt_of(req)
    assert "1. Amedeo Modigliani, Portrait of Paul Alexandre (1909) - image similarity 0.84" in p
    assert "2. Michelangelo, Creation of the Sun and Moon (1512) - image similarity 0.81" in p


def test_candidate_rejected_then_named_by_the_model(claude):
    claude.id_text = id_json(0, "Michelangelo", "The Creation of Adam", "c. 1512", "high", "God reaching to Adam.")
    out = icon.identify_unmatched(image(), icon.candidates(unmatched(0.84, 0.83)), "en", CLAUDE)
    assert out.via == "ai" and "artwork_id" not in out.art
    assert out.art == {"artist": "Michelangelo", "title": "The Creation of Adam", "year": "c. 1512", "style": "",
                       "identified_by": "ai", "verified": False}  # verified only after the Wikidata lookup


@pytest.mark.parametrize("conf", ["medium", "low"])
def test_only_a_high_confidence_identification_is_used(claude, conf):
    claude.id_text = id_json(1, ART["artist"], ART["title"], "1909", conf, "Maybe.")
    out = icon.identify_unmatched(image(), icon.candidates(unmatched(0.84)), "en", CLAUDE)
    assert out.via == "" and out.art is None and out.confidence == conf and out.reasoning == "Maybe."
    claude.id_text = id_json(0, "Michelangelo", "The Creation of Adam", "", conf)
    icon.clear_ident_cache()
    assert icon.identify_unmatched(image(), [], "en", CLAUDE).art is None


def test_candidate_number_out_of_range_or_empty_names_identify_nothing(claude):
    claude.id_text = id_json(3, "", "", "", "high")
    assert icon.identify_unmatched(image(), icon.candidates(unmatched(0.84)), "en", CLAUDE).art is None


def test_nothing_identified(claude):
    out = icon.identify_unmatched(image(), [], "en", CLAUDE)  # NOT_IDENTIFIED: low confidence, no names
    assert out.via == "" and out.art is None and out.error is None and out.confidence == "low"
    assert "Candidates: none" in prompt_of(claude.requests[0])


def test_invalid_json_identifies_nothing(claude):
    claude.id_text = "The Creation of Adam, surely."
    out = icon.identify_unmatched(image(), [], "en", CLAUDE)
    assert out.art is None and out.error is None


def test_template_provider_makes_no_request(claude):
    assert icon.identify_unmatched(image(), icon.candidates(unmatched(0.9)), "en", TEMPLATE) == icon.AiIdent()
    assert claude.requests == []


def test_request_error_is_reported_and_not_cached(claude):
    claude.raises = api_error(429, "rate_limit_error")
    out = icon.identify_unmatched(image(), [], "en", CLAUDE)
    assert out.error == "rate" and out.art is None and "429" in out.detail
    claude.raises = None
    assert icon.identify_unmatched(image(), [], "en", CLAUDE).error is None
    assert len(claude.requests) == 2  # asked again after the failure


def test_identification_is_cached_per_image_candidates_and_language(claude):
    claude.id_text = id_json(0, "Michelangelo", "The Creation of Adam", "", "high")
    a = icon.identify_unmatched(image(), [], "en", CLAUDE, image_sha256="s1")
    a.art["verified"] = True  # the app marks it; the cached copy must not change
    b = icon.identify_unmatched(image(), [], "en", CLAUDE, image_sha256="s1")
    assert len(claude.requests) == 1 and b.art["verified"] is False
    icon.identify_unmatched(image(), [], "zh", CLAUDE, image_sha256="s1")
    icon.identify_unmatched(image(), icon.candidates(unmatched(0.85)), "en", CLAUDE, image_sha256="s1")
    icon.identify_unmatched(image(), [], "en", CLAUDE, image_sha256="s2")
    assert len(claude.requests) == 4
    assert "Traditional Chinese" in prompt_of(claude.requests[1])  # the reasons in the page language
    assert "keep artist and title in English" in prompt_of(claude.requests[1])  # for the Wikidata lookup


# ================================================================ the Wikidata check
def test_wikidata_finds_the_named_work_by_title_and_creator():
    calls = []
    assert icon.wikidata_search(ADAM, adam_web(calls)) == ("Q500242", "Q5592")  # Q99999's creator differs
    assert calls[0] == (icon.WIKIDATA_API, "The Creation of Adam")


def test_wikidata_creator_names_match_without_accents_and_by_any_name_word():
    assert icon.wikidata_search({**ADAM, "artist": "MICHELANGELO"}, adam_web([], creator="Michelangelo Buonarroti"))[0] \
        == "Q500242"
    assert icon.wikidata_search({**ADAM, "artist": "Michelángelo"}, adam_web([]))[0] == "Q500242"
    assert icon.wikidata_search({**ADAM, "artist": "Raphael"}, adam_web([])) == (None, None)
    assert icon.wikidata_search(ADAM, adam_web([], found=False)) == (None, None)
    assert icon.wikidata_search({**ADAM, "title": ""}, adam_web([])) == (None, None)


def test_sources_for_a_named_work_come_from_wikidata_only():
    src = icon.gather_sources({**ADAM, "identified_by": "ai"}, adam_web([]))
    assert src.qid == "Q500242" and not src.failed
    assert [s for s in src.items if "wikiart" in (s.url or "")] == []  # not in the index: no WikiArt entry
    assert any(s.url == "https://www.wikidata.org/wiki/Q500242" for s in src.items)
    missing = icon.gather_sources({**ADAM, "identified_by": "ai"}, adam_web([], found=False))
    assert missing.qid is None and missing.items == []


def test_sources_cache_key_for_a_named_work(monkeypatch):
    calls = []
    monkeypatch.setattr(icon, "http_get", adam_web(calls))
    icon.cached_sources({**ADAM, "identified_by": "ai"})
    n = len(calls)
    icon.cached_sources({**ADAM, "identified_by": "ai", "verified": True})
    assert len(calls) == n  # same artist, title and year: the same lookup


@pytest.mark.parametrize("how,note", [("candidate", "candidate"), ("ai-checked", "checked"),
                                      ("ai-unchecked", "unchecked")])
def test_analysis_prompt_says_how_the_work_was_identified(how, note):
    art = {**ADAM, "identified_by": how.split("-")[0], "verified": how != "ai-unchecked"}
    prompt, _ = icon.build_prompt("Level 1", [], art, "en")
    assert icon.ID_NOTE[note] in prompt and "identified as: Michelangelo, The Creation of Adam (c. 1512)" in prompt
    plain, _ = icon.build_prompt("Level 1", [], ART, "en")
    assert not any(n in plain for n in icon.ID_NOTE.values())  # an index match: the prompt is unchanged


# ================================================================ the app (cloud_live upload, match() replaced)
def _clip_ready():
    try:
        import torch  # noqa: F401
        import inference as inf
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(inf.CLIP_MODEL, "pytorch_model.bin", revision=inf.CLIP_REVISION), str)
    except Exception:  # noqa: BLE001
        return False


needs_clip = pytest.mark.skipif(not _clip_ready(), reason="needs torch and the cached CLIP checkpoint")


@pytest.fixture
def upload_app(monkeypatch, claude):
    """An upload in cloud_live with the AI analysis on (test key), icon.match replaced by `ident`, the web faked; the
    viewer ticks the opt-in box. -> (AppTest, web calls)."""
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    monkeypatch.setenv("APP_MODE", "cloud_live"); monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ICON_SOURCES", "on")
    st.cache_data.clear()

    def start(ident, lang="en", found=True, opt_in=True, wrap=lambda get: get, vision=None):
        """vision: a fake for icon.http_post_json; with it, a Google Vision test key is set too."""
        calls = []
        monkeypatch.setattr(icon, "http_get", wrap(adam_web(calls, found=found)))
        monkeypatch.setattr(icon, "match", lambda *a, **k: ident)
        at = with_claude(AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=900), monkeypatch)
        if vision is not None:
            at.secrets["GOOGLE_VISION_API_KEY"] = "vision-test-key"
            monkeypatch.setattr(icon, "http_post_json", vision)
        at.run()
        if lang != "en":
            at.radio(key="lang").set_value(lang).run()
        b = io.BytesIO(); Image.open(EXAMPLES[EX]["path"]).convert("RGB").save(b, "JPEG", quality=88)
        at.file_uploader(key="upload").set_value(("photo.jpg", b.getvalue(), "image/jpeg")).run()
        assert claude.requests == []  # nothing is sent before the opt-in
        if opt_in:
            ai_box(at)[0].check().run()
        assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
        return at, calls
    return start


def level2(at):
    return next(m.value for m in at.markdown if '<div class="af-summary">' in m.value)


def who(a):
    return ui.caption_text(a["artist"], a["title"], a["year"])


def how_of(at, lang="en"):
    """The collapsed "How this was found": scores, the model, the AI's reasons, the photo tips."""
    exp = [e for e in at.expander if e.label == i18n.t(lang, "icon_how_h")]
    assert len(exp) == 1 and exp[0].proto.expanded is False
    return " ".join(m.value for m in exp[0].markdown)


def badge(lang, kind):
    """The top card's status badge, as the page shows it."""
    return f'<span class="af-badge af-badge-{kind}">{escape(i18n.t(lang, "icon_badge_" + kind))}</span>'


@needs_clip
def test_app_confirmed_match_asks_no_identification(upload_app, claude):
    ident = {**unmatched(0.97, 0.80), "recognised": True, "artwork": {**ART, "score": 0.97}, "reason": None}
    at, _ = upload_app(ident)
    assert len(claude.requests) == 1 and "output_config" not in claude.requests[0]
    html = level2(at)
    assert badge("en", "matched") in html
    assert escape(i18n.t("en", "icon_match", who=who(ART), score="0.970")) in how_of(at)  # the score: collapsed
    assert "0.970" not in html and "Identified by AI" not in html


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_candidate_confirmed_by_the_model(upload_app, claude, lang):
    claude.id_text = id_json(1, ART["artist"], ART["title"], "1909", "high", "Same sitter.")
    at, _ = upload_app(unmatched(0.84, 0.81), lang)
    ident_req, analysis_req = claude.requests
    assert "output_config" in ident_req and "output_config" not in analysis_req
    assert icon.ID_NOTE["candidate"] in prompt_of(analysis_req)
    assert "identified as: Amedeo Modigliani, Portrait of Paul Alexandre (1909)" in prompt_of(analysis_req)
    html, how = level2(at), how_of(at, lang)
    assert badge(lang, "ai_checked") in html and f"<h5>{escape(ART['title'])}</h5>" in html  # Wikidata has it
    assert escape(i18n.t(lang, "icon_ai_id_candidate", who=who(ART))) in how
    assert escape(i18n.t(lang, "icon_ai_id_reason", text="Same sitter.")) in how
    assert escape(i18n.t(lang, "icon_subj_h")) not in html  # possible subjects: not in Level 2 once identified
    assert "wikiart.org" in html  # an index work: its WikiArt page, in the numbered sources
    rec = next(v for k, v in at.session_state._state.filtered_state.items() if k.startswith("icon_record_"))
    assert dict(rec.artwork)[i18n.t(lang, "dl_ident")] == i18n.t(lang, "icon_ai_id_candidate", who=who(ART)) + " (0.840)"


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_identified_by_the_model_then_checked_in_wikidata(upload_app, claude, lang):
    claude.id_text = id_json(0, "Michelangelo", "The Creation of Adam", "c. 1512", "high", "God reaching to Adam.")
    at, calls = upload_app(unmatched(0.70, 0.68), lang)
    ident_req, analysis_req = claude.requests
    assert "Candidates: none" in prompt_of(ident_req)  # 0.70 < 0.80: no candidates offered
    assert icon.ID_NOTE["checked"] in prompt_of(analysis_req)
    assert "https://www.wikidata.org/wiki/Q500242" in prompt_of(analysis_req)  # real sources for the cited flow
    assert (icon.WIKIDATA_API, "The Creation of Adam") in calls
    html, how = level2(at), how_of(at, lang)
    assert badge(lang, "ai_checked") in html and f"<h5>{escape(ADAM['title'])}</h5>" in html
    assert escape(i18n.t(lang, "icon_ai_id_checked", who=who(ADAM))) in how
    assert escape(i18n.t(lang, "icon_ai_id_x", score="0.700", model=icon.CLAUDE_MODEL, qid="Q500242")) in how
    assert escape(i18n.t(lang, "icon_ai_l2_by")) in html and icon.CLAUDE_MODEL not in html  # the model: collapsed
    assert escape(i18n.t(lang, "icon_how_model", provider=f"Anthropic Claude, {icon.CLAUDE_MODEL}")) in how
    assert escape(i18n.t(lang, "icon_subj_h")) not in html
    assert "wikiart.org/en/michelangelo" not in html  # not in the index: no WikiArt link is made up


@needs_clip
def test_app_identified_by_the_model_but_not_in_wikidata_is_not_verified(upload_app, claude):
    claude.id_text = id_json(0, "Michelangelo", "The Creation of Adam", "c. 1512", "high")
    at, _ = upload_app(unmatched(0.70), found=False)
    assert icon.ID_NOTE["unchecked"] in prompt_of(claude.requests[1])
    html, how = level2(at), how_of(at)
    assert badge("en", "ai_unverified") in html
    assert escape(i18n.t("en", "icon_ai_id_unverified", who=who(ADAM))) in how
    assert escape(i18n.t("en", "icon_ai_id_unverified_x", model=icon.CLAUDE_MODEL)) in how
    assert escape(i18n.t("en", "icon_ai_id_checked", who=who(ADAM))) not in how


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_nothing_identified_shows_one_sentence(upload_app, claude, lang):
    at, _ = upload_app(unmatched(0.84, 0.81), lang)  # NOT_IDENTIFIED: the candidates are rejected, nothing named
    assert len(claude.requests) == 1  # the identification only: no analysis of an unidentified image
    html, how = level2(at), how_of(at, lang)
    assert html_of(at).count(escape(i18n.t(lang, "icon_not_recognised"))) == 1 and badge(lang, "none") in html
    assert escape(i18n.t(lang, "icon_nr_line")) in html and escape(i18n.t(lang, "icon_nr_tip")) in html
    assert escape(i18n.t(lang, "icon_ai_id_none", model=icon.CLAUDE_MODEL, conf=i18n.t(lang, "icon_conf_low"))) in how
    assert escape(i18n.t(lang, "icon_sum_similar", k=2)) in how  # the closest index works: collapsed


@needs_clip
def test_app_without_opt_in_identifies_nothing(upload_app, claude):
    at, _ = upload_app(unmatched(0.84, 0.81), opt_in=False)
    assert claude.requests == []
    html = level2(at)
    assert escape(i18n.t("en", "icon_not_recognised")) in html and "Identified by AI" not in html


@needs_clip
def test_app_identification_error_skips_the_analysis(upload_app, claude):
    claude.raises = api_error(429, "rate_limit_error")
    at, _ = upload_app(unmatched(0.84))
    assert len(claude.requests) == 1  # the identification only: the analysis would hit the same limit
    html = level2(at)
    assert escape(i18n.t("en", "icon_ai_rate")) in html and escape(i18n.t("en", "icon_not_recognised")) in html


@needs_clip
def test_app_guided_questions_follow_the_identified_works_iconclass(upload_app, claude):
    """Level 3's question group: from the Iconclass notation Wikidata records for the AI-identified work (biblical
    71A…), not from the CLIP possible subject."""
    def wrap(get):
        def web(url, params=None):
            if url.startswith(icon.ICONCLASS_URL):
                return {"txt": {"en": "creation of Adam"}}
            out = get(url, params)
            if url == icon.WIKIDATA_SPARQL and "VALUES ?p" in (params or {}).get("query", ""):
                out["results"]["bindings"].append({"p": {"value": "http://www.wikidata.org/prop/direct/P1257"},
                                                   "v": {"value": "71A311"}})
            return out
        return web
    claude.id_text = id_json(0, "Michelangelo", "The Creation of Adam", "c. 1512", "high")
    at, _ = upload_app(unmatched(0.70), wrap=wrap)
    l3 = next(m.value for m in at.markdown if escape(i18n.t("en", "icon_q_basis_iconclass", n="71A311")) in m.value)
    assert escape(i18n.t("en", "icon_q_for", group=i18n.t("en", "icon_qg_bible"))) in l3


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_wikidata_unreachable_is_not_reported_as_not_found(upload_app, claude, lang):
    """A Wikidata outage: the badge says "not verified", and the details say Wikidata could not be reached (not that
    it has no such work)."""
    def wrap(get):
        def web(url, params=None):
            if url in (icon.WIKIDATA_API, icon.WIKIDATA_SPARQL):
                raise ConnectionError("offline")
            return get(url, params)
        return web
    claude.id_text = id_json(0, "Michelangelo", "The Creation of Adam", "c. 1512", "high")
    at, _ = upload_app(unmatched(0.70), lang, wrap=wrap)
    html, how = level2(at), how_of(at, lang)
    assert badge(lang, "ai_unverified") in html
    assert escape(i18n.t(lang, "icon_ai_id_unreachable_x", model=icon.CLAUDE_MODEL)) in how
    assert escape(i18n.t(lang, "icon_ai_id_unverified_x", model=icon.CLAUDE_MODEL)) not in how
    assert escape(i18n.t(lang, "icon_sources_failed", names="Wikidata")) in how
