"""The "Probably: <title> (not verified)" step (icon.probable, the app's probable_state): an upload the image index
did not confirm, whose most similar work is at least PROBABLE_MIN similar and at least PROBABLE_GAP ahead of the next
different work.
  without the AI opt-in  the work's title, artist and date, the badge "Probably (not verified)" and its sources; no AI
                         text;
  with the opt-in        the model is asked as for any candidate: if it picks that work (below "high") the suggestion
                         stays, with its agreement under "How this was found"; "high" identifies it as before; if it
                         picks another work or none, the upload is "Not identified".
No network: the model and the web are faked (tests/conftest.py refuses a real client).

  artfae_demo/.venv/bin/python -m pytest tests/test_probable.py -v
"""
import sys
from html import escape
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tests")]
import i18n  # noqa: E402
import iconography as icon  # noqa: E402
from test_ai_identification import (OTHER, badge, how_of, id_json, level2, needs_clip, unmatched,  # noqa: E402,F401
                                    upload_app, who)
from test_iconography import ART, CLAUDE, api_error, claude, html_of, no_real_network  # noqa: E402,F401


def near(score, gap, *rest):
    """match() below the threshold: top-1 `score`, the next different work `gap` behind it."""
    return {**unmatched(score, round(score - gap, 3), *rest), "gap": gap}


# ================================================================ the rule
def test_thresholds():
    assert icon.CANDIDATE_MIN < icon.PROBABLE_MIN < icon.DEFAULT_THRESHOLD and icon.PROBABLE_GAP > icon.DEFAULT_MARGIN


@pytest.mark.parametrize("score,gap,fires", [
    (0.88, 0.05, True), (0.93, 0.12, True), (0.949, 0.05, True),
    (0.879, 0.20, False),  # not similar enough
    (0.93, 0.049, False),  # not clearly ahead of the next different work
])
def test_probable_needs_both_similarity_and_gap(score, gap, fires):
    p = icon.probable(near(score, gap))
    assert (p is not None) is fires
    if fires:
        assert p["artwork_id"] == ART["artwork_id"] and p["score"] == score and p["gap"] == gap


def test_probable_never_for_a_confirmed_match_or_without_scores():
    assert icon.probable({**near(0.97, 0.10), "recognised": True}) is None
    assert icon.probable(unmatched(0.92, 0.80)) is None  # no gap (e.g. a single neighbour)
    assert icon.probable({"recognised": False, "score": None, "gap": None, "neighbours": []}) is None
    assert icon.probable({}) is None and icon.probable(None) is None


def test_probable_custom_limits():
    assert icon.probable(near(0.90, 0.06), min_score=0.91) is None
    assert icon.probable(near(0.90, 0.06), min_gap=0.07) is None
    assert icon.probable(near(0.90, 0.06), min_score=0.90, min_gap=0.06) is not None


@pytest.mark.parametrize("conf", ["low", "medium", "high"])
def test_the_models_pick_is_kept_at_any_confidence(conf):
    cands = [{**ART, "score": 0.91}, {**OTHER, "score": 0.84}]
    out = icon._parse_ident(id_json(1, ART["artist"], ART["title"], "1909", conf), cands)
    assert out.pointed["artwork_id"] == ART["artwork_id"] and out.confidence == conf
    assert (out.art is not None) is (conf == "high")  # only "high" identifies
    assert icon._parse_ident(id_json(2, confidence=conf), cands).pointed["artwork_id"] == OTHER["artwork_id"]
    assert icon._parse_ident(id_json(0, confidence=conf), cands).pointed is None
    assert icon._parse_ident(id_json(5, confidence=conf), cands).pointed is None  # out of range


# ================================================================ the app (cloud_live upload, match() replaced)
def record(at, lang):
    rec = next(v for k, v in at.session_state._state.filtered_state.items() if k.startswith("icon_record_"))
    return dict(rec.artwork)[i18n.t(lang, "dl_ident")]


def probable_html(lang, score="0.910", gap="0.070"):
    return escape(i18n.t(lang, "icon_probable_line", who=who(ART), score=score, gap=gap))


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_without_opt_in_shows_the_work_its_sources_and_no_ai_text(upload_app, claude, lang):
    at, calls = upload_app(near(0.91, 0.07), lang, opt_in=False)
    assert claude.requests == []
    html = level2(at)
    assert badge(lang, "probable") in html and badge(lang, "none") not in html
    assert f"<h5>{escape(ART['title'])}</h5>" in html  # the card: title, then artist · date
    assert escape(ART["artist"]) in html and escape(i18n.date(lang, ART["year"])) in html
    assert probable_html(lang) in html
    assert html.count("<li") >= 2 and "wikiart.org" in html and "wikidata.org" in html  # its sources, numbered
    assert escape(i18n.t(lang, "icon_not_recognised")) not in html
    assert "Identified by AI" not in html and escape(i18n.t(lang, "icon_ai_l2_by")) not in html  # no AI text
    how = how_of(at, lang)
    assert escape(i18n.t(lang, "icon_probable_how", who=who(ART), score="0.910", gap="0.070", t="0.95",
                         min=f"{icon.PROBABLE_MIN:.2f}", g=f"{icon.PROBABLE_GAP:.2f}")) in how
    assert record(at, lang) == i18n.t(lang, "icon_probable_dl", who=who(ART), score="0.910")
    assert not any(u == icon.WIKIDATA_API for u, *_ in calls)  # no title search: the index row is used


@needs_clip
@pytest.mark.parametrize("score,gap", [(0.87, 0.10), (0.92, 0.03)])
def test_app_below_the_rule_stays_not_identified(upload_app, claude, score, gap):
    at, _ = upload_app(near(score, gap), opt_in=False)
    html = level2(at)
    assert badge("en", "probable") not in html and escape(i18n.t("en", "icon_not_recognised")) in html


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_opt_in_model_agrees_below_high(upload_app, claude, lang):
    claude.id_text = id_json(1, ART["artist"], ART["title"], "1909", "medium", "Same sitter, same pose.")
    at, _ = upload_app(near(0.91, 0.07), lang)
    assert len(claude.requests) == 1  # the identification only: a suggestion gets no AI analysis
    html, how = level2(at), how_of(at, lang)
    assert badge(lang, "probable") in html and probable_html(lang) in html
    assert "Same sitter" not in html  # the model's reasons: collapsed, never in Level 2
    assert escape(i18n.t(lang, "icon_probable_ai", model=icon.CLAUDE_MODEL, conf=i18n.t(lang, "icon_conf_medium"))) in how


@needs_clip
@pytest.mark.parametrize("lang", ["en", "zh"])
def test_app_opt_in_model_rejects_falls_back_to_not_identified(upload_app, claude, lang):
    at, _ = upload_app(near(0.91, 0.07), lang)  # NOT_IDENTIFIED: candidate 0
    html, how = level2(at), how_of(at, lang)
    assert badge(lang, "probable") not in html and probable_html(lang) not in html
    assert html_of(at).count(escape(i18n.t(lang, "icon_not_recognised"))) == 1 and badge(lang, "none") in html
    assert escape(i18n.t(lang, "icon_probable_rejected", who=who(ART), score="0.910", model=icon.CLAUDE_MODEL)) in how
    assert record(at, lang) == i18n.t(lang, "icon_not_recognised")


@needs_clip
def test_app_opt_in_model_picks_another_work_is_a_rejection(upload_app, claude):
    claude.id_text = id_json(2, OTHER["artist"], OTHER["title"], "1512", "low")
    at, _ = upload_app(near(0.91, 0.07))
    assert badge("en", "probable") not in level2(at) and badge("en", "none") in level2(at)


@needs_clip
def test_app_opt_in_high_confidence_identifies_it_as_before(upload_app, claude):
    claude.id_text = id_json(1, ART["artist"], ART["title"], "1909", "high")
    at, _ = upload_app(near(0.91, 0.07))
    html = level2(at)
    assert badge("en", "ai_checked") in html and badge("en", "probable") not in html
    assert len(claude.requests) == 2  # identified: the analysis runs


@needs_clip
def test_app_ai_request_error_shows_the_suggestion_as_without_ai(upload_app, claude):
    claude.raises = api_error(429, "rate_limit_error")
    at, _ = upload_app(near(0.91, 0.07))
    assert badge("en", "probable") in level2(at)
