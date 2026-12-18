"""Levels 2 and 3 for ordinary viewers (the presentation only; the identification is tested elsewhere): a top card
with title, artist · date and one status badge; Level 2 as a few plain sentences with small superscript numbers and a
short numbered source list; Level 3 as one short AI draft, then the viewer's own box; everything technical (scores,
the threshold, similar works, CLIP subjects with scores, the model, the Iconclass note, the photo tips) in one
collapsed "How this was found". Model and web requests are faked (tests/test_ai_identification.py fixtures).

  artfae_demo/.venv/bin/python -m pytest tests/test_level23_layout.py -v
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
import ui  # noqa: E402
from test_ai_identification import (badge, how_of, id_json, level2, needs_clip, unmatched,  # noqa: E402,F401
                                    upload_app)
from test_iconography import ART, claude, html_of, no_real_network  # noqa: E402,F401

LANGS = ["en", "zh"]
CONFIRMED = {**unmatched(0.97, 0.80), "recognised": True, "artwork": {**ART, "score": 0.97}, "reason": None}
TECHNICAL = ("0.95", "0.970", "0.840", "0.700", "similarity", "相似度", "CLIP", "Iconclass", icon.CLAUDE_MODEL,
             "threshold", "門檻")


@pytest.mark.parametrize("lang", LANGS)
def test_opt_in_label_is_short_and_names_who_gets_the_image(lang):
    a, b = i18n.t(lang, "icon_ai_opt_in"), i18n.t(lang, "icon_ai_opt_in_google")
    assert "Anthropic" in a and "Google" not in a and "Anthropic" in b and "Google" in b
    assert len(a) <= (80 if lang == "en" else 40) and "{" not in a + b
    if lang == "en":
        assert a == "Use AI to identify and explain this artwork (sends the image to Anthropic)"


def test_status_card_has_one_badge_and_nothing_else():
    html = ui.status_card("The Creation of Adam", "Michelangelo · c. 1512", "Identified by AI, checked on Wikidata",
                          "ai_checked")
    assert html == ('<div class="af-summary"><h5>The Creation of Adam</h5><p class="who">Michelangelo · c. 1512</p>'
                    '<span class="af-badge af-badge-ai_checked">Identified by AI, checked on Wikidata</span></div>')
    with pytest.raises(AssertionError):
        ui.status_card("x", "", "y", "something else")


def test_source_list_keeps_the_numbers_shown_in_the_text():
    html = ui.source_list("Sources", [(1, "Wikidata Q1", "https://www.wikidata.org/wiki/Q1"), (2, "Level 1", "")])
    assert '<li value="1"><a href="https://www.wikidata.org/wiki/Q1" target="_blank" rel="noopener">Wikidata Q1</a>' \
           in html and '<li value="2">Level 1</li>' in html
    assert ui.source_list("Sources", []) == ""


@needs_clip
@pytest.mark.parametrize("state,ident,id_text,kind", [
    ("confirmed", CONFIRMED, None, "matched"),
    ("candidate", unmatched(0.84, 0.81), id_json(1, ART["artist"], ART["title"], "1909", "high"), "ai_checked"),
    ("ai-checked", unmatched(0.70), id_json(0, "Michelangelo", "The Creation of Adam", "c. 1512", "high"), "ai_checked"),
    ("none", unmatched(0.84, 0.81), None, "none"),
])
@pytest.mark.parametrize("lang", LANGS)
def test_level2_is_plain_and_the_details_are_in_one_collapsed_expander(upload_app, claude, lang, state, ident,
                                                                       id_text, kind):
    if id_text:
        claude.id_text = id_text
    at, _ = upload_app(ident, lang)
    html, how, page = level2(at), how_of(at, lang), html_of(at)
    assert html.count('class="af-badge ') == 1 and badge(lang, kind) in html
    for word in TECHNICAL:
        assert word not in re.sub(r'<[^>]+>', " ", html), (state, word)  # no scores, threshold, model in Level 2
    assert page.count(escape(i18n.t(lang, "icon_not_recognised"))) == (1 if kind == "none" else 0)
    assert len([e for e in at.expander if e.label == i18n.t(lang, "icon_how_h")]) == 1
    if kind == "none":
        assert escape(i18n.t(lang, "icon_nr_line")) in html and escape(i18n.t(lang, "icon_nr_tip")) in html
        # the longer photo tips are collapsed (here the fixture has no index: no tips, a note that says so)
        assert escape(i18n.t(lang, "icon_no_index")) in how and escape(i18n.t(lang, "icon_no_index")) not in html
        assert "1. " in how and "1. " not in html  # the ranked subjects with scores: collapsed
    else:
        sups = re.findall(r"<sup>(.*?)</sup>", html)
        assert sups and all(re.fullmatch(r"(<a [^>]+>\d+</a>,?)+", s) for s in sups), sups  # small numbers only
        assert '<ol class="af-srclist">' in html and escape(i18n.t(lang, "icon_ai_l2_by")) in html
        assert escape(i18n.t(lang, "icon_how_model", provider=f"Anthropic Claude, {icon.CLAUDE_MODEL}")) in how
        assert escape(i18n.t(lang, "icon_l2_note")) in how  # the Iconclass / sources note: collapsed


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_not_identified_shows_at_most_two_subjects_in_words(upload_app, claude, lang):
    at, _ = upload_app(unmatched(0.70), lang, opt_in=False)
    html = level2(at)
    m = re.search(re.escape(escape(i18n.t(lang, "icon_nr_subjects", subjects="@@"))).replace("@@", "(.+?)"), html)
    assert m, html
    parts = re.split(r" or |, |或", m.group(1))
    assert 1 <= len(parts) <= 2 and not re.search(r"\d", m.group(1))


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_level3_is_one_draft_paragraph_then_the_own_box(upload_app, claude, lang):
    at, _ = upload_app(CONFIRMED, lang)
    l3 = next(m.value for m in at.markdown if escape(i18n.t(lang, "icon_l3_h")) in m.value)
    assert l3.count('<p class="af-plain">') == 1 and escape(i18n.t(lang, "icon_ai_l3_by")) in l3
    page = html_of(at)
    assert page.index(escape(i18n.t(lang, "icon_ai_l3_by"))) < page.index(escape(i18n.t(lang, "icon_l3_private")))
    assert at.text_area[0].label == i18n.t(lang, "icon_l3_box")
    q = [e for e in at.expander if e.label == i18n.t(lang, "icon_q_more")]
    assert len(q) == 1 and q[0].proto.expanded is False  # the guided questions: collapsed, after the own box
