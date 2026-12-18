"""1.9.0 presentation: the gallery card says "Viewers chose", an example's page names both the viewers' choice and
the model's prediction, and the AI opt-in is a small card of short lines with the full wording under "Details"."""
import re
import sys
from html import escape
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import i18n  # noqa: E402
import iconography as icon  # noqa: E402
import ui  # noqa: E402
from test_iconography import ai_box, claude, gallery_app, html_of, no_real_network, open_example, with_claude  # noqa: E402,F401

LANGS = ["en", "zh"]
POINTS = ("icon_ai_pt_send", "icon_ai_pt_train", "icon_ai_pt_paid", "icon_ai_pt_personal", "icon_ai_pt_nothing")


def test_wording_matches_the_request():
    assert i18n.t("en", "card_viewers", emotion="Awe", pct="60%") == "Viewers chose: Awe · 60%"
    assert i18n.t("en", "viewers_vs_model", viewers="Something else", vpct="60%", model="Contentment",
                  mpct="25.9%") == "Real viewers chose: Something else (60%) · Model predicts: Contentment (25.9%)"
    assert i18n.t("en", "icon_ai_card_h") == "AI analysis (optional, off by default)"
    assert [i18n.t("en", k) for k in POINTS] == [
        "Sends the image (max 1024 px), its description and sources to Anthropic (Claude Haiku).",
        "Not used for training; deleted within 30 days.",
        "Paid by the research project.",
        "Don't use personal or confidential images.",
        "Nothing is sent unless you tick the box. Nothing is saved to disk."]
    assert i18n.t("en", "icon_ai_details") == "Details"


def test_zh_has_the_same_lines():
    for k in (*POINTS, "icon_ai_card_h", "icon_ai_details", "icon_ai_pt_google"):
        zh = i18n.t("zh", k)
        assert zh and zh != i18n.t("en", k), k
    assert "1024" in i18n.t("zh", "icon_ai_pt_send") and "30" in i18n.t("zh", "icon_ai_pt_train")
    assert i18n.t("zh", "viewers_vs_model", viewers="A", vpct="1%", model="B", mpct="2%") == \
        "真實觀者選擇：A（1%）・模型預測：B（2%）"


def test_optin_card_is_a_heading_and_short_lines():
    html = ui.optin_card("AI analysis", ["one <b>", "two"])
    assert html.count("<li>") == 2 and "&lt;b&gt;" in html and "<h6>AI analysis</h6>" in html


@pytest.mark.parametrize("lang", LANGS)
def test_every_example_names_the_viewers_and_the_model(gallery_app, lang):
    at = gallery_app
    at.run()
    if lang != "en":
        at.radio(key="lang").set_value(lang).run()
    n = len([b for b in at.button if b.key and re.fullmatch(r"ex_\d+", b.key)])
    assert n == 12
    for i in range(n):
        at.button(key=f"ex_{i}").click().run()
        assert not at.exception, at.exception
        lines = [m.value for m in at.markdown if 'class="af-vsline"' in m.value]
        assert len(lines) == 1, (i, lines)
        want = re.escape(escape(i18n.t(lang, "viewers_vs_model", viewers="@", vpct="@", model="@", mpct="@")))
        assert re.search(want.replace("@", r".+?"), lines[0]), lines[0]
        # the model's share matches the result card's big number
        mpct = re.findall(r"(\d+\.\d)%", lines[0])[-1]
        assert any(f"{mpct}%" in m.value and "af-vsline" not in m.value for m in at.markdown), (i, mpct)
        # the gallery card says "Viewers chose"
        prefix = i18n.t(lang, "card_viewers", emotion="\0", pct="").split("\0")[0]
        assert sum(escape(prefix) in m.value for m in at.markdown) >= 1


@pytest.mark.parametrize("lang", LANGS)
def test_optin_is_a_card_with_details_collapsed(gallery_app, monkeypatch, claude, lang):
    at = open_example(with_claude(gallery_app, monkeypatch), lang)
    box = ai_box(at)
    assert len(box) == 1 and box[0].value is False and box[0].label == i18n.t(lang, "icon_ai_opt_in")
    page = html_of(at)
    assert escape(i18n.t(lang, "icon_ai_card_h")) in page
    for k in POINTS:
        assert escape(i18n.t(lang, k)) in page, k
    assert escape(i18n.t(lang, "icon_ai_pt_google")) not in page  # no Vision key
    det = [e for e in at.expander if e.label == i18n.t(lang, "icon_ai_details")]
    assert len(det) == 1 and det[0].proto.expanded is False
    legal = escape(i18n.t(lang, "icon_ai_x_anthropic", model=icon.CLAUDE_MODEL))
    assert any(legal in m.value for m in det[0].markdown)
    assert claude.requests == []
