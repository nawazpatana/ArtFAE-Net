"""Analyse-page UX (2026-12-09), in EN and zh-TW: Level 2's summary card and collapsed sources, Level 3's guided
questions as choices, "Download my interpretation" (PDF and text: what they hold), the upload preview with
"Change image" / "Remove", the gallery's two rows with "Show more", and the footer on every page.

  pytest tests/test_interpretation.py -v
Torch-free: gallery mode, and cloud_live with an example's exact bytes uploaded (its precomputed result, so the
model is never loaded). The PDF checks need fpdf2 (app/requirements.txt); they are skipped without it.
"""
import re
import sys
import zlib
from html import escape
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
import core  # noqa: E402
import guided  # noqa: E402
import i18n  # noqa: E402
import iconography as icon  # noqa: E402
import interpretation as interp  # noqa: E402
import ui  # noqa: E402

EXAMPLES = core.load_examples()
LANGS = ["en", "zh"]
EX = 5  # Modigliani, Portrait of Paul Alexandre (genre: portrait -> the portrait questions)
needs_pdf = pytest.mark.skipif(not interp.pdf_available(), reason="fpdf2 not installed")


def html_of(at):
    return " ".join(m.value for m in at.markdown)


def key_of(i):
    import hashlib
    return hashlib.sha1(Path(EXAMPLES[i]["path"]).read_bytes()).hexdigest()[:10]


def start(monkeypatch, mode="gallery", lang="en"):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    monkeypatch.setenv("APP_MODE", mode)
    st.cache_data.clear()
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=300)
    at.run()
    if lang != "en":
        at.radio(key="lang").set_value(lang).run()
    assert not at.exception, at.exception
    return at


def open_example(monkeypatch, lang, i=EX):
    at = start(monkeypatch, lang=lang)
    at.button(key=f"ex_{i}").click().run()
    assert not at.exception, at.exception
    return at


def pdf_text(data: bytes) -> str:
    """The text of a PDF written by fpdf2 with one embedded font: the 2-byte glyph IDs in the content streams,
    mapped back to Unicode through the font's ToUnicode CMap. Whitespace dropped (lines wrap anywhere)."""
    streams = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        raw = m.group(1)
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            pass
        streams.append(raw)
    cmap = {}
    for s in streams:
        for block in re.findall(rb"beginbfchar(.*?)endbfchar", s, re.S):
            for g, u in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
                cmap[int(g, 16)] = bytes.fromhex(u.decode()).decode("utf-16-be")
    assert cmap, "no ToUnicode CMap"
    out = []
    for s in streams:
        if b"BT" not in s or b"beginbfchar" in s:
            continue
        for lit in re.findall(rb"\((?:[^()\\]|\\.)*\)", s, re.S):
            b = lit[1:-1]
            b = re.sub(rb"\\([0-7]{1,3})", lambda m: bytes([int(m.group(1), 8)]), b)
            b = re.sub(rb"\\(.)", lambda m: {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}.get(
                m.group(1), m.group(1)), b)
            out.append("".join(cmap.get(int.from_bytes(b[i:i + 2], "big"), "�") for i in range(0, len(b) - 1, 2)))
    return re.sub(r"\s+", "", "".join(out))


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s)


# ================================================================ Level 3: the questions as choices
def test_every_guided_question_has_choices_not_sure_and_other_in_both_languages():
    groups = {"general", *icon.GENRE_GROUPS.values()} | {g for _, g in icon._GROUP_PREFIXES}
    assert groups <= set(guided.GROUPS)
    assert set(guided.QUESTIONS) == {q for g in guided.GROUPS for q in guided.question_ids(g)}
    for qid, (many, answers) in guided.QUESTIONS.items():
        assert i18n.t("en", f"icon_q_{qid}") and i18n.t("zh", f"icon_q_{qid}")
        ids = guided.options(qid)
        assert len(ids) == len(set(ids)) and ids[-2:] == [guided.UNSURE, guided.OTHER], qid
        assert 3 <= len(answers) <= 7, qid
        for a in ids:
            en, zh = guided.label(qid, a, "en"), guided.label(qid, a, "zh")
            assert en and zh and en != zh, (qid, a)
            assert re.search(r"[一-鿿]", zh), (qid, a)
        assert isinstance(many, bool)
    assert [guided.label("portrait_2", a, "en") for a in guided.options("portrait_2")] == \
        ["Sitter", "Family", "Institution", "Artist", "Not sure", "Other…"]
    assert [guided.label("portrait_2", a, "zh") for a in guided.options("portrait_2")] == \
        ["像主", "家族", "機構", "藝術家", "不確定", "其他…"]
    assert not guided.multiple("portrait_2") and guided.multiple("portrait_1")


def test_chosen_answers_put_the_typed_text_in_place_of_other():
    assert guided.chosen("portrait_2", None, "", "en") == []
    assert guided.chosen("portrait_2", "family", "", "en") == ["Family"]
    assert guided.chosen("portrait_2", "other", "  A guild  ", "en") == ["Other: A guild"]
    assert guided.chosen("portrait_2", "other", "", "zh") == ["其他…"]
    assert guided.chosen("portrait_1", ["clothing", "other"], "手上的戒指", "zh") == ["服裝", "其他：手上的戒指"]


@pytest.mark.parametrize("lang", LANGS)
def test_level3_shows_choices_other_box_and_the_interpretation_box(monkeypatch, lang):
    at = open_example(monkeypatch, lang)
    k = key_of(EX)
    radio = at.radio(key=f"icon_q_{k}_portrait_2")
    assert radio.options == [guided.label("portrait_2", a, lang) for a in guided.options("portrait_2")]
    assert radio.value is None and radio.horizontal  # nothing chosen for the person
    chips = at.button_group(key=f"icon_q_{k}_portrait_1")
    assert chips.options == [guided.label("portrait_1", a, lang) for a in guided.options("portrait_1")]
    html = html_of(at)
    for qid in guided.question_ids("portrait"):
        assert escape(i18n.t(lang, f"icon_q_{qid}")) in html
    assert escape(i18n.t(lang, "icon_q_one")) in html and escape(i18n.t(lang, "icon_q_many")) in html
    assert not [t for t in at.text_input if t.key and t.key.startswith("icon_qo_")]  # "Other…" not chosen yet
    radio.set_value("other").run()
    other = at.text_input(key=f"icon_qo_{k}_portrait_2")
    assert other.label == i18n.t(lang, "icon_q_other_box")
    assert at.text_area(key=f"icon_note_{k}").label == i18n.t(lang, "icon_l3_box")
    html = html_of(at)  # the own box first, the guided questions collapsed under it
    assert html.index(escape(i18n.t(lang, "icon_l3_private"))) < html.index(escape(i18n.t(lang, "icon_q_portrait_3")))
    q = next(e for e in at.expander if e.label == i18n.t(lang, "icon_q_more"))
    assert q.proto.expanded is False and escape(i18n.t(lang, "icon_q_portrait_3")) in " ".join(x.value for x in q.markdown)


# ================================================================ the download
@pytest.mark.parametrize("lang", LANGS)
def test_download_holds_artwork_levels_answers_and_text(monkeypatch, lang):
    at = open_example(monkeypatch, lang)
    k = key_of(EX)
    at.radio(key=f"icon_q_{k}_portrait_2").set_value("other").run()
    at.text_input(key=f"icon_qo_{k}_portrait_2").input("A dealer friend" if lang == "en" else "朋友兼畫商").run()
    at.button_group(key=f"icon_q_{k}_portrait_1").set_value(["clothing", "unsure"]).run()
    mine = "The elongated face feels calm." if lang == "en" else "拉長的臉讓人感到平靜。"
    at.text_area(key=f"icon_note_{k}").input(mine).run()
    assert not at.exception, at.exception
    rec = at.session_state[f"icon_record_{k}"]
    m = core.load_json("examples/metadata.json")[EXAMPLES[EX]["file"]]
    assert rec.lang == lang and rec.text == mine and rec.footer == i18n.t(lang, "footer")
    assert (i18n.t(lang, "icon_title"), m["title"]) in rec.artwork and (i18n.t(lang, "icon_artist"), m["artist"]) in rec.artwork
    assert (i18n.t(lang, "icon_genre"), i18n.genre(lang, m["genre"])) in rec.artwork
    assert rec.summary == interp.summary_line(lang, m["title"], m["artist"], m["date"], m["style"], m["genre"])
    assert [h for h, _ in rec.level1] == [i18n.t(lang, k) for k in ("icon_l1_palette", "icon_l1_attrs", "icon_l1_expr")]
    assert (i18n.t(lang, "icon_source"), m["source"]) in rec.sources  # the example's metadata page, at least
    q = dict(rec.answers)
    other = "Other: A dealer friend" if lang == "en" else "其他：朋友兼畫商"
    assert q[i18n.t(lang, "icon_q_portrait_2")] == [other]
    assert q[i18n.t(lang, "icon_q_portrait_1")] == [guided.label("portrait_1", "clothing", lang),
                                                    guided.label("portrait_1", "unsure", lang)]
    assert q[i18n.t(lang, "icon_q_portrait_3")] == []
    text = interp.to_text(rec)
    for want in (m["title"], m["artist"], rec.summary, rec.level1[0][1], other, mine, m["source"],
                 i18n.t(lang, "dl_private"), i18n.t(lang, "footer"), i18n.t(lang, "icon_q_portrait_2")):
        assert want in text, want
    assert text.index(i18n.t(lang, "icon_l1_h")) < text.index(i18n.t(lang, "icon_l2_h")) < text.index(i18n.t(lang, "icon_l3_h"))
    labels = [b.label for b in at.download_button]
    if interp.pdf_available():
        assert i18n.t(lang, "dl_pdf") in labels
    assert i18n.t(lang, "dl_txt") in labels


@needs_pdf
@pytest.mark.parametrize("lang", LANGS)
def test_pdf_has_the_same_content_in_the_page_language(lang):
    rec = interp.Record(
        lang=lang, made="2026-12-09",
        artwork=[(i18n.t(lang, "icon_title"), "Portrait of Paul Alexandre"), (i18n.t(lang, "icon_artist"), "Amedeo Modigliani")],
        summary=interp.summary_line(lang, "Portrait of Paul Alexandre", "Amedeo Modigliani", "1909", "Expressionism", "portrait"),
        level1=[(i18n.t(lang, "icon_l1_palette"), "#152A32 49%")],
        facts=[("Amedeo Modigliani, Portrait of Paul Alexandre, 1909", ["Wikidata dates it to 1909.[1]"])],
        sources=[("Wikidata Q139401816", "https://www.wikidata.org/wiki/Q139401816")],
        answers=[(i18n.t(lang, "icon_q_portrait_2"), [guided.label("portrait_2", "family", lang)])],
        text="拉長的臉讓人感到平靜。 The face is calm. " * 30, footer=i18n.t(lang, "footer"))
    data = interp.to_pdf(rec)
    assert data.startswith(b"%PDF-") and len(data) < 400_000  # the font is subset, not embedded whole
    got = pdf_text(data)
    for want in (i18n.t(lang, "dl_title"), "Portrait of Paul Alexandre", rec.summary, "#152A32 49%",
                 "Wikidata dates it to 1909.[1]", "https://www.wikidata.org/wiki/Q139401816",
                 i18n.t(lang, "icon_q_portrait_2"), guided.label("portrait_2", "family", lang), rec.text,
                 i18n.t(lang, "dl_private"), i18n.t(lang, "footer"), i18n.t(lang, "icon_sources_h")):
        assert squash(want) in got, want
    assert "�" not in got  # every glyph maps back to its character


def test_file_names_are_safe():
    assert interp.file_name("amedeo-modigliani_portrait-of-paul-alexandre-1909", "pdf") == \
        "artfae_interpretation_amedeo-modigliani_portrait-of-paul-alexandre-1909.pdf"
    assert interp.file_name("../../etc/passwd", "txt") == "artfae_interpretation_etc-passwd.txt"
    assert interp.file_name("", "txt") == "artfae_interpretation_image.txt"


@pytest.mark.parametrize("lang", LANGS)
def test_without_fpdf2_only_the_text_file_is_offered(monkeypatch, lang):
    monkeypatch.setattr(interp, "pdf_available", lambda: False)
    at = open_example(monkeypatch, lang)
    labels = [b.label for b in at.download_button]
    assert i18n.t(lang, "dl_txt") in labels and i18n.t(lang, "dl_pdf") not in labels
    assert i18n.t(lang, "dl_no_pdf") in [c.value for c in at.caption]


@pytest.mark.parametrize("lang", LANGS)
def test_nothing_is_stored_note_stays(monkeypatch, lang):
    at = open_example(monkeypatch, lang)
    html = html_of(at)
    assert f'<span class="af-private">{escape(i18n.t(lang, "icon_l3_private"))}</span>' in html
    if lang == "en":
        assert i18n.t(lang, "icon_l3_private") == "Nothing is stored on the server. Only you can see it."
    else:
        assert "只有您看得到" in i18n.t(lang, "icon_l3_private") and "伺服器" in i18n.t(lang, "icon_l3_private")


# ================================================================ Level 2: summary card first, sources collapsed
@pytest.mark.parametrize("lang", LANGS)
def test_level2_opens_with_a_status_card(monkeypatch, lang):
    """The top card: title, artist · date and one status badge, nothing else (no style chips, no summary line)."""
    at = open_example(monkeypatch, lang)
    m = core.load_json("examples/metadata.json")[EXAMPLES[EX]["file"]]
    card = ui.status_card(m["title"], f'{m["artist"]} · {i18n.date(lang, m["date"])}',
                          i18n.t(lang, "icon_badge_matched"), "matched")
    html = html_of(at)
    assert card in html
    assert html.index(card) > html.index(escape(i18n.t(lang, "icon_l2_h")))
    assert html.count('class="af-badge ') == 1 and 'class="af-sumtag"' not in html
    # the honesty notes stay, shorter, as small captions
    for k in ("icon_l2_note",):
        assert ui.caption(i18n.t(lang, k)) in html
        assert len(i18n.t(lang, k)) < 100
    assert len(i18n.t(lang, "icon_ai_x_template")) < (160 if lang == "en" else 80)


def test_summary_line_in_both_languages():
    assert interp.summary_line("en", "Rabbit and Copper Pot", "Jean-Baptiste-Siméon Chardin", "c. 1735", "Rococo",
                               "still life") == \
        "Rabbit and Copper Pot: a still life by Jean-Baptiste-Siméon Chardin from c. 1735, in the Rococo style."
    assert interp.summary_line("zh", "Rabbit and Copper Pot", "Jean-Baptiste-Siméon Chardin", "c. 1735", "Rococo",
                               "still life") == "《Rabbit and Copper Pot》是 Jean-Baptiste-Siméon Chardin 約於 1735 年創作的靜物畫，屬洛可可風格。"
    assert interp.summary_line("en") == "An artwork."


@pytest.mark.parametrize("lang", LANGS)
def test_sources_are_a_short_numbered_list_under_the_sentences(monkeypatch, lang):
    from test_iconography import fake_web
    monkeypatch.setattr(icon, "http_get", fake_web([]))
    monkeypatch.setenv("ICON_SOURCES", "on")
    at = open_example(monkeypatch, lang)
    html = html_of(at)
    depicts = escape(i18n.t(lang, "icon_s_depicts", v="Paul Alexandre"))
    assert depicts in html
    m = re.search(r'<div class="af-srch">([^<]+)</div><ol class="af-srclist">(.*?)</ol>', html)
    assert m and m.group(1) == escape(i18n.t(lang, "icon_sources_h"))
    numbers = [int(n) for n in re.findall(r'<li value="(\d+)">', m.group(2))]
    assert numbers == list(range(1, len(numbers) + 1)) and 2 <= len(numbers) <= 6
    cited = {int(n) for n in re.findall(r'<sup>(?:<a [^>]+>(\d+)</a>,?)+</sup>', html[:m.start()])}
    assert cited <= set(numbers)  # every superscript number is in the list
    assert html.index(depicts) < m.start()  # sentences first, then their sources
    rec = at.session_state[f"icon_record_{key_of(EX)}"]
    assert rec.facts and any("Paul Alexandre" in s for _, lines in rec.facts for s in lines)
    assert "https://www.wikidata.org/wiki/Q139401816" in {u for _, u in rec.sources}


# ================================================================ upload: preview with "Change image" and "Remove"
@pytest.mark.parametrize("lang", LANGS)
def test_upload_is_replaced_by_its_preview_with_change_and_remove(monkeypatch, lang):
    import gallery
    at = start(monkeypatch, "cloud_live", lang)
    up = Path(EXAMPLES[EX]["path"]).read_bytes()
    assert gallery.has(up)  # the precomputed result: the model is not loaded
    at.file_uploader(key="upload").set_value(("my photo.jpg", up, "image/jpeg")).run()
    assert not at.exception, at.exception
    assert len(at.get("file_uploader")) == 0  # the upload box is gone
    html = html_of(at)
    assert 'class="af-upthumb" src="data:image/jpeg;base64,' in html and escape("my photo.jpg") in html
    assert at.button(key="upload_change").label == i18n.t(lang, "upload_change_btn")
    assert at.button(key="upload_remove").label == i18n.t(lang, "upload_remove")
    assert escape(i18n.t(lang, "showing_upload", name="my photo.jpg")) in html
    at.button(key="upload_change").click().run()  # an empty uploader; the current image and its results stay
    assert len(at.get("file_uploader")) == 1 and at.button(key="upload_cancel")
    assert escape(i18n.t(lang, "showing_upload", name="my photo.jpg")) in html_of(at)
    at.button(key="upload_cancel").click().run()
    assert len(at.get("file_uploader")) == 0 and at.button(key="upload_remove")
    at.button(key="upload_change").click().run()
    other = Path(EXAMPLES[2]["path"]).read_bytes()
    at.file_uploader(key="upload_1").set_value(("second.jpg", other, "image/jpeg")).run()
    assert not at.exception, at.exception
    assert escape(i18n.t(lang, "showing_upload", name="second.jpg")) in html_of(at)
    at.button(key="upload_remove").click().run()
    assert len(at.get("file_uploader")) == 1 and '<img class="af-upthumb"' not in html_of(at)
    assert "upload_file" not in at.session_state and not [c for c in at.get("plotly_chart")]  # back to the gallery


def test_picking_an_example_drops_the_upload(monkeypatch):
    at = start(monkeypatch, "cloud_live")
    at.file_uploader(key="upload").set_value(("a.jpg", Path(EXAMPLES[EX]["path"]).read_bytes(), "image/jpeg")).run()
    at.button(key="ex_2").click().run()
    assert "upload_file" not in at.session_state and len(at.get("file_uploader")) == 1
    assert escape(i18n.t("en", "showing_upload", name="a.jpg")) not in html_of(at)


# ================================================================ gallery: two rows, then "Show more"
def test_gallery_shows_two_rows_then_show_more(monkeypatch):
    at = start(monkeypatch)
    n = len(EXAMPLES)
    assert n == 12
    toggle = at.button(key="gallery_toggle")
    assert toggle.label == i18n.t("en", "gallery_more")
    html = html_of(at)
    # 12 fit in 2 rows of 6 (wide): the button is hidden there by CSS, shown at 3 and 2 per row
    assert "@container afgal (min-width: 880px) { .st-key-gallery_more { display: none; } }" in html
    assert "(min-width: 420px)" not in html.split("<style>@container")[-1]
    css = re.sub(r"\s+", " ", ui.css("light"))
    for nth, cond in (("n+5", "(max-width: 419.98px)"), ("n+7", "(min-width: 420px) and (max-width: 879.98px)"),
                      ("n+13", "(min-width: 880px)")):
        assert f"@container afgal {cond} {{ .st-key-gallery_wrap_less .st-key-gallery > div:nth-child({nth}) " \
               f"{{ display: none !important; }} }}" in css
    for cols, cond in ((3, "(min-width: 420px)"), (6, "(min-width: 880px)")):
        assert f"@container afgal {cond} {{ .st-key-gallery {{ grid-template-columns: repeat({cols}, minmax(0, 1fr));" in css
    toggle.click().run()
    assert at.button(key="gallery_toggle").label == i18n.t("en", "gallery_less")
    at.button(key="gallery_toggle").click().run()
    assert at.button(key="gallery_toggle").label == i18n.t("en", "gallery_more")
    few = next(e for e in core.EMOTIONS if 0 < sum(x["annotator_top"] == e for x in EXAMPLES) <= 4)
    at.button_group(key="gallery_pick").set_value(few).run()
    assert not [b for b in at.button if b.key == "gallery_toggle"]  # 4 or fewer: 2 rows at every width


# ================================================================ footer on every page
@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("page", ["analyse", "compare", "about"])
def test_footer_on_every_page(monkeypatch, lang, page):
    at = start(monkeypatch, lang=lang)
    at.radio(key="page").set_value(page).run()
    assert not at.exception, at.exception
    assert html_of(at).count(ui.footer(i18n.t(lang, "footer"))) == 1


def test_footer_wording():
    assert i18n.t("en", "footer") == ("Developed by Nawazish Hussain · Supervisor: Assoc. Prof. Shih-Yun Lu · Department of "
                                      "Digital Content and Technology, National Taichung University of Education")
    assert i18n.t("zh", "footer") == "開發者：Nawazish Hussain · 指導教授：Shih-Yun Lu 副教授 · 國立臺中教育大學 數位內容科技學系"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if "Department of Digital Content and Technology" in readme:  # the department as the README gives it
        assert "Department of Digital Content and Technology" in i18n.t("en", "footer")


def test_download_reads_answers_and_text_as_they_are_at_the_click():
    """A text box commits as the download button is pressed: the value arrives with the rerun the click starts, a
    moment later. interp.latest waits for that rerun (the run counter) and then reads the session's values."""
    import threading
    import time
    rec = interp.Record(lang="en", made="2026-12-09", text="old",
                        answers=[(i18n.t("en", "icon_q_portrait_2"), [])], footer=i18n.t("en", "footer"))
    state = {"af_run": 7, "note": "old", "q2": None}
    questions = [(i18n.t("en", "icon_q_portrait_2"), "portrait_2", "q2", "q2o")]

    def rerun():  # the click's rerun: the new values, then the next run
        time.sleep(0.15)
        state.update(note="typed just before the click", q2="other", q2o="A guild")
        state["af_run"] = 8
    threading.Thread(target=rerun).start()
    t = time.monotonic()
    got = interp.latest(rec, lambda k, d=None: state.get(k, d), "note", questions, "af_run", 7)
    assert 0.1 < time.monotonic() - t < 0.6
    assert got.text == "typed just before the click" and got.answers == [(questions[0][0], ["Other: A guild"])]
    assert rec.text == "old"  # the record itself is not changed
    t = time.monotonic()  # no rerun coming: waits at most `wait`, then reads what is there
    again = interp.latest(rec, lambda k, d=None: state.get(k, d), "note", questions, "af_run", 8, wait=0.2)
    assert time.monotonic() - t < 0.5 and again.text == "typed just before the click"
