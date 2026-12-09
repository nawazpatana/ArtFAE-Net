"""'Download my interpretation' (torch-free): the artwork, the Level 1 summary, the Level 2 sources, the chosen
answers to the guided questions and the person's own text, as a PDF (fpdf2 with Noto Sans TC, so English and
Traditional Chinese both render) or plain text.

Nothing here touches the disk or the network: the file is built in memory, in the person's session, and handed to
their browser. Without fpdf2 (pdf_available() False) the app offers the text file only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import i18n

FONT = Path(__file__).resolve().parent / "assets" / "fonts" / "NotoSansTC-Regular.otf"


@dataclass
class Record:
    lang: str
    made: str                                       # the date, YYYY-MM-DD
    artwork: list = field(default_factory=list)     # [(label, value)]
    summary: str = ""                               # the one-line "what this is"
    level1: list = field(default_factory=list)      # [(label, text)]
    facts: list = field(default_factory=list)       # [(heading, [sentence with its [n] references])]
    sources: list = field(default_factory=list)     # [(title, url)], numbered from 1 in this order
    answers: list = field(default_factory=list)     # [(question, [chosen answer labels])]
    text: str = ""                                  # the person's interpretation
    footer: str = ""


def summary_line(lang: str, title: str = "", artist: str = "", year: str = "", style: str = "", genre: str = "") -> str:
    """One plain sentence: what the work is, who made it, when, in which style. Empty parts are left out.
    style and genre as WikiArt writes them (English); translated here for zh-TW."""
    zh = lang == "zh"
    if zh:
        kind = i18n.genre("zh", genre) if genre else "作品"
        who = f" {artist} " if artist else ""
        if year.startswith("c. "):  # 'c. 1657' -> 約於 1657 年
            when = f"約於 {i18n.date('zh', year[3:])} 年"
        else:
            when = f"於 {i18n.date('zh', year)} 年" if year else ""
        sty = f"，屬{i18n.style('zh', style)}風格" if style else ""
        name = f"《{title}》是" if title else "這是"
        return re.sub(r"\s+", " ", f"{name}{who}{when}創作的{kind}{sty}。").replace("是 於", "是於")
    noun = GENRE_PHRASE.get(genre, f"a {genre}" if genre else "an artwork")
    parts = [f"{title}: {noun}" if title else noun[:1].upper() + noun[1:]]
    if artist:
        parts.append(f"by {artist}")
    if year:
        parts.append(f"from {year}")
    s = " ".join(parts)
    return s + (f", in the {style} style." if style else ".")


GENRE_PHRASE = {"genre painting": "a scene of everyday life (genre painting)", "illustration": "an illustration",
                "portrait": "a portrait", "self-portrait": "a self-portrait", "religious painting": "a religious painting",
                "sketch and study": "a sketch or study", "still life": "a still life", "landscape": "a landscape",
                "mythological painting": "a mythological painting", "history painting": "a history painting"}


def headings(lang: str) -> dict:
    h = {k: i18n.t(lang, f"dl_{k}") for k in ("title", "artwork", "answers", "text", "none", "private")}
    return h | {"level1": i18n.t(lang, "icon_l1_h"), "level2": i18n.t(lang, "icon_l2_h"),
                "level3": i18n.t(lang, "icon_l3_h"), "sources": i18n.t(lang, "icon_sources_h")}


def to_text(rec: Record) -> str:
    h = headings(rec.lang)
    sep = "：" if rec.lang == "zh" else ": "
    out = [h["title"], rec.made, ""]
    out += [h["artwork"]] + [f"{k}{sep}{v}" for k, v in rec.artwork] + [""]
    if rec.summary:
        out += [rec.summary, ""]
    out += [h["level1"]] + [f"{k}{sep}{v}" for k, v in rec.level1] + [""]
    out += [h["level2"]]
    for head, lines in rec.facts:
        out += [head] + [f"  {s}" for s in lines]
    if not rec.facts:
        out.append(h["none"])
    out += ["", h["sources"]] + [f"[{i}] {t}" + (f" {u}" if u else "") for i, (t, u) in enumerate(rec.sources, 1)]
    if not rec.sources:
        out.append(h["none"])
    out += ["", h["level3"], h["answers"]]
    for q, chosen in rec.answers:
        out += [f"- {q}", f"  {(('、' if rec.lang == 'zh' else '; ').join(chosen)) or h['none']}"]
    out += ["", h["text"], rec.text.strip() or h["none"], "", h["private"], rec.footer]
    return "\n".join(out).rstrip() + "\n"


def latest(rec: Record, get, note_key: str, questions: list, run_key: str = "", run: int = 0, wait: float = 0.6,
           step: float = 0.05) -> Record:
    """The record with the person's answers and text as they are now, read at click time through get(key, default).

    A text box commits its value when it loses focus, and that happens as the download button is pressed, so the
    value arrives with the rerun the click itself starts, a moment after the click. First wait (at most `wait`
    seconds) for that rerun to begin, seen as get(run_key) > run, then read. questions: [(question text, question
    id, choice widget key, "Other…" text key)]."""
    import dataclasses
    import time
    import guided
    if run_key:
        end = time.monotonic() + wait
        while time.monotonic() < end and (get(run_key, run) or 0) <= run:
            time.sleep(step)
    answers = [(q, guided.chosen(qid, get(k, None), get(ko, "") or "", rec.lang)) for q, qid, k, ko in questions]
    return dataclasses.replace(rec, text=get(note_key, rec.text) or "", answers=answers)


def pdf_available() -> bool:
    """fpdf2 installed and the font present. find_spec, not import: fpdf2 and fontTools load only when a PDF is
    actually made (the click), which keeps them out of the app's memory otherwise."""
    import importlib.util
    return importlib.util.find_spec("fpdf") is not None and FONT.exists()


def to_pdf(rec: Record) -> bytes:
    """A4, Noto Sans TC (regular only: headings are larger and coloured, not bold). Raises ImportError without fpdf2."""
    from fpdf import FPDF
    h = headings(rec.lang)
    sep = "：" if rec.lang == "zh" else ": "
    pdf = FPDF(format="A4")
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, margin=16)
    pdf.set_title(h["title"])
    pdf.set_creator("ArtFAE-Net")
    pdf.add_font("NotoTC", fname=str(FONT))
    pdf.add_page()

    def para(text, size=10.5, colour=(30, 30, 30), gap=1.2, indent=0):
        pdf.set_font("NotoTC", size=size)
        pdf.set_text_color(*colour)
        pdf.set_x(pdf.l_margin + indent)
        pdf.multi_cell(pdf.epw - indent, size * 0.5, text, align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(gap)

    def head(text):
        pdf.ln(2)
        para(text, size=13, colour=(122, 74, 40), gap=1.5)

    para(h["title"], size=17, colour=(20, 20, 20), gap=0.5)
    para(rec.made, size=9.5, colour=(110, 110, 110), gap=2)
    head(h["artwork"])
    for k, v in rec.artwork:
        para(f"{k}{sep}{v}")
    if rec.summary:
        para(rec.summary, colour=(70, 70, 70))
    head(h["level1"])
    for k, v in rec.level1:
        para(f"{k}{sep}{v}")
    head(h["level2"])
    for title, lines in rec.facts:
        para(title, size=11, colour=(20, 20, 20), gap=0.6)
        for s in lines:
            para(s, indent=4, gap=0.6)
    if not rec.facts:
        para(h["none"], colour=(110, 110, 110))
    head(h["sources"])
    for i, (t, u) in enumerate(rec.sources, 1):
        para(f"[{i}] {t}" + (f"\n{u}" if u else ""), size=9.5, colour=(70, 70, 70), gap=0.8)
    if not rec.sources:
        para(h["none"], colour=(110, 110, 110))
    head(h["level3"])
    para(h["answers"], size=11, colour=(20, 20, 20), gap=0.6)
    for q, chosen in rec.answers:
        para(q, gap=0.3)
        para((("、" if rec.lang == "zh" else "; ").join(chosen)) or h["none"], indent=4, colour=(122, 74, 40), gap=1)
    para(h["text"], size=11, colour=(20, 20, 20), gap=0.6)
    para(rec.text.strip() or h["none"])
    pdf.ln(4)
    para(h["private"], size=9, colour=(110, 110, 110), gap=0.5)
    para(rec.footer, size=9, colour=(110, 110, 110))
    return bytes(pdf.output())


def file_name(ident: str, ext: str) -> str:
    """'artfae_interpretation_<artwork slug or image hash>.<ext>', safe on every system."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", ident).strip("-.")[:60] or "image"
    return f"artfae_interpretation_{safe}.{ext}"
