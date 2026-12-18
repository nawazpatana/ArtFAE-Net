"""Artist fallback: an upload the index does not identify, but at least 4 of its 5 most similar distinct works (each
with similarity >= 0.85) are by one artist, shows "Probably by <artist> (not verified)" with the artist's Wikipedia
and Wikidata pages as sources; anything else keeps "Not identified". English and Traditional Chinese. All web and
model requests are faked.

  artfae_demo/.venv/bin/python -m pytest tests/test_artist_guess.py -v
"""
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
from test_ai_identification import badge, level2, how_of, needs_clip, upload_app  # noqa: E402,F401
from test_iconography import claude, no_real_network  # noqa: E402,F401

LANGS = ["en", "zh"]
E = "http://www.wikidata.org/entity/"


def row(artist_slug, title, score, artist=None):
    return {"artwork_id": f"Post_Impressionism/{artist_slug}_{title}", "title": title.replace("-", " ").title(),
            "artist": artist or artist_slug.replace("-", " ").title(), "year": "", "style": "Post Impressionism",
            "score": score}


MAN = "abraham-manievich"
FOUR_OF_FIVE = [row(MAN, "camden-1923", 0.90), row("david-burliuk", "autumn-forest", 0.89),
                row(MAN, "snow-covered-street", 0.88), row(MAN, "town-street", 0.87),
                row(MAN, "birch-trees-1911", 0.86)]


def test_four_of_the_top_five_by_one_artist():
    assert (icon.ARTIST_TOP, icon.ARTIST_SHARED, icon.ARTIST_MIN) == (5, 4, 0.85)
    g = icon.artist_guess(FOUR_OF_FIVE)
    assert g["artist"] == "Abraham Manievich" and g["artist_slug"] == MAN and (g["n"], g["of"]) == (4, 5)
    assert [w["title"] for w in g["works"]] == ["Camden 1923", "Snow Covered Street", "Town Street", "Birch Trees 1911"]


def test_three_of_five_is_no_guess():
    rows = FOUR_OF_FIVE[:4] + [row("y", "b", 0.86)]
    assert icon.artist_guess(rows) is None


def test_a_work_below_085_does_not_count():
    rows = [*FOUR_OF_FIVE[:4], row(MAN, "birch-trees-1911", 0.84)]
    assert icon.artist_guess(rows) is None
    rows[4] = row(MAN, "birch-trees-1911", 0.85)  # exactly the minimum counts
    assert icon.artist_guess(rows)["n"] == 4


def test_only_the_top_five_count():
    rows = [row(MAN, "a", 0.95), row(MAN, "b", 0.94), row(MAN, "c", 0.93), row("y", "d", 0.92), row("z", "e", 0.91),
            row(MAN, "f", 0.90)]  # the 6th would be the 4th Manievich
    assert icon.artist_guess(rows) is None


def _index(tmp_path, sims, slugs):
    """An index whose rows have exactly these cosine similarities to the query e0 (orthogonal remainders)."""
    n = len(sims)
    E_ = np.zeros((n, 768), np.float32)
    for i, s in enumerate(sims):
        E_[i, 0], E_[i, 1 + i] = s, np.sqrt(1 - s * s)
    rows = [{"artwork_id": f"S/{a}_w{i}", "artist": a.title(), "title": f"W{i}", "year": "", "style": "S"}
            for i, a in enumerate(slugs)]
    icon.save_index(tmp_path / "i.npz", E_, rows, "clip@x")
    q = np.zeros(768, np.float32); q[0] = 1
    return icon.load_index(tmp_path / "i.npz"), q


def test_match_reports_the_guess_only_when_not_identified(tmp_path):
    idx, q = _index(tmp_path, [0.90, 0.89, 0.88, 0.87, 0.86, 0.5], ["man", "man", "x", "man", "man", "y"])
    m = icon.match(idx, q, 0.95)
    assert not m["recognised"] and len(m["neighbours"]) == icon.NEIGHBOURS  # Level 2's similar works: unchanged
    assert m["artist_guess"]["artist_slug"] == "man" and m["artist_guess"]["n"] == 4
    assert icon.match(idx, q, 0.85, 0.0)["artist_guess"] is None  # identified: no guess


def artist_web(calls, zh=True, found=True):
    def get(url, params=None):
        q = (params or {}).get("query", "")
        calls.append((url, q))
        if url == icon.WIKIDATA_SPARQL and f'P6002 "{MAN}"' in q and "schema:about" in q and found:
            b = {"c": {"value": E + "Q1978510"}, "l": {"value": "Abraham A. Manievich"},
                 "en": {"value": "https://en.wikipedia.org/wiki/Abraham_A._Manievich"}}
            if zh:
                b["zh"] = {"value": "https://zh.wikipedia.org/wiki/%E6%9B%BC"}
            return {"results": {"bindings": [b]}}
        return {"results": {"bindings": []}}
    return get


def test_artist_page_by_wikiart_artist_id():
    icon.clear_source_cache()
    calls = []
    p = icon.artist_page(MAN, artist_web(calls))
    assert p == {"qid": "Q1978510", "label": "Abraham A. Manievich", "wikidata": "https://www.wikidata.org/wiki/Q1978510",
                 "enwiki": "https://en.wikipedia.org/wiki/Abraham_A._Manievich",
                 "zhwiki": "https://zh.wikipedia.org/wiki/%E6%9B%BC"}
    assert icon.artist_page(MAN, artist_web(calls)) == p and len(calls) == 1  # remembered
    icon.clear_source_cache()
    assert icon.artist_page(MAN, artist_web([], found=False)) is None
    assert icon.artist_page('x" } ?c ?d {', artist_web([])) is None  # not a WikiArt artist ID: no query


def guess_ident(rows):
    return {"recognised": False, "score": rows[0]["score"], "artwork": None, "next": rows[1],
            "gap": rows[0]["score"] - rows[1]["score"], "reason": "threshold", "neighbours": rows[:3],
            "artist_guess": icon.artist_guess(rows)}


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_app_shows_the_artist_guess_with_wikipedia_and_wikidata(upload_app, claude, lang):
    icon.clear_source_cache()
    at, _ = upload_app(guess_ident(FOUR_OF_FIVE), lang, opt_in=False, wrap=lambda get: artist_web([]))
    html, how = level2(at), how_of(at, lang)
    t = lambda k, **kw: escape(i18n.t(lang, k, **kw))  # noqa: E731
    assert f"<h5>{t('icon_artist_guess', artist='Abraham Manievich')}</h5>" in html
    assert badge(lang, "artist") in html and badge(lang, "none") not in html
    assert t("icon_artist_line", n=4, of=5, min="0.85", artist="Abraham Manievich") in html
    wp = "https://zh.wikipedia.org/zh-tw/%E6%9B%BC" if lang == "zh" else "https://en.wikipedia.org/wiki/Abraham_A._Manievich"
    assert wp in html and "https://www.wikidata.org/wiki/Q1978510" in html
    assert t("icon_artist_src_wd", artist="Abraham Manievich", qid="Q1978510") in html
    assert t("icon_artist_how", n=4, of=5, min="0.85", artist="Abraham Manievich") in how
    assert "Camden 1923 (0.900)" in how
    assert t("icon_nr_line") not in html
    rec = next(v for k, v in at.session_state._state.filtered_state.items() if k.startswith("icon_record_"))
    assert dict(rec.artwork)[i18n.t(lang, "dl_ident")] == i18n.t(lang, "icon_artist_guess", artist="Abraham Manievich")


@needs_clip
def test_app_zh_without_a_chinese_article_links_the_english_one(upload_app, claude):
    icon.clear_source_cache()
    at, _ = upload_app(guess_ident(FOUR_OF_FIVE), "zh", opt_in=False, wrap=lambda get: artist_web([], zh=False))
    assert "https://en.wikipedia.org/wiki/Abraham_A._Manievich" in level2(at)


@needs_clip
def test_app_wikidata_down_links_the_wikiart_artist_page(upload_app, claude):
    icon.clear_source_cache()

    def down(get):
        def g(url, params=None):
            raise ConnectionError("offline")
        return g
    at, _ = upload_app(guess_ident(FOUR_OF_FIVE), "en", opt_in=False, wrap=down)
    html = level2(at)
    assert badge("en", "artist") in html and f"https://www.wikiart.org/en/{MAN}" in html


@needs_clip
@pytest.mark.parametrize("lang", LANGS)
def test_app_without_a_shared_artist_keeps_not_identified(upload_app, claude, lang):
    rows = FOUR_OF_FIVE[:4] + [row("y", "b", 0.86)]  # 3 of 5: no longer enough
    at, _ = upload_app(guess_ident(rows), lang, opt_in=False, wrap=lambda get: artist_web([]))
    html = level2(at)
    assert badge(lang, "none") in html and badge(lang, "artist") not in html
    assert escape(i18n.t(lang, "icon_nr_line")) in html
    assert escape(i18n.t(lang, "icon_artist_guess", artist="Abraham Manievich")) not in html
