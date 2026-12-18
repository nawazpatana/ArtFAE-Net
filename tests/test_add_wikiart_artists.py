"""scripts/add_wikiart_artists.py: robots.txt and the delay are obeyed, the artist listing is read page by page, and
the merge never adds a work twice (same slug, same title, or the same picture), but replaces a 256 x 256 copy by
the full-size image. No network: every request is faked.

  artfae_demo/.venv/bin/python -m pytest tests/test_add_wikiart_artists.py -v
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "scripts" / "add_wikiart_artists.py").exists():
    pytest.skip("scripts are not in the app bundle", allow_module_level=True)
sys.path.insert(0, str(ROOT / "scripts"))
import add_wikiart_artists as add  # noqa: E402

A = "abraham-manievich"


class Clock:
    def __init__(self):
        self.t, self.slept = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(round(s, 3))
        self.t += s


def test_robots_txt_and_delay():
    clock, got = Clock(), []
    f = add.Fetcher(2.0, opener=lambda u: got.append(u) or b"ok", sleep=clock.sleep, clock=clock,
                    robots_txt="User-agent: *\nDisallow: /private\nCrawl-delay: 3\n")
    assert f.delay == 3.0  # robots.txt asks more than --delay
    assert f.get("https://www.wikiart.org/en/a") == b"ok"
    f.get("https://www.wikiart.org/en/b")
    assert clock.slept == [3.0] and len(got) == 2
    with pytest.raises(PermissionError):
        f.get("https://www.wikiart.org/private/x")
    assert len(got) == 2  # the disallowed URL was never requested


def page(n, total, items):
    return json.dumps({"AllPaintingsCount": total, "Paintings": [
        {"title": t, "year": y, "artistName": "Abraham Manievich", "paintingUrl": f"/en/{A}/{s}",
         "image": f"https://uploads1.wikiart.org/images/{A}/{s}.jpg!Large.jpg"} for s, t, y in items]}).encode()


def test_listing_is_read_page_by_page_and_cached(tmp_path):
    pages = {1: page(1, 3, [("camden-1923", "Camden", "1923"), ("town-street", "Town Street", "")]),
             2: page(2, 3, [("town-street", "Town Street", ""), ("birch-trees-1911", "Birch Trees", "1911")])}
    asked = []

    def get(url):
        asked.append(url)
        return pages[int(url.split("page=")[1].split("&")[0])]
    works = add.artist_works(A, get, tmp_path)
    assert [w["slug"] for w in works] == ["camden-1923", "town-street", "birch-trees-1911"]
    assert works[0] == {"slug": "camden-1923", "title": "Camden", "year": "1923", "artist": "Abraham Manievich",
                        "url": f"https://www.wikiart.org/en/{A}/camden-1923",
                        "image": f"https://uploads1.wikiart.org/images/{A}/camden-1923.jpg"}  # full size
    assert len(asked) == 2
    assert add.artist_works(A, get, tmp_path) == works and len(asked) == 2  # resumed from the cache


def test_page_style():
    assert add.page_style('<a href="/en/paintings-by-style/expressionism">Expressionism</a>') == "Expressionism"
    assert add.page_style("<p>none</p>") == ""


def unit(i, n=8):
    e = np.zeros(n, np.float32)
    e[i] = 1
    return e


def test_merge_without_duplicates_and_upgrades_low_res_copies():
    rows = [{"artwork_id": f"Fauvism/{A}_camden-1923", "artist": "Abraham Manievich", "title": "Camden",
             "url": "", "source": "artemis"},
            {"artwork_id": f"Expressionism/{A}_destruction-of-the-ghetto-kiev-1919", "title": "Destruction of the Ghetto, Kiev",
             "artist": "Abraham Manievich", "url": "u", "source": "wikiart"},
            {"artwork_id": f"Post_Impressionism/{A}_unknown-title", "title": "Unknown Title", "artist": "Abraham Manievich",
             "url": "", "source": "artemis"}]
    E = np.stack([unit(0), unit(1) * 0.9 + unit(7) * np.sqrt(1 - 0.81), unit(2)])
    low = {rows[1]["artwork_id"]}
    W = lambda s, t, y="": {"slug": s, "title": t, "year": y, "artist": "Abraham Manievich",  # noqa: E731
                            "url": f"https://www.wikiart.org/en/{A}/{s}", "style": "Expressionism"}
    works = [W("camden-1923", "Camden", "1923"),                                # same slug: skipped
             W("destruction-of-the-ghetto-kiev-1919", "Destruction of the Ghetto, Kiev", "1919"),  # 256 px: upgraded
             W("winter-landscape-with-a-church", "Winter Landscape with a Church", "1905"),  # same picture: skipped
             W("new-work", "New Work"), W("new-work-1", "New Work")]              # new; the 2nd is the same title
    embs = np.stack([unit(0), unit(1), unit(2), unit(4), unit(5)])
    out, E2, rep = add.merge(rows, E, low, works, embs, A, 0.95)
    assert rep["upgraded"] == ["destruction-of-the-ghetto-kiev-1919"]
    assert rep["added"] == ["new-work"]
    assert [s for s, _ in rep["skipped"]] == ["camden-1923", "winter-landscape-with-a-church", "new-work-1"]
    assert len(out) == 4 and E2.shape == (4, 8)
    assert np.allclose(E2[1], unit(1)) and out[1]["url"].endswith("destruction-of-the-ghetto-kiev-1919")
    new = out[3]
    assert new["artwork_id"] == f"Expressionism/{A}_new-work" and new["source"] == "wikiart" and new["n_votes"] == ""
