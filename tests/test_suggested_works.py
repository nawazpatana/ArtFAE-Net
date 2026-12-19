"""Works viewers identify with "Know the artwork?" links: the app writes each to the server log once, as
"SUGGESTED_EXTRA_WORK {json}" (link, Wikidata ID, artist, title, date, image URL from Wikidata, in_index), and
scripts/import_suggested_works.py reads pasted log text into scripts/extra_works.csv (valid rows only, no
duplicates, never a work already in the index). No network: Wikidata and the link are faked.

  artfae_demo/.venv/bin/python -m pytest tests/test_suggested_works.py -v
"""
import json
import logging
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tests"), str(ROOT / "scripts")]
import iconography as icon  # noqa: E402

HAVE_SCRIPTS = (ROOT / "scripts" / "import_suggested_works.py").exists()
needs_scripts = pytest.mark.skipif(not HAVE_SCRIPTS, reason="scripts are not in the app bundle")

QID, CREATOR = "Q1001", "Q1002"
FILE = "Abraham Manievich. Self-Portrait (1924).jpg"
LINK = "https://en.wikipedia.org/wiki/Self-Portrait_%28Manievich%29"
ART = {"identified_by": "link", "found_url": LINK, "found_kind": "wikipedia", "title": "Self-Portrait",
       "artist": "Abraham Manievich", "year": "1924", "link_qid": QID, "qid": QID}


def entity(p18=FILE, year="1924"):
    claims = {"P170": [{"mainsnak": {"datavalue": {"value": {"id": CREATOR}}}}]}
    if year:
        claims["P571"] = [{"mainsnak": {"datavalue": {"value": {"time": f"+{year}-00-00T00:00:00Z"}}}}]
    if p18:
        claims["P18"] = [{"mainsnak": {"datavalue": {"value": p18}}}]
    return {"labels": {"en": {"value": "Self-Portrait"}}, "claims": claims}


def wd_get(calls=None, **kw):
    def get(url, params=None):
        (calls if calls is not None else []).append((url, params))
        assert url == icon.WIKIDATA_API and params["action"] == "wbgetentities" and params["ids"] == QID
        return {"entities": {QID: entity(**kw)}}
    return get


class Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture
def logged():
    h = Lines()
    lg = logging.getLogger("artfae.suggest")
    old = lg.level
    lg.setLevel(logging.INFO)
    lg.addHandler(h)
    icon.clear_suggested()
    yield h.lines
    lg.removeHandler(h)
    lg.setLevel(old)


def row_of(line):
    tag, _, js = line.partition(" ")
    assert tag == icon.SUGGEST_TAG
    return json.loads(js)


# ---------------------------------------------------------------- the log line
def test_commons_page():
    assert icon.commons_page(FILE) == ("https://commons.wikimedia.org/wiki/File:"
                                       "Abraham_Manievich._Self-Portrait_(1924).jpg")


def test_suggested_work_reads_the_image_and_date_from_wikidata():
    assert icon.suggested_work(ART, QID, wd_get()) == {
        "link": LINK, "wikidata_id": QID, "artist": "Abraham Manievich", "title": "Self-Portrait", "date": "1924",
        "image_url": icon.commons_page(FILE), "in_index": ""}
    assert icon.suggested_work({**ART, "year": ""}, QID, wd_get())["date"] == "1924"  # the item's inception
    assert icon.suggested_work(ART, QID, wd_get(p18=None))["image_url"] == ""
    assert icon.suggested_work(ART, QID, None)["image_url"] == ""  # sources off: no request
    assert icon.suggested_work(ART, "not-a-qid", wd_get())["wikidata_id"] == ""
    row = icon.suggested_work({**ART, "artwork_id": "Realism/a_b"}, None, None)
    assert row["in_index"] == "Realism/a_b" and row["wikidata_id"] == ""


def test_a_link_is_logged_once_as_one_ascii_line(logged):
    calls = []
    row = icon.log_suggested_work(ART, QID, wd_get(calls))
    assert row["image_url"] == icon.commons_page(FILE) and len(logged) == 1 and row_of(logged[0]) == row
    assert icon.log_suggested_work(ART, QID, wd_get(calls)) is None and len(logged) == 1 and len(calls) == 1
    odd = {**ART, "found_url": LINK + "x", "title": "自畫像\nline two"}
    icon.log_suggested_work(odd, QID, wd_get())
    assert len(logged) == 2 and "\n" not in logged[1] and logged[1].isascii()
    assert row_of(logged[1])["title"] == "自畫像\nline two"  # the JSON keeps it exactly


def test_only_link_identifications_are_logged(logged):
    assert icon.log_suggested_work({**ART, "identified_by": "web"}, QID) is None
    assert icon.log_suggested_work({**ART, "found_url": ""}, QID) is None
    assert icon.log_suggested_work({k: v for k, v in ART.items() if k != "identified_by"}, QID) is None
    assert logged == []


def test_wikidata_unreachable_still_logs_the_row_without_image(logged):
    def down(url, params=None):
        raise ConnectionError("offline")
    row = icon.log_suggested_work(ART, QID, down)
    assert row["image_url"] == "" and row["wikidata_id"] == QID and len(logged) == 1


def test_nothing_about_the_viewer_or_the_upload_is_logged(logged):
    icon.log_suggested_work({**ART, "sha256": "abc", "page_text": "long extract", "index_score": 0.75}, QID, wd_get())
    assert set(row_of(logged[0])) == {"link", "wikidata_id", "artist", "title", "date", "image_url", "in_index"}


# ---------------------------------------------------------------- the importer
@pytest.fixture
def imp():
    if not HAVE_SCRIPTS:
        pytest.skip("scripts are not in the app bundle")
    import import_suggested_works as m
    return m


@pytest.fixture
def csv_list(tmp_path):
    p = tmp_path / "extra_works.csv"
    p.write_text("wikidata_id,image_url,artist,title,date\n"
                 "Q124151522,https://commons.wikimedia.org/wiki/File:A.jpg,Abraham Manievich,Self-Portrait,1924\n")
    return p


def line(**over):
    row = {"link": LINK, "wikidata_id": "Q2001", "artist": "Marc Chagall", "title": "Over the Town, Vitebsk",
           "date": "1915", "image_url": "https://commons.wikimedia.org/wiki/File:B.jpg", "in_index": "", **over}
    return f"2026-12-19 10:00:01,123 INFO artfae.suggest: {icon.SUGGEST_TAG} " + json.dumps(row, sort_keys=True)


@needs_scripts
def test_the_tag_is_the_apps(imp):
    assert imp.TAG == icon.SUGGEST_TAG


@needs_scripts
def test_parse_finds_the_tagged_lines_anywhere(imp):
    text = "\n".join(["noise", line(), "INFO artfae.timing: timing retrieval 0.1 s", f"x {icon.SUGGEST_TAG} {{oops",
                      f"{icon.SUGGEST_TAG} [1, 2]", "  " + line(wikidata_id="Q2002") + " trailing"])
    rows, problems = imp.parse_lines(text)
    assert [r["wikidata_id"] for r in rows] == ["Q2001", "Q2002"] and [r["_line"] for r in rows] == ["2", "6"]
    assert problems == [f"line 4: no JSON after {icon.SUGGEST_TAG}", "line 5: not a JSON object"]


@needs_scripts
@pytest.mark.parametrize("over, reason", [
    ({"in_index": "Realism/a_b"}, "already in the artwork index"),
    ({"wikidata_id": ""}, "no Wikidata item"),
    ({"wikidata_id": "Q0"}, "no Wikidata item"),
    ({"image_url": ""}, "no image URL"),
    ({"image_url": "http://example.org/a.jpg"}, "no image URL"),
    ({"artist": ""}, "no artist or title"),
    ({"date": "c. 1915"}, "no year"),
    ({"title": "a\nb"}, "line break"),
])
def test_invalid_rows_are_left_out_with_a_reason(imp, over, reason):
    rows, _ = imp.parse_lines(line(**over))
    new, left = imp.select(rows, set())
    assert new == [] and reason in left[0][1]


@needs_scripts
def test_import_removes_duplicates_and_appends_valid_rows(imp, csv_list, tmp_path, capsys):
    log = tmp_path / "pasted.txt"
    log.write_text("\n".join([line(), line(), line(wikidata_id="Q124151522"), line(wikidata_id="Q2003", date=""),
                              line(wikidata_id="Q2004", title="Bella, with a white collar", artist="Marc Chagall")]))
    assert imp.main([str(log), "--list", str(csv_list), "--dry-run"]) == 0
    assert csv_list.read_text().count("\n") == 2  # a dry run changes nothing
    out = capsys.readouterr().out
    assert "duplicate in the paste" in out and "already in the list" in out and "no year" in out
    imp.main([str(log), "--list", str(csv_list)])
    import add_extra_works as extra
    rows = extra.read_list(csv_list)
    assert [r["wikidata_id"] for r in rows] == ["Q124151522", "Q2001", "Q2004"]
    assert rows[1] == {"wikidata_id": "Q2001", "image_url": "https://commons.wikimedia.org/wiki/File:B.jpg",
                       "artist": "Marc Chagall", "title": "Over the Town, Vitebsk", "date": "1915"}  # comma kept
    imp.main([str(log), "--list", str(csv_list)])  # the same paste again: nothing new
    assert [r["wikidata_id"] for r in extra.read_list(csv_list)] == ["Q124151522", "Q2001", "Q2004"]
    assert not list(tmp_path.glob("*.tmp.csv"))


@needs_scripts
def test_a_list_without_a_final_newline_and_stdin(imp, csv_list, monkeypatch):
    import io
    csv_list.write_text(csv_list.read_text().rstrip("\n"))
    monkeypatch.setattr(sys, "stdin", io.StringIO(line()))
    imp.main(["--list", str(csv_list)])
    import add_extra_works as extra
    assert [r["wikidata_id"] for r in extra.read_list(csv_list)] == ["Q124151522", "Q2001"]


@needs_scripts
def test_a_logged_line_round_trips_into_the_list(imp, csv_list, logged):
    icon.log_suggested_work(ART, QID, wd_get())
    rows, _ = imp.parse_lines("2026-12-19 INFO artfae.suggest: " + logged[0])
    new, left = imp.select(rows, set())
    assert left == [] and new == [{"wikidata_id": QID, "image_url": icon.commons_page(FILE),
                                   "artist": "Abraham Manievich", "title": "Self-Portrait", "date": "1924"}]
    imp.append_rows(csv_list, new)
    import add_extra_works as extra
    assert extra.read_list(csv_list)[-1]["wikidata_id"] == QID
    assert extra.commons_file(new[0]["image_url"]) == FILE  # add_extra_works resolves it through the Commons API


# ---------------------------------------------------------------- the app
from test_ai_identification import level2, needs_clip, upload_app  # noqa: E402,F401
from test_iconography import claude, no_real_network  # noqa: E402,F401
from test_viewer_link import manievich, wiki_get  # noqa: E402


@needs_clip
def test_a_wikipedia_link_in_the_app_logs_the_suggested_work(upload_app, claude, logged):
    def wrap(get):
        inner = wiki_get([], inner=get)

        def g(url, params=None):
            out = inner(url, params)
            if url == icon.WIKIDATA_API and (params or {}).get("ids") == "Q1001":
                out["entities"]["Q1001"]["claims"]["P18"] = [{"mainsnak": {"datavalue": {"value": FILE}}}]
            return out
        return g
    at, _ = upload_app(manievich(0.754, 0.74, 0.73), "en", opt_in=False, wrap=wrap)
    url = "https://en.wikipedia.org/wiki/Self-Portrait_(Manievich)"
    [t for t in at.text_input if t.key.startswith("icon_link_")][0].input(url).run()
    assert not at.exception, at.exception
    assert "Self-Portrait" in level2(at)
    mine = [row_of(x) for x in logged if x.startswith(icon.SUGGEST_TAG)]
    assert len(mine) == 1  # once, although the page reran
    assert mine[0] == {"link": LINK, "wikidata_id": "Q1001", "artist": "Abraham Manievich", "title": "Self-Portrait",
                       "date": "1924", "image_url": icon.commons_page(FILE), "in_index": ""}
    at.run()
    assert len([x for x in logged if x.startswith(icon.SUGGEST_TAG)]) == 1
