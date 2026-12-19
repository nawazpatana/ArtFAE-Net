"""Level 2's source list: listed in a fixed order (WikiArt artwork page, Wikipedia on the artwork, Wikidata, museum,
Iconclass, Wikipedia on the artist), only the sources the text cites plus the WikiArt page (always), the [n] numbers
renumbered to match in the text, the list and the download, and every link checked first (a link that does not
answer 200 is left out; a bot challenge cannot be checked and is kept). Iconclass links are iconclass.org/<notation>.
No network: link checks and sources are faked.

  artfae_demo/.venv/bin/python -m pytest tests/test_source_list.py -v
"""
import re
import sys
from html import unescape
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tests")]
import i18n  # noqa: E402
import iconography as icon  # noqa: E402
from iconography import Segment, Source  # noqa: E402
from test_iconography import EX, NOT_IDENTIFIED, ai_box, fake_web, gallery_app, open_example, with_claude  # noqa: E402,F401

WIKIART = Source("wikiart", "WikiArt: A, Work", "https://www.wikiart.org/en/a/work", "")
WP_ART = Source("wikipedia", "Wikipedia (artwork): Work", "https://en.wikipedia.org/wiki/Work", "")
WIKIDATA = Source("wikidata", "Wikidata Q1", "https://www.wikidata.org/wiki/Q1", "")
MET = Source("museum", "The Metropolitan Museum of Art: Work", "https://www.metmuseum.org/art/collection/search/1", "")
ICONCLASS = Source("iconclass", "Iconclass 71A311", "https://iconclass.org/71A311", "")
WP_ARTIST = Source("wikipedia", "Wikipedia (artist): A", "https://en.wikipedia.org/wiki/A", "")


def segs(*cites):
    return [Segment(f"sentence {k}", list(c)) for k, c in enumerate(cites)]


def listed(docs, nums):
    return [docs[i] for i, _ in sorted(nums.items(), key=lambda x: x[1])]


# ---------------------------------------------------------------- order and numbers
def test_groups():
    assert [icon.source_group(s) for s in (WIKIART, WP_ART, WIKIDATA, MET, ICONCLASS, WP_ARTIST)] == \
        list(icon.SOURCE_ORDER[:-1])
    artist_page = Source("wikiart", "WikiArt: A, W (artist page; the artwork's own page is not known)", "u", "")
    assert icon.source_group(artist_page) == "other"
    assert icon.source_group(Source("level1", "Level 1", "", "")) == "other"
    assert icon.source_group(Source("wikipedia", "Wikipedia: Work", "u", "")) == "wikipedia_artwork"  # a link


def test_sources_are_listed_in_the_fixed_order_whatever_the_citation_order():
    docs = [WIKIDATA, ICONCLASS, MET, WIKIART, WP_ARTIST, WP_ART]  # as the model was given them
    out, nums, dead = icon.number_sources(docs, [segs([0], [1], [2], [3]), segs([4], [5])])
    assert dead == 0 and out == docs
    assert listed(out, nums) == [WIKIART, WP_ART, WIKIDATA, MET, ICONCLASS, WP_ARTIST]
    assert nums == {3: 1, 5: 2, 0: 3, 2: 4, 1: 5, 4: 6}  # the text's [n] follow: WikiArt, cited 4th, is [1]


def test_only_cited_sources_and_always_the_wikiart_page():
    docs = [WIKIART, WIKIDATA, WP_ARTIST, ICONCLASS]
    out, nums, _ = icon.number_sources(docs, [segs([1], [3, 1])])
    assert listed(out, nums) == [WIKIART, WIKIDATA, ICONCLASS]  # the uncited artist article is not listed
    assert nums == {0: 1, 1: 2, 3: 3}


def test_within_a_group_first_citation_decides():
    other = Source("museum", "Art Institute of Chicago: Work", "https://www.artic.edu/artworks/1", "")
    out, nums, _ = icon.number_sources([MET, other], [segs([1], [0])])
    assert listed(out, nums) == [other, MET]


def test_the_works_own_page_is_added_first_when_not_among_the_documents():
    page = Source("wikiart", "WikiArt", "https://www.wikiart.org/en/a/other-work", "")
    out, nums, _ = icon.number_sources([WIKIDATA], [segs([0])], page)
    assert out == [WIKIDATA, page] and listed(out, nums) == [page, WIKIDATA]
    same = Source("wikiart", "WikiArt", "http://wikiart.org/en/a/work/", "")  # the WikiArt entry's page
    out, nums, _ = icon.number_sources([WIKIART, WIKIDATA], [segs([1])], same)
    assert out == [WIKIART, WIKIDATA] and listed(out, nums) == [WIKIART, WIKIDATA]  # listed once


def test_a_dead_link_is_left_out_and_the_rest_renumbered():
    docs = [WIKIDATA, MET, WIKIART, ICONCLASS, Source("level1", "Level 1 (this app)", "", "")]
    check = lambda urls: {u: u != MET.url for u in urls}  # noqa: E731
    out, nums, dead = icon.number_sources(docs, [segs([0], [1], [3], [4])], check=check)
    assert dead == 1 and 1 not in nums  # its sentence then cites nothing
    assert listed(out, nums) == [WIKIART, WIKIDATA, ICONCLASS, docs[4]]  # no link to check: kept
    assert sorted(nums.values()) == [1, 2, 3, 4]
    out, nums, dead = icon.number_sources(docs, [segs([0])], check=lambda urls: {u: False for u in urls})
    assert nums == {} and dead == 2  # the WikiArt page too, if it does not open


def test_out_of_range_citations_are_ignored():
    out, nums, _ = icon.number_sources([WIKIDATA], [segs([0], [7], [-1])])
    assert nums == {0: 1}


# ---------------------------------------------------------------- link checks
@pytest.fixture
def statuses(monkeypatch):
    seen, table = [], {}
    monkeypatch.setattr(icon, "link_status", lambda u: seen.append(u) or table.get(u, (200, False)))
    icon.clear_link_cache()
    return SimpleNamespace(seen=seen, table=table)


def test_link_ok_wants_200_but_keeps_a_bot_challenge(statuses):
    statuses.table.update({"https://a/404": (404, False), "https://a/429": (429, False),
                           "https://met/1": (429, True), "https://a/0": (0, False)})
    assert icon.link_ok("https://a/ok") and icon.link_ok("https://met/1")
    assert not any(icon.link_ok(u) for u in ("https://a/404", "https://a/429", "https://a/0"))
    assert not icon.link_ok("") and not icon.link_ok("javascript:alert(1)") and not icon.link_ok("ftp://x/y")


def test_link_checks_are_cached_and_failures_retried_later(statuses):
    t = [1000.0]
    clock = lambda: t[0]  # noqa: E731
    statuses.table["https://a/bad"] = (503, False)
    assert icon.link_ok("https://a/good", clock) and not icon.link_ok("https://a/bad", clock)
    t[0] += icon.LINK_TTL_BAD - 1
    icon.link_ok("https://a/good", clock), icon.link_ok("https://a/bad", clock)
    assert statuses.seen == ["https://a/good", "https://a/bad"]  # cached
    t[0] += 2
    statuses.table["https://a/bad"] = (200, False)
    assert icon.link_ok("https://a/bad", clock) and icon.link_ok("https://a/good", clock)
    assert statuses.seen == ["https://a/good", "https://a/bad", "https://a/bad"]  # only the failure is retried
    t[0] += icon.LINK_TTL_OK
    icon.link_ok("https://a/good", clock)
    assert statuses.seen[-1] == "https://a/good"


def test_check_links_is_off_in_the_suite_and_parallel_when_on(statuses, monkeypatch):
    assert icon.check_links(["https://a/1", "https://a/1", ""]) == {"https://a/1": True} and statuses.seen == []
    monkeypatch.setenv("ICON_LINK_CHECK", "on")
    statuses.table["https://a/2"] = (404, False)
    assert icon.check_links(["https://a/1", "https://a/2"]) == {"https://a/1": True, "https://a/2": False}
    assert sorted(statuses.seen) == ["https://a/1", "https://a/2"]


class Resp:
    def __init__(self, status, headers=None):
        self.status_code, self.headers = status, headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("head, get, expect, gets", [
    (200, None, (200, False), 0),
    (404, None, (404, False), 0),                           # definite: no second request
    (405, 200, (200, False), 1),                            # iconclass.org refuses HEAD
    (403, 403, (403, False), 1),
    (429, (429, {"x-vercel-mitigated": "challenge"}), (429, True), 1),  # the Met
    (429, (429, {"cf-mitigated": "challenge"}), (429, True), 1),
])
def test_link_status_head_then_get(monkeypatch, head, get, expect, gets):
    import requests
    calls = []

    def fake_head(url, **kw):
        calls.append(("HEAD", kw["allow_redirects"], kw["timeout"]))
        return Resp(head)

    def fake_get(url, **kw):
        calls.append(("GET", kw["allow_redirects"], kw["stream"]))
        status, headers = get if isinstance(get, tuple) else (get, {})
        return Resp(status, headers)
    monkeypatch.setattr(requests, "head", fake_head)
    monkeypatch.setattr(requests, "get", fake_get)
    assert icon.link_status("https://x/y") == expect
    assert calls[0] == ("HEAD", True, icon.LINK_TIMEOUT) and sum(c[0] == "GET" for c in calls) == gets
    assert all(c[1] for c in calls)  # redirects followed (iconclass.org/71A311 -> /en/71A311)


def test_link_status_network_error_is_0(monkeypatch):
    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(requests, "head", boom)
    assert icon.link_status("https://x/y") == (0, False)


@pytest.mark.parametrize("notation, url", [("71A311", "https://iconclass.org/71A311"),
                                           ("11H(JOHN THE BAPTIST)", "https://iconclass.org/11H%28JOHN%20THE%20BAPTIST%29")])
def test_iconclass_links_use_the_short_form(notation, url):
    assert icon.iconclass_url(notation) == url
    assert icon.iconclass(notation, lambda u: {"txt": {"en": "x"}}).url == url


# ---------------------------------------------------------------- the app (a gallery example, sources faked)
def level2(at):
    return next(m.value for m in at.markdown if '<div class="af-summary">' in m.value)


def source_items(html):
    """[(number, url, title)] of the numbered list."""
    lis = re.findall(r'<li value="(\d+)">(?:<a href="([^"]*)"[^>]*>)?([^<]*)', html.split('class="af-srclist"', 1)[1])
    return [(int(n), unescape(u), unescape(t)) for n, u, t in lis]


def superscripts(html):
    """[(number, url)] of the text's citation links, in reading order."""
    return [(int(n), unescape(u)) for u, n in re.findall(r'<a href="([^"]*)" target="_blank" rel="noopener" title="[^"]*">(\d+)</a>',
                                                         html.split('class="af-srclist"', 1)[0])]


PAGE = "https://www.wikiart.org/en/amedeo-modigliani/portrait-of-paul-alexandre-1909"
MET_PAGE = "https://www.metmuseum.org/art/collection/search/123"
WIKIDATA_ITEM = "https://www.wikidata.org/wiki/Q139401816"
WP_WORK = "https://en.wikipedia.org/wiki/Portrait_of_Paul_Alexandre"
WP_MODI = "https://en.wikipedia.org/wiki/Amedeo_Modigliani"


@pytest.fixture
def sources_on(monkeypatch, statuses):
    monkeypatch.setenv("ICON_SOURCES", "on")
    monkeypatch.setenv("ICON_LINK_CHECK", "on")
    monkeypatch.setattr(icon, "http_get", fake_web([]))
    icon.clear_source_cache()
    return statuses


class OrderedClaude:
    """A fake Claude whose Level 2 cites, by the numbers in its prompt, Wikidata, the Met, Wikipedia (artwork) and
    then WikiArt (4th, as in the live Creation of Adam example); Level 3 cites nothing."""
    requests = []

    def __init__(self, key):
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kw):
        OrderedClaude.requests.append(kw)
        if "output_config" in kw:
            text = NOT_IDENTIFIED
        else:
            prompt = kw["messages"][0]["content"][1]["text"]
            n = lambda prefix: re.search(rf"^\[(\d+)\] {re.escape(prefix)}", prompt, re.M).group(1)  # noqa: E731
            text = (icon.L2 + f"\nThe sitter is Paul Alexandre [{n('Wikidata')}]. It is in the Met "
                    f"[{n('The Metropolitan')}]. It was painted in Paris [{n('Wikipedia (artwork)')}]. WikiArt files "
                    f"it under Expressionism [{n('WikiArt')}].\n" + icon.L3 + "\nWhat does the pose suggest?")
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0,
                                                     cache_creation_input_tokens=0))


def ai_example(gallery_app, monkeypatch, lang):
    monkeypatch.setattr(icon, "_client", OrderedClaude)
    icon.clear_ident_cache(); icon.clear_answer_cache()
    at = open_example(with_claude(gallery_app, monkeypatch), lang)
    ai_box(at)[0].check().run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    return at


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_ai_text_is_renumbered_to_the_fixed_order(gallery_app, sources_on, monkeypatch, lang):
    at = ai_example(gallery_app, monkeypatch, lang)
    html = level2(at)
    items = source_items(html)
    assert [n for n, _, _ in items] == [1, 2, 3, 4]
    assert [u for _, u, _ in items] == [PAGE, WP_WORK, WIKIDATA_ITEM, MET_PAGE]  # WikiArt first; no artist article
    assert WP_MODI not in html  # uncited: not listed
    # the text, in its own order (Wikidata, Met, Wikipedia, WikiArt), now cites [3], [4], [2], [1]
    assert superscripts(html) == [(3, WIKIDATA_ITEM), (4, MET_PAGE), (2, WP_WORK), (1, PAGE)]
    assert i18n.t(lang, "icon_links_dropped", n=1) not in html
    rec = next(v for k, v in at.session_state._state.filtered_state.items() if k.startswith("icon_record_"))
    assert [u for _, u in rec.sources] == [PAGE, WP_WORK, WIKIDATA_ITEM, MET_PAGE]
    refs = [re.findall(r"\[(\d+)\]", line) for line in rec.facts[0][1]]
    assert refs == [["3"], ["4"], ["2"], ["1"]]  # the download uses the page's numbers and list


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_a_dead_link_is_not_shown_and_its_sentence_cites_nothing(gallery_app, sources_on, monkeypatch, lang):
    sources_on.table[MET_PAGE] = (404, False)
    at = ai_example(gallery_app, monkeypatch, lang)
    html = level2(at)
    assert [u for _, u, _ in source_items(html)] == [PAGE, WP_WORK, WIKIDATA_ITEM] and MET_PAGE not in html
    assert superscripts(html) == [(3, WIKIDATA_ITEM), (2, WP_WORK), (1, PAGE)]
    assert re.search(r'<span class="af-uncited"[^>]*>\s*It is in the Met', html)  # shown, but citing nothing
    assert i18n.t(lang, "icon_links_dropped", n=1) in html
    assert MET_PAGE in sources_on.seen  # it was checked


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_template_level2_lists_the_wikiart_page_first_and_only_cited_sources(gallery_app, sources_on, lang):
    at = open_example(gallery_app, lang)
    html = level2(at)
    items = source_items(html)
    assert items[0][1] == PAGE and [n for n, _, _ in items] == list(range(1, len(items) + 1))
    cited = {n for n, _ in superscripts(html)}
    assert {n for n, _, _ in items} - cited <= {1}  # everything but the WikiArt page is cited by the text
    groups = [next(g for g, u in (("wikiart", "wikiart.org"), ("wikipedia", "wikipedia.org"), ("wikidata", "wikidata.org"),
                                   ("museum", "metmuseum.org")) if u in url) for _, url, _ in items]
    order = ["wikiart", "wikipedia", "wikidata", "museum"]
    assert groups == sorted(groups, key=order.index)
    assert set(sources_on.seen) >= {u for _, u, _ in items}  # every listed link was checked
