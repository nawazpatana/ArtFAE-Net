"""Panofsky levels 2 and 3 (app/iconography.py and the iconology section of the app): artwork identification and its
threshold, source gathering and its failures, the opt-in AI analysis (Claude) with citations. Every network call is
mocked: icon.http_get is replaced, the Anthropic client is a fake (or the real SDK over a mocked HTTP transport), a
stray real request fails the test, and tests/conftest.py refuses to build a real Anthropic client.

  artfae_demo/.venv/bin/python -m pytest tests/test_iconography.py -v
"""
import ast
import re
import sys
from html import escape, unescape
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
import core  # noqa: E402
import i18n  # noqa: E402
import iconography as icon  # noqa: E402

LANGS = ["en", "zh"]
EXAMPLES = core.load_examples()
EX = 5  # Modigliani, Portrait of Paul Alexandre
CLIP = "openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1"


# ---------------------------------------------------------------- helpers
def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def tiny_index(path, clip=CLIP, n=6, dim=768, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(n, dim)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    rows = [{"artwork_id": f"Style_{i}/artist-{i}_title-{i}-190{i}", "artist": f"Artist {i}", "title": f"Title {i}",
             "year": f"190{i}", "style": "Style"} for i in range(n)]
    icon.save_index(path, E, rows, clip, "2026-12-05")
    return E


def with_similarity(target, s, seed=1):
    """A unit vector whose cosine similarity with the unit vector `target` is exactly s."""
    rng = np.random.default_rng(seed)
    r = rng.normal(size=target.shape).astype(np.float64)
    r -= r.dot(target) * target
    r /= np.linalg.norm(r)
    return (s * target + np.sqrt(1 - s * s) * r).astype(np.float32)


ART = {"artwork_id": "Expressionism/amedeo-modigliani_portrait-of-paul-alexandre-1909", "artist": "Amedeo Modigliani",
       "title": "Portrait of Paul Alexandre", "year": "1909", "style": "Expressionism", "score": None}


def fake_web(calls, fail=()):
    """A stand-in for icon.http_get: canned Wikidata / Wikipedia / Met answers; URLs containing a `fail` entry raise."""
    def get(url, params=None):
        calls.append((url, (params or {}).get("query", "")))
        if any(f in url for f in fail):
            raise ConnectionError("offline")
        q = (params or {}).get("query", "")
        if url == icon.WIKIDATA_SPARQL:
            if 'P6002 "amedeo-modigliani/' in q:
                return {"results": {"bindings": []}}
            if 'P6002 "amedeo-modigliani"' in q:
                return {"results": {"bindings": [
                    {"c": {"value": "http://www.wikidata.org/entity/Q120993"}, "i": {"value": "http://www.wikidata.org/entity/Q139401816"},
                     "l": {"value": "Portrait of Paul Alexandre"}, "y": {"value": "1909"}},
                    {"c": {"value": "http://www.wikidata.org/entity/Q120993"}, "i": {"value": "http://www.wikidata.org/entity/Q1"},
                     "l": {"value": "Portrait of Paul Alexandre"}, "y": {"value": "1913"}}]}}
            if "VALUES ?p" in q:
                pd = "http://www.wikidata.org/prop/direct/"
                return {"results": {"bindings": [
                    {"p": {"value": pd + "P180"}, "v": {"value": "http://www.wikidata.org/entity/Q2"}, "vl": {"value": "Paul Alexandre"}},
                    {"p": {"value": pd + "P195"}, "v": {"value": "http://www.wikidata.org/entity/Q160236"},
                     "vl": {"value": "Metropolitan Museum of Art"}},
                    {"p": {"value": pd + "P571"}, "v": {"value": "1909-01-01T00:00:00Z"}}]}}
            if "?enwiki" in q:
                return {"results": {"bindings": [{"enwiki": {"value": "Portrait of Paul Alexandre"}, "met": {"value": "123"}}]}}
            if "schema:about wd:Q120993" in q:
                return {"results": {"bindings": [{"n": {"value": "Amedeo Modigliani"}}]}}
            return {"results": {"bindings": []}}
        if url.startswith(icon.WIKIPEDIA_SUMMARY):
            name = url.rsplit("/", 1)[-1].replace("_", " ")
            return {"title": name, "extract": f"{name} is described here.",
                    "content_urls": {"desktop": {"page": f"https://en.wikipedia.org/wiki/{url.rsplit('/', 1)[-1]}"}}}
        if "metmuseum.org" in url:
            return {"title": "Paul Alexandre", "artistDisplayName": "Amedeo Modigliani", "objectDate": "1909",
                    "objectURL": "https://www.metmuseum.org/art/collection/search/123", "tags": [{"term": "Portraits"}]}
        raise AssertionError(f"unexpected URL {url}")
    return get


GOOD = (icon.L2 + "\nThe sitter is Paul Alexandre [1], shown seated. He wears a dark suit [9].\n"
        + icon.L3 + "\nPainted in 1909 [2].")


NOT_IDENTIFIED = ('{"candidate": 0, "artist": "", "title": "", "date": "", "confidence": "low", '
                  '"reasoning": "No distinctive work."}')
REAL_CLIENT = icon._client  # the real factory, before tests/conftest.py replaces it with a guard


class FakeAnthropic:
    """Stand-in for anthropic.Anthropic (the claude fixture puts it in place of icon._client): records the key and
    each messages.create request, and answers with FakeAnthropic.text / stop_reason, or raises FakeAnthropic.raises.
    The identification request (structured output: output_config) is answered with FakeAnthropic.id_text."""
    requests, keys = [], []
    text, stop_reason, raises = GOOD, "end_turn", None
    id_text = NOT_IDENTIFIED

    def __init__(self, key):
        FakeAnthropic.keys.append(key)
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kw):
        FakeAnthropic.requests.append(kw)
        if FakeAnthropic.raises is not None:
            raise FakeAnthropic.raises
        text = FakeAnthropic.id_text if "output_config" in kw else FakeAnthropic.text
        content = [SimpleNamespace(type="text", text=text)] if text else []
        return SimpleNamespace(content=content, stop_reason=FakeAnthropic.stop_reason,
                               usage=SimpleNamespace(input_tokens=1500, output_tokens=300, cache_read_input_tokens=0,
                                                     cache_creation_input_tokens=1400))


@pytest.fixture
def claude(monkeypatch):
    FakeAnthropic.requests, FakeAnthropic.keys = [], []
    FakeAnthropic.text, FakeAnthropic.stop_reason, FakeAnthropic.raises = GOOD, "end_turn", None
    FakeAnthropic.id_text = NOT_IDENTIFIED
    monkeypatch.setattr(icon, "_client", FakeAnthropic)
    icon.clear_ident_cache()
    return FakeAnthropic


def api_error(status, etype, code=None):
    """A real anthropic.APIStatusError subclass for this status, with the API's error body (type, details.error_code)."""
    import anthropic
    import httpx2
    body = {"type": "error", "error": {"type": etype, "message": "x", **({"details": {"error_code": code}} if code else {})}}
    resp = httpx2.Response(status, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"), json=body)
    cls = {400: anthropic.BadRequestError, 401: anthropic.AuthenticationError, 402: anthropic.PaymentRequiredError,
           403: anthropic.PermissionDeniedError, 404: anthropic.NotFoundError, 429: anthropic.RateLimitError,
           500: anthropic.InternalServerError, 529: anthropic.OverloadedError}.get(status, anthropic.APIStatusError)
    return cls("x", response=resp, body=body)


def prompt_of(req) -> str:
    return req["messages"][0]["content"][1]["text"]


CLAUDE = icon.Provider("anthropic", icon.CLAUDE_MODEL, key="test-key")
TEMPLATE = icon.Provider("template")


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch):
    """Any real HTTP request fails the test, except the model loader's to huggingface.co (live tests only)."""
    import requests
    real = requests.Session.request

    def guard(self, method, url, *a, **k):
        if "huggingface.co" in str(url) or "hf.co" in str(url):
            return real(self, method, url, *a, **k)
        raise AssertionError(f"real network request: {url}")
    monkeypatch.setattr(requests.Session, "request", guard)
    monkeypatch.setattr(requests, "get", lambda url, *a, **k: guard(None, "GET", url))
    monkeypatch.setattr(requests, "post", lambda url, *a, **k: guard(None, "POST", url))
    # hermetic: an empty environment value wins over .streamlit/secrets.toml (iconography._setting), so a real key
    # in the developer's secrets file is never used by a test
    monkeypatch.setenv("ICON_LLM_ENABLED", "off")  # the AI analysis is off unless a test turns it on
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")   # and no key from the environment
    monkeypatch.setenv("GOOGLE_VISION_API_KEY", "")  # nor a Google Vision key (reverse image search)
    icon.clear_answer_cache()
    icon.clear_ident_cache()
    icon.clear_web_cache()
    icon.clear_source_cache()
    monkeypatch.setattr(icon, "WIKIDATA_RETRY_WAIT", 0)
    monkeypatch.setattr(icon, "MAX_RETRIES", 0)  # the real-SDK tests: no retries, no backoff sleeps


# ================================================================ 1. identify: matching and the threshold
def test_index_match_finds_the_closest_artwork(tmp_path):
    E = tiny_index(tmp_path / "i.npz")
    idx = icon.load_index(tmp_path / "i.npz", clip=CLIP)
    assert idx is not None and idx.embeddings.dtype == np.float16 and len(idx) == 6
    q = with_similarity(unit(E[3]), 0.99)
    m = icon.match(idx, q, 0.95)
    assert m["recognised"] and m["artwork"]["artwork_id"] == "Style_3/artist-3_title-3-1903"
    assert m["artwork"]["title"] == "Title 3" and m["artwork"]["year"] == "1903"
    assert m["score"] == pytest.approx(0.99, abs=2e-3)  # the index is float16
    m2 = icon.match(idx, 7 * q, 0.95)  # not normalised: same answer
    assert m2["artwork"]["artwork_id"] == m["artwork"]["artwork_id"]


@pytest.mark.parametrize("s, thresh, ok", [(0.951, 0.95, True), (0.949, 0.95, False), (0.90, 0.88, True),
                                           (0.90, 0.92, False)])
def test_threshold_boundary(tmp_path, s, thresh, ok):
    E = tiny_index(tmp_path / "i.npz")
    idx = icon.load_index(tmp_path / "i.npz", clip=CLIP)
    target = unit(idx.embeddings[2].astype(np.float32))  # the stored (float16) vector, so the score is exact
    m = icon.match(idx, with_similarity(target, s), thresh)
    assert m["recognised"] is ok
    assert m["score"] == pytest.approx(s, abs=1e-4)
    assert (m["artwork"] is not None) is ok  # below the threshold no artwork is named


def test_threshold_setting(monkeypatch):
    monkeypatch.delenv("ICON_MATCH_THRESHOLD", raising=False)
    assert icon.threshold() == icon.DEFAULT_THRESHOLD
    assert icon.threshold({"ICON_MATCH_THRESHOLD": "0.9"}) == 0.9
    monkeypatch.setenv("ICON_MATCH_THRESHOLD", "0.97")
    assert icon.threshold({"ICON_MATCH_THRESHOLD": "0.9"}) == 0.97  # the environment wins
    for bad in ("x", "0", "1.5", "-1"):
        monkeypatch.setenv("ICON_MATCH_THRESHOLD", bad)
        assert icon.threshold() == icon.DEFAULT_THRESHOLD


def test_missing_or_foreign_index_means_not_recognised(tmp_path):
    assert icon.load_index(tmp_path / "absent.npz") is None
    (tmp_path / "broken.npz").write_bytes(b"not a zip")
    assert icon.load_index(tmp_path / "broken.npz") is None
    tiny_index(tmp_path / "b32.npz", clip="openai/clip-vit-base-patch32@abc")
    assert icon.load_index(tmp_path / "b32.npz", clip=CLIP) is None
    m = icon.match(None, unit(np.ones(768)), 0.5)
    assert m == {"recognised": False, "score": None, "artwork": None, "next": None, "gap": None, "reason": None,
                 "neighbours": []}
    idx_ok = tiny_index(tmp_path / "ok.npz")
    assert icon.match(icon.load_index(tmp_path / "ok.npz"), np.ones(512), 0.5)["recognised"] is False  # wrong size
    assert icon.match(icon.load_index(tmp_path / "ok.npz"), None, 0.5)["recognised"] is False
    assert idx_ok.shape == (6, 768)


def _index_with(path, vectors, n_random=20, seed=3):
    """An index whose first rows are the given vectors, then random unit vectors (far from everything)."""
    rng = np.random.default_rng(seed)
    E = np.concatenate([np.asarray(vectors, np.float32), rng.normal(size=(n_random, 768)).astype(np.float32)])
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    rows = [{"artwork_id": f"Style/artist-{i}_work-{i}", "artist": f"Artist {i}", "title": f"Work {i}", "year": "",
             "style": "Style"} for i in range(len(E))]
    icon.save_index(path, E, rows, CLIP)
    return icon.load_index(path, clip=CLIP)


def test_margin_rejects_a_match_when_another_artwork_is_almost_as_close(tmp_path):
    rng = np.random.default_rng(1)
    a = unit(rng.normal(size=768)); b = with_similarity(a, 0.90, seed=2)  # two different but similar artworks
    idx = _index_with(tmp_path / "i.npz", [a, b])
    q = unit(a + b)                                   # an image halfway between them: both score about 0.97
    m = icon.match(idx, q, 0.95, 0.02)
    assert m["score"] >= 0.95 and m["gap"] < 0.02 and not m["recognised"] and m["reason"] == "margin"
    assert m["artwork"] is None and m["next"]["artwork_id"] in ("Style/artist-0_work-0", "Style/artist-1_work-1")
    m = icon.match(idx, with_similarity(unit(idx.embeddings[0].astype(np.float32)), 0.99, seed=5), 0.95, 0.02)
    assert m["recognised"] and m["reason"] is None and m["gap"] >= 0.02  # clearly nearer one of them: recognised
    assert icon.match(idx, q, 0.95, 0.0)["recognised"]  # margin 0 = the threshold alone


def test_margin_ignores_the_same_image_filed_twice(tmp_path):
    rng = np.random.default_rng(4)
    a = unit(rng.normal(size=768))
    idx = _index_with(tmp_path / "i.npz", [a, with_similarity(a, 0.995, seed=6)])  # a WikiArt duplicate pair
    m = icon.match(idx, a, 0.95, 0.02)
    assert m["recognised"] and m["artwork"]["artwork_id"] == "Style/artist-0_work-0"
    assert m["gap"] > 0.5  # measured against the next *different* work, not the duplicate (gap would be ~0.005)
    assert m["next"]["artwork_id"] not in ("Style/artist-0_work-0", "Style/artist-1_work-1")


def test_margin_setting(monkeypatch):
    monkeypatch.delenv("ICON_MATCH_MARGIN", raising=False)
    assert icon.margin() == icon.DEFAULT_MARGIN == 0.02
    assert icon.margin({"ICON_MATCH_MARGIN": "0.05"}) == 0.05 and icon.margin({"ICON_MATCH_MARGIN": "0"}) == 0
    for bad in ("x", "-0.1", "1"):
        monkeypatch.setenv("ICON_MATCH_MARGIN", bad)
        assert icon.margin() == icon.DEFAULT_MARGIN


@pytest.mark.parametrize("artwork_id, url, exact", [
    ("Baroque/rembrandt_the-bull-1650", "https://www.wikiart.org/en/rembrandt/the-bull-1650", True),
    ("Art_Nouveau_Modern/alexandre-benois_magician-costume-design(2)", "https://www.wikiart.org/en/alexandre-benois", False),
    ("Impressionism/claude-monet_a-windmill-near-zaandam(1)", "https://www.wikiart.org/en/claude-monet", False),
])
def test_wikiart_url_never_guesses_a_duplicate_files_page(artwork_id, url, exact):
    assert icon.wikiart_url(artwork_id) == (url, exact)
    art = dict(ART, artwork_id=artwork_id)
    s = icon.wikiart_source(art)
    assert s.url == url and ("artist page" in s.title) is (not exact)


def test_wikidata_wikiart_id_gives_the_real_page(monkeypatch):
    calls = []
    web = fake_web(calls)

    def with_p6002(url, params=None):
        d = web(url, params)
        if "?wikiart" in (params or {}).get("query", ""):
            d["results"]["bindings"][0]["wikiart"] = {"value": "amedeo-modigliani/portrait-of-paul-alexandre-2"}
        return d
    art = dict(ART, artwork_id="Expressionism/amedeo-modigliani_portrait-of-paul-alexandre-1909(1)")
    s = icon.gather_sources(art, get=with_p6002)
    assert s.items[0].url == "https://www.wikiart.org/en/amedeo-modigliani/portrait-of-paul-alexandre-2"
    assert "artist page" not in s.items[0].title


def test_gallery_examples_are_known_without_an_index():
    k = icon.known(EXAMPLES[EX])
    assert k["recognised"] and k["score"] is None
    assert k["artwork"]["artwork_id"] == EXAMPLES[EX]["artwork_id"] and k["artwork"]["artist"] == "Amedeo Modigliani"


@pytest.mark.skipif(not icon.INDEX_FILE.exists(), reason="app/assets/wikiart_index.npz not built")
def test_built_index_holds_every_gallery_example_at_similarity_one():
    idx = icon.load_index(clip=CLIP)
    assert idx is not None and len(idx) > 40_000
    ids = idx.artwork_ids()
    assert len(set(ids)) == len(ids)
    for ex in EXAMPLES:
        i = ids.index(ex["artwork_id"])
        m = icon.match(idx, idx.embeddings[i], icon.DEFAULT_THRESHOLD)
        assert m["recognised"] and m["score"] == pytest.approx(1.0, abs=1e-3)
    assert np.allclose(np.linalg.norm(idx.embeddings[:500].astype(np.float32), axis=1), 1, atol=2e-3)


# ================================================================ 2. sources: gathering and failures
def test_gather_sources_links_wikidata_wikipedia_and_a_museum():
    calls = []
    s = icon.gather_sources(ART, get=fake_web(calls))
    assert s.failed == []
    kinds = [x.kind for x in s.items]
    assert kinds == ["wikiart", "wikidata", "wikipedia", "wikipedia", "museum"]
    wd = s.items[1]
    assert wd.url == "https://www.wikidata.org/wiki/Q139401816"  # the 1909 work, not the 1913 one
    assert "depicts: Paul Alexandre" in wd.text and "inception: 1909" in wd.text and "collection: Metropolitan" in wd.text
    assert s.items[0].url == "https://www.wikiart.org/en/amedeo-modigliani/portrait-of-paul-alexandre-1909"
    assert {x.title for x in s.items[2:4]} == {"Wikipedia (artwork): Portrait of Paul Alexandre",
                                                "Wikipedia (artist): Amedeo Modigliani"}
    assert s.items[4].url.startswith("https://www.metmuseum.org/") and "Portraits" in s.items[4].text


def test_ambiguous_title_gives_no_artwork_link():
    art = dict(ART, year="")  # without the year two works share the title: no artwork, only the artist
    calls = []
    s = icon.gather_sources(art, get=fake_web(calls))
    assert [x.kind for x in s.items] == ["wikiart", "wikipedia"] and s.items[1].title.startswith("Wikipedia (artist)")


@pytest.mark.parametrize("fail, missing", [(("wikidata.org",), "Wikidata"), (("wikipedia.org",), "Wikipedia"),
                                           (("metmuseum.org",), "museum"),
                                           (("wikidata.org", "wikipedia.org", "metmuseum.org"), "Wikidata")])
def test_source_failure_is_reported_not_raised(fail, missing):
    calls = []
    s = icon.gather_sources(ART, get=fake_web(calls, fail=fail))
    assert missing in s.failed
    assert s.items[0].kind == "wikiart"  # the index metadata needs no network
    assert all(f not in x.url for x in s.items[1:] for f in fail)


def test_unexpected_json_is_a_failed_source():
    s = icon.gather_sources(ART, get=lambda url, params=None: {"unexpected": True})
    assert [x.kind for x in s.items] == ["wikiart"] and s.failed == ["Wikidata"]


def test_http_get_uses_a_timeout_and_raises_on_http_errors(monkeypatch):
    seen = {}

    class R:
        def raise_for_status(self):
            raise RuntimeError("503")

    import requests
    monkeypatch.setattr(requests, "get", lambda url, **kw: seen.update(kw) or R())
    with pytest.raises(RuntimeError):
        icon.http_get("https://example.org")
    assert seen["timeout"] == icon.TIMEOUT and "User-Agent" in seen["headers"]


# ================================================================ 3. the AI analysis
IMG = Image.new("RGB", (64, 48), (120, 80, 40))


# ---- provider choice
def test_provider_choice(monkeypatch):
    for k in ("ICON_LLM_ENABLED", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)  # this test checks the secrets and environment lookup itself
    assert icon.CLAUDE_MODEL == "claude-haiku-5-5"
    assert icon.provider() == icon.Provider("template", reason="no_key")
    p = icon.provider({"ANTHROPIC_API_KEY": "sk-ant-test-1"})
    assert (p.name, p.model, p.key, p.reason) == ("anthropic", "claude-haiku-5-5", "sk-ant-test-1", "")
    assert "sk-ant-test-1" not in repr(p)  # the key never appears in a repr (logs, error pages)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
    assert icon.provider({"ANTHROPIC_API_KEY": "sk-ant-secrets"}).key == "sk-ant-secrets"  # st.secrets first
    assert icon.provider({}).key == "sk-ant-env"                                          # then the environment
    assert icon.provider({"ANTHROPIC_API_KEY": ""}).key == "sk-ant-env"                   # an empty secret is missing
    assert icon.provider(SimpleNamespace(get=lambda k: (_ for _ in ()).throw(FileNotFoundError()))).key == "sk-ant-env"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  ")
    assert icon.provider({}).reason == "no_key"
    for v in ("off", "OFF", "0", "false", "no"):
        monkeypatch.setenv("ICON_LLM_ENABLED", v)
        assert icon.provider({"ANTHROPIC_API_KEY": "k"}) == icon.Provider("template", reason="off"), v
    for v in ("", "on", "1", "true", "yes"):
        monkeypatch.setenv("ICON_LLM_ENABLED", v)
        assert icon.provider({"ANTHROPIC_API_KEY": "k"}).name == "anthropic", v
    monkeypatch.delenv("ICON_LLM_ENABLED")
    assert icon.provider({"ANTHROPIC_API_KEY": "k", "ICON_LLM_ENABLED": "off"}).reason == "off"  # or in secrets


# ---- prompt and [n] citations
def test_prompt_numbers_the_documents_and_asks_for_citations():
    src = icon.gather_sources(ART, get=fake_web([])).items
    prompt, docs = icon.build_prompt("Palette: #112233 40%", src, ART, "zh")
    assert len(docs) == len(src) + 1 and docs[-1].kind == "level1"
    for i, d in enumerate(docs, 1):
        assert f"[{i}] {d.title}" in prompt
    assert f"({src[0].url})" in prompt and "Palette: #112233 40%" in prompt
    assert icon.L2 in prompt and icon.L3 in prompt and "Amedeo Modigliani, Portrait of Paul Alexandre (1909)" in prompt
    assert "繁體中文" in prompt
    assert "[1] or [2][3]" in icon.SYSTEM and "never add a fact" in icon.SYSTEM


@pytest.mark.parametrize("text, want", [
    ("A [1]. B [2][3], c. D.", [("A.", [0]), (" B,", [1, 2]), (" c.", []), (" D.", [])]),
    ("Dated 1909 [1, 3-4].", [("Dated 1909.", [0, 2, 3])]),
    ("Out of range [7]. Zero [0].", [("Out of range.", []), (" Zero.", [])]),
    ("畫中人物是保羅 [1]。他坐著。年代為1909年 [2]。", [("畫中人物是保羅。", [0]), ("他坐著。", []), ("年代為1909年。", [1])]),
    ("No citations at all.", [("No citations at all.", [])]),
    ("Ends with a citation [2]", [("Ends with a citation", [1])]),
])
def test_parse_cited(text, want):
    assert [(s.text, s.cites) for s in icon.parse_cited(text, 4)] == want


def test_split_levels_strips_markdown_and_markers():
    l2, l3 = icon.split_levels(f"{icon.L2}\n**A** [1].\n{icon.L3}\nB [2].", 3)
    assert [(s.text, s.cites) for s in l2] == [("A.", [0])] and [(s.text, s.cites) for s in l3] == [("B.", [1])]
    l2, l3 = icon.split_levels("Only level two [1].", 3)
    assert l2[0].cites == [0] and l3 == []


# ---- Claude (Anthropic API)
def test_claude_matched_returns_cited_levels_2_and_3(claude):
    src = icon.gather_sources(ART, get=fake_web([])).items
    a, docs = icon.analyse(IMG, "L1", src, ART, "en", CLAUDE)
    assert a.error is None and not a.unconfirmed and not a.template and a.provider == "anthropic"
    # a citation covers the text before it: ", shown seated." (from the image) and "[9]" (no such document) are uncited
    assert [(s.text.strip(), s.cites) for s in a.level2] == [("The sitter is Paul Alexandre,", [0]),
                                                             ("shown seated.", []), ("He wears a dark suit.", [])]
    assert a.level3[0].cites == [1] and docs[1].kind == "wikidata"
    (req,) = claude.requests
    assert claude.keys == ["test-key"]
    assert req["model"] == "claude-haiku-5-5" and req["max_tokens"] == icon.MAX_OUTPUT_TOKENS == 800
    assert req["thinking"] == {"type": "disabled"} and req["system"] == icon.SYSTEM
    image, text = req["messages"][0]["content"]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/jpeg"
    assert image["cache_control"] == {"type": "ephemeral"}  # the prompt-cache breakpoint: SYSTEM + the image
    assert text["type"] == "text" and "[2] Wikidata Q139401816" in text["text"]


def test_image_sent_is_at_most_1024_px_and_without_exif(claude):
    import base64
    import io
    big = Image.new("RGB", (3000, 2000), (120, 80, 40))
    icon.analyse(big, "L1", [], ART, "en", CLAUDE)
    sent = Image.open(io.BytesIO(base64.b64decode(claude.requests[0]["messages"][0]["content"][0]["source"]["data"])))
    assert icon.IMAGE_MAX_PX == 1024 and sent.size == (1024, 683) and sent.format == "JPEG" and not sent.getexif()
    for lang in LANGS:  # the opt-in note states the same limit
        assert "1024" in i18n.t(lang, "icon_ai_x_anthropic", model=icon.CLAUDE_MODEL)


def test_claude_unmatched_gets_only_unconfirmed_hypotheses(claude):
    claude.text = icon.L2 + "\nThe figure could be a saint [1].\n" + icon.L3 + "\nShould be dropped [1]."
    a, docs = icon.analyse(IMG, "L1 text", [], None, "en", CLAUDE)
    prompt = prompt_of(claude.requests[0])
    assert "not identified" in prompt and icon.L3 not in prompt and "[1] Level 1" in prompt
    assert a.unconfirmed and a.level3 == [] and [d.kind for d in docs] == ["level1"]
    # "a saint" is not something Level 1 contains (so not [1]), and naming a saint needs a source (so not [image]):
    # the sentence is shown uncited
    s0 = a.level2[0]
    assert s0.cites == [] and not s0.image and s0.flags == ["level1", "named"]


@pytest.mark.parametrize("status, etype, code, kind", [
    (401, "authentication_error", None, "auth"), (403, "permission_error", None, "auth"),
    (402, "billing_error", None, "billing"), (429, "rate_limit_error", "enforced_spend_limit_reached", "billing"),
    (429, "rate_limit_error", None, "rate"), (500, "api_error", None, "busy"), (529, "overloaded_error", None, "busy"),
    (404, "not_found_error", None, "api"), (400, "invalid_request_error", None, "api")])
def test_claude_api_errors_fall_back_to_the_template(claude, status, etype, code, kind):
    claude.raises = api_error(status, etype, code)
    src = icon.gather_sources(ART, get=fake_web([])).items
    a, _ = icon.analyse(IMG, "L1", src, ART, "en", CLAUDE)
    assert a.error == kind and a.template and a.level3 == []
    assert a.detail == f"HTTP {status} {etype}"  # status and error type only: never the key or the prompt
    assert [s.label for s in a.level2] == ["depicts", "inception", "collection", "summary", "museum_subjects"]


@pytest.mark.parametrize("which", ["connection", "timeout", "other"])
def test_claude_connection_and_unexpected_errors_never_raise(claude, which):
    import anthropic
    import httpx2
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    claude.raises = {"connection": anthropic.APIConnectionError(request=req), "timeout": anthropic.APITimeoutError(req),
                     "other": ValueError("unexpected")}[which]
    a, _ = icon.analyse(IMG, "L1", [], ART, "en", CLAUDE)
    assert a.template and a.error == ("api" if which == "other" else "connection")
    assert a.detail == {"connection": "APIConnectionError", "timeout": "APITimeoutError", "other": "ValueError"}[which]


def test_claude_refusal_truncation_and_empty(claude):
    claude.text, claude.stop_reason = "", "refusal"
    assert icon.analyse(IMG, "L1", [], ART, "en", CLAUDE)[0].error == "refused"
    icon.clear_answer_cache()
    claude.text, claude.stop_reason = icon.L2 + "\nA [1]", "max_tokens"
    a, _ = icon.analyse(IMG, "L1", [], ART, "en", CLAUDE)
    assert a.error == "truncated" and not a.template and a.level2[0].text == "A"
    icon.clear_answer_cache()
    claude.text, claude.stop_reason = "   ", "end_turn"
    a, _ = icon.analyse(IMG, "L1", [], ART, "en", CLAUDE)
    assert a.error == "empty" and a.template


def test_answer_cache_reuses_only_identical_requests(claude, monkeypatch):
    """Keyed by the image's SHA-256 + provider + model + PROMPT_VERSION (+ a prompt hash: language, sources, Level 1),
    so a rerun, or another session asking the same thing, is not billed again."""
    src = icon.gather_sources(ART, get=fake_web([])).items
    ask = lambda img=IMG, lang="en", prov=CLAUDE, sha=None: icon.analyse(img, "L1", src, ART, lang, prov,  # noqa: E731
                                                                         image_sha256=sha)[0]
    first = ask()
    assert len(claude.requests) == 1 and first.level2
    again = ask()
    assert len(claude.requests) == 1 and [s.text for s in again.level2] == [s.text for s in first.level2]  # cached
    ask(img=Image.new("RGB", (64, 48), (10, 80, 40)))                            # another image
    ask(lang="zh")                                                              # another language (prompt)
    ask(prov=icon.Provider("anthropic", "claude-sonnet-5-5", key="test-key"))   # another model
    ask(sha="a" * 64)                                                           # the app's upload hash
    assert len(claude.requests) == 5
    ask(sha="a" * 64)
    assert len(claude.requests) == 5
    monkeypatch.setattr(icon, "PROMPT_VERSION", "next")                         # a new prompt version
    ask()
    assert len(claude.requests) == 6
    key = icon.answer_key("a" * 64, CLAUDE, "p")
    assert key[:4] == ("a" * 64, "anthropic", "claude-haiku-5-5", "next") and len(key[4]) == 64
    assert "test-key" not in repr(key)


def test_answer_cache_skips_errors_keeps_cut_off_answers_and_is_bounded(claude, monkeypatch):
    claude.raises = api_error(429, "rate_limit_error")
    icon.analyse(IMG, "L1", [], ART, "en", CLAUDE); icon.analyse(IMG, "L1", [], ART, "en", CLAUDE)
    assert len(claude.requests) == 2  # a failure is asked again
    claude.raises, claude.text, claude.stop_reason = None, icon.L2 + "\nA [1]", "max_tokens"
    icon.analyse(IMG, "L1", [], ART, "en", CLAUDE); a, _ = icon.analyse(IMG, "L1", [], ART, "en", CLAUDE)
    assert len(claude.requests) == 3 and a.error == "truncated"  # a cut-off answer is kept: not billed twice
    claude.stop_reason = "end_turn"
    monkeypatch.setattr(icon, "ANSWER_CACHE_MAX", 2)
    for i in range(3):
        icon.analyse(IMG, "L1", [], ART, "en", CLAUDE, image_sha256=str(i))
    assert len(icon._ANSWERS) == 2 and ("0", "anthropic") not in {k[:2] for k in icon._ANSWERS}  # oldest dropped
    src = (APP / "iconography.py").read_text(encoding="utf-8")
    assert "open(" not in src.split("_ANSWERS: OrderedDict")[1].split("def analyse")[0]  # memory only


def _http(monkeypatch, seen, status, body):
    """The real anthropic SDK with only its HTTP layer mocked: every request gets this response."""
    import httpx2

    def handle(self, request):
        import json
        assert str(request.url) == "https://api.anthropic.com/v1/messages"
        seen.append((request.headers.get("authorization"), json.loads(request.content)))  # SDK 2.x: a bearer key
        return httpx2.Response(status, request=request, json=body)
    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(icon, "_client", REAL_CLIENT)


OK_BODY = {"id": "msg_test", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
           "content": [{"type": "text", "text": GOOD}], "stop_reason": "end_turn", "stop_sequence": None,
           "usage": {"input_tokens": 1500, "output_tokens": 120, "cache_creation_input_tokens": 1400,
                     "cache_read_input_tokens": 0}}


def test_real_sdk_request_body_and_answer(monkeypatch):
    seen = []
    _http(monkeypatch, seen, 200, OK_BODY)
    src = icon.gather_sources(ART, get=fake_web([])).items
    a, _ = icon.analyse(IMG, "L1", src, ART, "zh", icon.Provider("anthropic", icon.CLAUDE_MODEL, key="dummy"))
    (key, body), = seen
    assert key == "Bearer dummy" and body["model"] == "claude-haiku-5-5" and body["max_tokens"] == 800
    assert body["thinking"] == {"type": "disabled"} and body["system"] == icon.SYSTEM
    assert body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "繁體中文" in body["messages"][0]["content"][1]["text"]
    assert a.error is None and a.level2[0].cites == [0] and a.level3[0].cites == [1]


@pytest.mark.parametrize("status, etype, code, kind", [(429, "rate_limit_error", None, "rate"),
                                                        (402, "billing_error", None, "billing"),
                                                        (401, "authentication_error", None, "auth"),
                                                        (529, "overloaded_error", None, "busy")])
def test_real_sdk_errors_fall_back(monkeypatch, status, etype, code, kind):
    seen = []
    _http(monkeypatch, seen, status, {"type": "error", "error": {"type": etype, "message": "x"}})
    src = icon.gather_sources(ART, get=fake_web([])).items
    a, _ = icon.analyse(IMG, "L1", src, ART, "en", icon.Provider("anthropic", icon.CLAUDE_MODEL, key="dummy"))
    assert len(seen) == 1  # MAX_RETRIES 0 here
    assert a.error == kind and a.template and a.level2[0].label == "depicts" and a.level3 == []
    assert a.detail == f"HTTP {status} {etype}"


@pytest.mark.parametrize("lang", LANGS)
def test_real_sdk_billing_error_page_shows_reason_and_template(gallery_app, monkeypatch, lang):
    seen = []
    _http(monkeypatch, seen, 402, {"type": "error", "error": {"type": "billing_error", "message": "x"}})
    monkeypatch.setattr(icon, "http_get", fake_web([]))
    monkeypatch.setenv("ICON_LLM_ENABLED", "on")
    gallery_app.secrets["ANTHROPIC_API_KEY"] = "dummy"
    at = open_example(gallery_app, lang)
    ai_box(at)[0].check().run()
    assert not at.exception, at.exception
    html = html_of(at)
    assert len(seen) == 1
    level2 = next(m.value for m in at.markdown if '<div class="af-summary">' in m.value)
    assert escape(i18n.t(lang, "icon_ai_billing")) in level2
    detail = escape(i18n.t(lang, "icon_ai_detail", detail="HTTP 402 billing_error"))
    how = next(e for e in at.expander if e.label == i18n.t(lang, "icon_how_h"))
    assert detail not in level2 and detail in " ".join(m.value for m in how.markdown)  # the status, no key
    assert "dummy" not in html
    assert escape(i18n.t(lang, "icon_s_depicts", v="Paul Alexandre")) in level2
    assert escape(i18n.t(lang, "icon_ai_l3_by")) not in html


# ---- [image] marker and the post-checks
LEVEL1 = ("Palette (share of the image; approximate colour names): #5A3B22 (dark brown) 30%, #A0703C (brown) 22%, "
          "#2B1D14 (very dark brown) 18%\n"
          "Visual description: A moderately bright image with high contrast and warm, muted colours.\n"
          "Visual attributes: Mean luminance 0.452; Mean saturation 0.310; Warm-colour share 52.3%; Cool-colour share 6.0%\n"
          "Expressional qualities (the emotion model's estimate of how ArtEmis annotators would respond): "
          "Awe 36.0%, Contentment 30.9%")
DOCS = [icon.wikiart_source(ART), icon.Source("level1", "Level 1", "", LEVEL1)]  # [1] WikiArt, [2] Level 1


def test_image_marker_is_parsed_and_not_a_link():
    segs = icon.parse_cited("Figures gather around a table [image]. Dated 1909 [1]. Both [1][image]. 坐著的人 [image]。", 2)
    got = [(s.text.strip(), s.cites, s.image) for s in segs]
    assert got == [("Figures gather around a table.", [], True), ("Dated 1909.", [0], False), ("Both.", [0], True),
                   ("坐著的人。", [], True)]


@pytest.mark.parametrize("sentence", [
    "A group of figures gathers beside a seated mother and child near a rustic wooden structure, captured with high "
    "luminance contrast and moderate overall brightness [2].",
    "The composition features a man standing against a muted background [2].",
    "畫中一群人物聚集在坐著的母親與孩子旁，靠近一座簡陋的木造建築，整體亮度中等、對比高 [2]。",
])
def test_level1_cited_for_what_it_does_not_contain_becomes_image(sentence):
    (s,) = icon.check_segments(icon.parse_cited(sentence, 2), DOCS)
    assert s.cites == [] and s.image and "level1" in s.flags


@pytest.mark.parametrize("sentence", [
    "Warm colours account for 52.3% of the image, while cool colours account for 6.0% [2].",
    "The palette is dominated by dark tones, with the primary shade #5A3B22 covering 30% of the area [2].",
    "The artwork displays moderate brightness, high contrast and predominantly warm, muted colours [2].",
    "The emotion model estimates that ArtEmis annotators would respond mainly with awe (36.0%) and contentment "
    "(30.9%) [2].",
    "The documents do not state the symbolic meaning of the setting or the figures [1][2].",  # an absence statement
    "暖色佔52.3%，冷色佔6.0% [2]。",
    "情緒模型估計 ArtEmis 標註者的反應以敬畏（36.0%）為主 [2]。",
    # e2e run 2 (Modigliani): re-marked [image] by mistake before plurals and "indicate" were known
    "Emotion predictions indicate that the emotion model estimates ArtEmis annotators would respond primarily with "
    "awe at 36.0%, contentment at 30.9%, something else at 17.0% and sadness at 11.1% [2].",
    "The visual palette consists predominantly of dark hues, with specific palette shares including 43 percent and "
    "33 percent for dark brownish tones [2].",
])
def test_level1_cited_for_what_it_contains_is_kept(sentence):
    (s,) = icon.check_segments(icon.parse_cited(sentence, 2), DOCS)
    assert 1 in s.cites and not s.image and "level1" not in s.flags


def test_model_marked_image_for_a_man_standing_is_kept_and_other_documents_untouched():
    segs = icon.check_segments(icon.parse_cited(
        "Executed in the style of Expressionism [1]. A man is shown standing against a muted background [image].", 2), DOCS)
    assert [(s.cites, s.image) for s in segs] == [([0], False), ([], True)]


@pytest.mark.parametrize("sentence, flagged", [
    ("An emotional analysis of the work estimates that viewers experience awe at 36.0% [2].", True),
    ("Viewers feel a deep sense of awe [2].", True),
    ("The dark palette evokes fear in viewers [2].", True),
    ("The audience would feel contentment [2].", True),
    ("觀者會感到敬畏與滿足 [2]。", True),
    ("令人感到恐懼 [2]。", True),
    ("The emotion model's estimate of how ArtEmis annotators would respond is mainly awe (36.0%) [2].", False),
    ("ArtEmis annotators would most often respond with awe, by the model's estimate [2].", False),
    ("情緒模型估計 ArtEmis 標註者的反應以敬畏為主 [2]。", False),
])
def test_emotion_wording_check(sentence, flagged):
    (s,) = icon.check_segments(icon.parse_cited(sentence, 2), DOCS)
    assert ("emotion" in s.flags) is flagged


def test_prompt_states_the_image_and_emotion_rules():
    for rule in ("[image]", "never cite a document for something that is only visible",
                 "how ArtEmis annotators would respond", "never as what viewers feel, experience or perceive",
                 "cite it only for those"):
        assert rule in icon.SYSTEM, rule
    assert icon.PROMPT_VERSION not in ("2026-12-07.1", "2026-12-07.2")  # bumped: old cached answers are not reused
    for rule in ("pre-iconographic", "a woman holds an infant on her lap", "never name figures, saints, stories, "
                 "subjects or symbols", "for colour names only those it lists"):
        assert rule in icon.SYSTEM, rule


# ---- pre-iconographic [image] sentences and colour names
PERUGINO_DOCS = [icon.Source("wikidata", "Wikidata Q3201480", "https://www.wikidata.org/wiki/Q3201480",
                             "depicts: Biblical Magi; Joseph; ox", [("depicts", "Biblical Magi; Joseph; ox")]),
                 icon.Source("level1", "Level 1", "", LEVEL1)]  # [1] Wikidata, [2] Level 1
PERUGINO_L2 = ("In the image, a group of figures gathers around the Virgin Mary, who holds the Christ Child on her lap "
               "beside Saint Joseph, under a wooden shelter near an ox. [image] An elderly man kneels reverently before "
               "the child, while other elaborately dressed men stand nearby carrying vessels. [image] Above the scene, "
               "light rays descend from a star in the sky. [image] This scene depicts the Biblical Magi engaged in the "
               "adoration of the Magi, a classic subject of religious art.[1]")


def test_perugino_image_sentences_that_name_figures_become_uncited():
    segs = icon.check_segments(icon.split_levels(PERUGINO_L2, 2)[0], PERUGINO_DOCS)
    got = [(s.text.strip()[:40], s.cites, s.image, "named" in s.flags) for s in segs]
    assert got == [
        ("In the image, a group of figures gathers", [], False, True),   # Virgin Mary, Christ Child, Saint Joseph
        ("An elderly man kneels reverently before ", [], True, False),   # only what is visible
        ("Above the scene, light rays descend from", [], True, False),   # a star is an object, not a symbol named
        ("This scene depicts the Biblical Magi eng", [0], False, False),  # an identification with its source
    ]


@pytest.mark.parametrize("sentence, named", [
    ("A woman holds an infant on her lap [image].", False),
    ("An ox stands behind the group [image].", False),                    # a lower-case depicts term: an object
    ("Three richly dressed men, the Biblical Magi, kneel [image].", True),  # a capitalised depicts term
    ("Three men kneel; one is the magus [image].", True),                 # an iconographic name
    ("An angel hovers above the group [image].", True),
    ("A man resembling Napoleon stands in the foreground [image].", True),  # any other proper name
    ("一名女子抱著嬰兒 [image]。", False),
    ("聖母瑪利亞抱著聖嬰 [image]。", True),
    ("The Virgin holds the Child [1][image].", False),                     # cited: the source carries the naming
])
def test_named_figure_check(sentence, named):
    (s,) = icon.check_segments(icon.parse_cited(sentence, 2), PERUGINO_DOCS)
    assert ("named" in s.flags) is named and s.image is (not named)


@pytest.mark.parametrize("sentence, beyond", [
    ("Dark brown tones dominate the palette [2].", False),     # Level 1 names brown
    ("The palette is mostly brownish [2].", False),
    ("Dark blue tones dominate the palette [2].", True),       # Level 1 names no blue: AI description
    ("Golden highlights cover 22% of the image [2].", True),
    ("畫面以褐色調為主 [2]。", False),
    ("畫面以藍色調為主 [2]。", True),
])
def test_colour_names_count_only_if_level1_names_them(sentence, beyond):
    (s,) = icon.check_segments(icon.parse_cited(sentence, 2), DOCS)
    assert (s.cites == [] and s.image) is beyond


@pytest.mark.parametrize("code, name", [("#152A32", "very dark blue"), ("#FFFFFF", "white"), ("#000000", "black"),
                                        ("#808080", "grey"), ("#8B4513", "dark brown"), ("#FF0000", "red"),
                                        ("#2E8B57", "green"), ("#5A3B22", "dark brown")])
def test_colour_name(code, name):
    import visual
    assert visual.colour_name(code) == name


# ---- Wikidata: timeout, retry, the source cache, same-title works
def test_wikidata_gets_20_s_others_8_s(monkeypatch):
    import requests
    seen = []

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {}
    monkeypatch.setattr(requests, "get", lambda url, **kw: seen.append((url, kw["timeout"])) or R())
    icon.http_get(icon.WIKIDATA_SPARQL, {"query": "x"}); icon.http_get(icon.WIKIPEDIA_SUMMARY + "X")
    assert seen == [(icon.WIKIDATA_SPARQL, 20), (icon.WIKIPEDIA_SUMMARY + "X", 8)]


def test_wikidata_is_retried_once_and_others_not():
    calls = []
    web = fake_web(calls)
    failed_once = set()

    def flaky(url, params=None):
        q = (params or {}).get("query", "")
        if url == icon.WIKIDATA_SPARQL and q not in failed_once:  # every Wikidata query times out the first time
            failed_once.add(q)
            raise TimeoutError("slow")
        return web(url, params)
    s = icon.gather_sources(ART, get=flaky)
    assert s.failed == [] and [x.kind for x in s.items] == ["wikiart", "wikidata", "wikipedia", "wikipedia", "museum"]
    calls.clear()
    s = icon.gather_sources(ART, get=fake_web(calls, fail=("wikipedia.org",)))
    assert "Wikipedia" in s.failed
    assert sum("wikipedia.org" in u for u, _ in calls) == 2  # artwork and artist pages, one attempt each


def test_source_cache_keeps_only_complete_lookups():
    calls = []
    icon.cached_sources(ART, get=fake_web(calls)); n = len(calls)
    icon.cached_sources(ART, get=fake_web(calls))
    assert n > 0 and len(calls) == n  # second lookup from memory
    other = dict(ART, artwork_id="Expressionism/amedeo-modigliani_other-1909")
    icon.cached_sources(other, get=fake_web(calls, fail=("wikipedia.org",))); m = len(calls)
    icon.cached_sources(other, get=fake_web(calls, fail=("wikipedia.org",)))
    assert len(calls) > m  # a lookup with a failure is not kept


def test_answer_not_cached_when_a_source_failed(claude):
    for _ in range(2):
        icon.analyse(IMG, "L1", [], ART, "en", CLAUDE, sources_complete=False)
    assert len(claude.requests) == 2
    for _ in range(2):
        icon.analyse(IMG, "L1", [], ART, "en", CLAUDE, sources_complete=True)
    assert len(claude.requests) == 3


def _same_title(years):
    """Wikidata rows: the artist Q5827 with several works labelled "Adoration of the Magi" (inception years)."""
    def get(url, params=None):
        q = (params or {}).get("query", "")
        if 'P6002 "pietro-perugino/' in q:
            return {"results": {"bindings": []}}
        rows = [{"c": {"value": "http://www.wikidata.org/entity/Q5827"}, "i": {"value": f"http://www.wikidata.org/entity/Q{y}"},
                 "l": {"value": "Adoration of the Magi"}, "y": {"value": str(y)}} for y in years]
        rows.append({"c": {"value": "http://www.wikidata.org/entity/Q5827"}, "i": {"value": "http://www.wikidata.org/entity/Q9"},
                     "l": {"value": "Saint Sebastian"}, "y": {"value": "1473"}})
        return {"results": {"bindings": rows}}
    return get


PERUGINO = {"artwork_id": "Early_Renaissance/pietro-perugino_the-adoration-of-the-magi-1473", "artist": "Pietro Perugino",
            "title": "The Adoration of the Magi", "year": "1473", "style": "Early Renaissance"}


@pytest.mark.parametrize("years, year, want", [
    ([1510, 1521, 1470], "1473", "Q1470"),   # the Perugino case: nearest within 5 years, unique
    ([1468, 1478], "1473", None),            # two equally near: ambiguous
    ([1510, 1521], "1473", None),            # none within 5 years
    ([1510, 1470], "", None),                # no year to decide: ambiguous
    ([1470], "", "Q1470"),                   # a single same-title work by the artist
])
def test_same_title_works_resolved_by_artist_and_nearest_year(years, year, want):
    qid, artist = icon.wikidata_link(dict(PERUGINO, year=year), _same_title(years))
    assert artist == "Q5827" and qid == want


CRANACH = {"artwork_id": "Northern_Renaissance/lucas-cranach-the-elder_arrest-of-christ-1538",
           "artist": "Lucas Cranach the Elder", "title": "Arrest of Christ", "year": "1538", "style": "Northern Renaissance"}


def _cranach(works):
    """Wikidata rows: the artist Q191748 and his works [(QID, English label, year)]."""
    def get(url, params=None):
        q = (params or {}).get("query", "")
        if 'P6002 "lucas-cranach-the-elder/' in q:
            return {"results": {"bindings": []}}
        return {"results": {"bindings": [
            {"c": {"value": "http://www.wikidata.org/entity/Q191748"}, "i": {"value": f"http://www.wikidata.org/entity/{i}"},
             "l": {"value": label}, "y": {"value": str(y)}} for i, label, y in works]}}
    return get


@pytest.mark.parametrize("works, want", [
    # the real case (Kunsthistorisches Museum GG 860): the same words in another order, the same year
    ([("Q27981564", "Christ's Arrest", 1538), ("Q116962113", "The Betrayal and Capture of Christ", 1515)], "Q27981564"),
    ([("Q1", "Christ’s Arrest", 1538)], "Q1"),                         # typographic apostrophe
    ([("Q1", "Christ's Arrest", 1537)], None),                         # another year: not the same work
    ([("Q1", "Christ's Arrest", 1538), ("Q2", "The Arrest of Christ", 1538)], "Q2"),  # an exact title wins
    ([("Q1", "Christ's Arrest", 1538), ("Q2", "Arrest: Christ", 1538)], None),  # two candidates: ambiguous
    ([("Q1", "Arrest of Christ and Peter", 1538)], None),              # extra words: not the same title
])
def test_title_in_another_word_order_matches_only_with_the_same_year(works, want):
    qid, artist = icon.wikidata_link(CRANACH, _cranach(works))
    assert artist == "Q191748" and qid == want


def test_one_word_titles_never_use_the_word_order_fallback():
    art = dict(CRANACH, title="Portrait", artwork_id="X/lucas-cranach-the-elder_portrait-1538")
    assert icon.wikidata_link(art, _cranach([("Q1", "Portrait of a Man", 1538)]))[0] is None
    assert icon._title_words("Portrait") == frozenset({"portrait"})


# ---- the SDK missing
def test_anthropic_sdk_missing_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import fails
    a, _ = icon.analyse(IMG, "L1", [], ART, "en", CLAUDE)
    assert a.template and a.error == "api" and a.detail == "anthropic not installed"


# ---- template (no model)
def test_template_level2_lists_source_facts_with_citations(claude):
    src = icon.gather_sources(ART, get=fake_web([])).items
    a, docs = icon.analyse(IMG, "L1", src, ART, "en", TEMPLATE)
    assert a.template and a.error is None and a.level3 == [] and claude.requests == []  # nothing sent to a model
    got = [(s.label, s.text, docs[s.cites[0]].kind) for s in a.level2]
    assert got == [("depicts", "Paul Alexandre", "wikidata"), ("inception", "1909", "wikidata"),
                   ("collection", "Metropolitan Museum of Art", "wikidata"),
                   ("summary", "Portrait of Paul Alexandre is described here.", "wikipedia"),
                   ("museum_subjects", "Portraits", "museum")]
    assert all(slug in icon.FACT_SLUGS for slug, *_ in got)
    a, _ = icon.analyse(IMG, "L1", [], None, "en", TEMPLATE)  # unmatched: nothing to list
    assert a.level2 == [] and a.unconfirmed


def test_anthropic_only_no_gemini_or_ollama_left():
    """The final code calls Anthropic only: no Gemini or Ollama code, strings or dependencies; the same anthropic pin
    in both requirements files (the local demo and Streamlit Cloud)."""
    if not (ROOT / "streamlit_cloud").is_dir():
        pytest.skip("repository-only files (an extracted bundle)")
    files = [*APP.glob("*.py"), ROOT / "streamlit_cloud/streamlit_app.py", APP / "requirements.txt",
             ROOT / "streamlit_cloud/requirements.txt", APP / "README.md", ROOT / ".gitignore"]
    for f in files:
        text = f.read_text(encoding="utf-8").lower()
        for word in ("gemini", "genai", "ollama", "generativelanguage"):
            assert word not in text, (f.name, word)
    pins = [{l.split("#")[0].strip() for l in (f).read_text(encoding="utf-8").splitlines() if l.startswith("anthropic")}
            for f in (APP / "requirements.txt", ROOT / "streamlit_cloud/requirements.txt")]
    assert pins[0] == pins[1] == {"anthropic==2.22.0"}
    assert (APP / ".streamlit/secrets.toml.example").read_text(encoding="utf-8").count("ANTHROPIC_API_KEY") >= 1


# ---- Level 2 without a model: cited sentences in both languages
PERU = {"artwork_id": "Early_Renaissance/pietro-perugino_the-adoration-of-the-magi-1473", "artist": "Pietro Perugino",
        "title": "The Adoration of the Magi", "year": "1473", "style": "Early Renaissance", "score": None}
IC_73B57 = ("adoration of the kings: the Wise Men present their gifts to the Christ-child (gold, frankincense and "
            "myrrh)")


def peru_web(calls):
    """Wikidata with an Iconclass notation (P1257) and Traditional Chinese labels, iconclass.org, Wikipedia."""
    E, PD = "http://www.wikidata.org/entity/", "http://www.wikidata.org/prop/direct/"

    def get(url, params=None):
        q = (params or {}).get("query", "")
        calls.append(url)
        if url == icon.WIKIDATA_SPARQL:
            if 'P6002 "pietro-perugino/the-adoration-of-the-magi-1473"' in q:
                return {"results": {"bindings": [{"i": {"value": E + "Q3201480"}}]}}
            if 'P6002 "pietro-perugino"' in q:
                return {"results": {"bindings": [{"c": {"value": E + "Q192235"}}]}}
            if "VALUES ?p" in q:
                return {"results": {"bindings": [
                    {"p": {"value": PD + "P180"}, "v": {"value": E + "Q207036"}, "vl": {"value": "Adoration of the Magi"},
                     "vt": {"value": "三王來朝"}},
                    {"p": {"value": PD + "P180"}, "v": {"value": E + "Q345"}, "vl": {"value": "Virgin Mary"},
                     "vh": {"value": "聖母瑪利亞"}},
                    {"p": {"value": PD + "P1257"}, "v": {"value": "73B57"}},
                    {"p": {"value": PD + "P276"}, "v": {"value": E + "Q1494"},
                     "vl": {"value": "Galleria Nazionale dell'Umbria"}}]}}
            if "?enwiki" in q:
                return {"results": {"bindings": [{"enwiki": {"value": "Adoration of the Magi (Perugino, Perugia)"}}]}}
            if "schema:about wd:Q192235" in q:
                return {"results": {"bindings": [{"n": {"value": "Pietro Perugino"}}]}}
            return {"results": {"bindings": []}}
        if url == icon.ICONCLASS_URL + "73B57.json":
            return {"n": "73B57", "txt": {"en": IC_73B57}}
        if url.startswith(icon.WIKIPEDIA_SUMMARY):
            from urllib.parse import unquote
            name = unquote(url.rsplit("/", 1)[-1]).replace("_", " ")
            return {"title": name, "extract": f"{name} is described here. Second sentence. Third.",
                    "content_urls": {"desktop": {"page": f"https://en.wikipedia.org/wiki/{url.rsplit('/', 1)[-1]}"}}}
        raise AssertionError(f"unexpected URL {url}")
    return get


SUBJECTS = icon.load_subjects(clip=CLIP)


@pytest.mark.parametrize("lang", LANGS)
def test_compose_level2_writes_one_cited_sentence_per_fact(lang):
    calls = []
    src = icon.gather_sources(PERU, get=peru_web(calls))
    assert src.failed == [] and icon.ICONCLASS_URL + "73B57.json" in calls
    blocks, docs = icon.compose_level2([(PERU, src, False)], lang, SUBJECTS)
    (b,) = blocks
    assert not b.similar and b.head == i18n.t(lang, "icon_s_who", artist="Pietro Perugino",
                                              title="The Adoration of the Magi", year=", 1473")
    got = [(seg.text, docs[seg.cites[0]].kind, docs[seg.cites[0]].url) for seg in b.segments]
    assert all(len(seg.cites) == 1 for seg in b.segments)
    t = lambda k, **kw: i18n.t(lang, k, **kw)  # noqa: E731
    sep = "；" if lang == "zh" else "; "
    depicts = sep.join(["三王來朝", "聖母瑪利亞"] if lang == "zh" else ["Adoration of the Magi", "Virgin Mary"])
    zh = t("icon_s_zh_label", label="三王朝拜") if lang == "zh" else ""
    wiki = "https://en.wikipedia.org/wiki/"
    assert got == [
        (t("icon_s_wikiart", style=t("icon_s_style", style=i18n.style(lang, "Early Renaissance"))), "wikiart",
         "https://www.wikiart.org/en/pietro-perugino/the-adoration-of-the-magi-1473"),
        (t("icon_s_depicts", v=depicts), "wikidata", "https://www.wikidata.org/wiki/Q3201480"),
        (t("icon_s_iconclass", v="73B57"), "wikidata", "https://www.wikidata.org/wiki/Q3201480"),
        (t("icon_s_location", v="Galleria Nazionale dell'Umbria"), "wikidata",  # no Chinese label: English
         "https://www.wikidata.org/wiki/Q3201480"),
        (t("icon_s_iconclass_text", n="73B57", text=IC_73B57, zh=zh), "iconclass", "https://iconclass.org/en/73B57"),
        (t("icon_s_summary", v="Adoration of the Magi (Perugino, Perugia) is described here. Second sentence."),
         "wikipedia", wiki + "Adoration_of_the_Magi_%28Perugino%2C_Perugia%29"),
        (t("icon_s_artist_summary", v="Pietro Perugino is described here. Second sentence."), "wikipedia",
         wiki + "Pietro_Perugino")]
    assert icon.block_notations([src]) == ["73B57"] and icon.subject_group("73B57") == "bible"
    if lang == "zh":
        assert "三王來朝" in got[1][0] and "早期文藝復興" in got[0][0] and "（即「三王朝拜」）" in got[4][0]


def test_iconclass_failure_is_reported_and_the_rest_kept():
    calls = []
    good = peru_web(calls)

    def get(url, params=None):
        if url.startswith(icon.ICONCLASS_URL):
            raise ConnectionError("offline")
        return good(url, params)
    src = icon.gather_sources(PERU, get=get)
    assert src.failed == ["Iconclass"] and {s.kind for s in src.items} == {"wikiart", "wikidata", "wikipedia"}


@pytest.mark.parametrize("lang", LANGS)
def test_unidentified_image_reports_the_top_k_similar_works(tmp_path, lang):
    rng = np.random.default_rng(5)
    a = unit(rng.normal(size=768))
    b, c, d = (with_similarity(a, x, seed=k) for k, x in ((2, 0.80), (3, 0.78), (4, 0.75)))
    dup = with_similarity(a, 0.995, seed=9)  # the same image as a, filed twice
    idx = _index_with(tmp_path / "i.npz", [a, dup, b, c, d])
    m = icon.match(idx, a, 1.5)  # a threshold no image reaches: not identified
    assert not m["recognised"] and m["reason"] == "threshold"
    ids = [n["artwork_id"] for n in m["neighbours"]]
    assert ids == ["Style/artist-0_work-0", "Style/artist-2_work-2", "Style/artist-3_work-3"]  # no duplicate
    works = [(n, icon.Sources([icon.wikiart_source(n)]), True) for n in m["neighbours"]]
    blocks, docs = icon.compose_level2(works, lang)
    assert [bl.similar for bl in blocks] == [True] * 3 and len(docs) == 3
    who = i18n.t(lang, "icon_s_who", artist="Artist 2", title="Work 2", year="")
    assert blocks[1].head == i18n.t(lang, "icon_s_similar_h", rank=2, who=who, score=f"{m['neighbours'][1]['score']:.3f}")
    assert [bl.segments[0].cites for bl in blocks] == [[0], [1], [2]]


# ---- possible subjects (CLIP zero-shot, local)
def test_subject_list_is_complete_and_bilingual():
    assert SUBJECTS is not None and len(SUBJECTS.rows) == len(SUBJECTS.embeddings) >= 40
    groups = {"bible", "saint", "myth", "landscape", "daily", "history", "portrait", "still_life", "general"}
    notations = [r["notation"] for r in SUBJECTS.rows]
    assert len(set(notations)) == len(notations)
    for r in SUBJECTS.rows:
        assert r["en"] and r["zh"] and r["iconclass"] and r["prompt"] and r["group"] in groups, r
        assert not re.search(r"[\u4e00-\u9fff]", r["en"]) and re.search(r"[\u4e00-\u9fff]", r["zh"]), r
    assert np.allclose(np.linalg.norm(SUBJECTS.embeddings, axis=1), 1, atol=1e-4)
    assert SUBJECTS.logit_scale == pytest.approx(100, rel=0.01)
    assert icon.load_subjects(clip="openai/clip-vit-base-patch32@abc") is None  # another CLIP: no suggestions


def test_possible_subjects_ranks_the_matching_subject_first():
    i = [r["notation"] for r in SUBJECTS.rows].index("73B57")
    subs = icon.possible_subjects(SUBJECTS, 3 * SUBJECTS.embeddings[i], within=1.0)  # any scale: normalised
    assert len(subs) == icon.TOP_SUBJECTS and subs[0][0]["notation"] == "73B57"
    sims = [x for _, x in subs]  # raw cosine similarities, not a distribution
    assert sims == sorted(sims, reverse=True) and sims[0] == pytest.approx(1.0, abs=1e-5)
    assert all(-1 <= x <= 1 for x in sims) and sims[1] < 0.99
    assert icon.possible_subjects(SUBJECTS, np.ones(512)) == [] and icon.possible_subjects(None, np.ones(768)) == []
    assert icon.possible_subjects(SUBJECTS, None) == []
    # by default, subjects far below the best are left out: here only the exact match remains
    assert [r["notation"] for r, _ in icon.possible_subjects(SUBJECTS, SUBJECTS.embeddings[i])] == ["73B57"]


def test_possible_subjects_leave_out_those_more_than_0_04_below_the_best():
    assert icon.SUBJECT_WITHIN == 0.04
    rng = np.random.default_rng(1)
    counts = set()
    for _ in range(200):  # mixtures of two or three subjects plus noise: every size from 1 to 3 occurs
        w = rng.dirichlet([1, 1, 1])
        e = sum(wi * SUBJECTS.embeddings[j] for wi, j in zip(w, rng.choice(len(SUBJECTS.rows), 3, replace=False)))
        e = e + rng.normal(0, 0.01, e.shape)
        full = icon.possible_subjects(SUBJECTS, e, within=1.0)
        subs = icon.possible_subjects(SUBJECTS, e)
        top = full[0][1]
        assert subs == [(r, x) for r, x in full if x >= top - 0.04]  # a prefix of the top 3, the best always kept
        assert 1 <= len(subs) <= icon.TOP_SUBJECTS
        counts.add(len(subs))
    assert counts == {1, 2, 3}


def test_every_subject_has_a_wikidata_item_for_its_examples():
    qids = [r["wikidata"] for r in SUBJECTS.rows]
    assert all(re.fullmatch(r"Q[1-9]\d*", q) for q in qids) and len(set(qids)) == len(qids)
    pinned = {"61B": "Q134307", "11H(JOHN THE BAPTIST)": "Q40662", "73B57": "Q488841", "31A": "Q10791", "25H": "Q107425"}
    assert {r["notation"]: r["wikidata"] for r in SUBJECTS.rows if r["notation"] in pinned} == pinned


@pytest.mark.parametrize("lang", LANGS)
def test_examples_link_is_a_wikidata_image_grid_of_paintings_with_the_subject(lang):
    from urllib.parse import unquote, urlsplit
    for r in SUBJECTS.rows:
        u = icon.examples_url(r["wikidata"], lang)
        parts = urlsplit(u)
        assert (parts.scheme, parts.netloc, parts.path) == ("https", "query.wikidata.org", "/embed.html"), u
        assert not parts.query and " " not in u and "\n" not in u
        q = unquote(parts.fragment)
        assert q == icon.examples_query(r["wikidata"], lang)
        assert q.startswith("#defaultView:ImageGrid\n")
        assert f"{{ ?painting wdt:P180 wd:{r['wikidata']} }} UNION {{ ?painting wdt:P921 wd:{r['wikidata']} }}" in q
        assert "?painting wdt:P31 wd:Q3305213 ; wdt:P18 ?image ." in q  # paintings, with a Commons image
    q = icon.examples_query("Q134307", lang)
    langs = '"zh-tw,zh-hant,zh-hk,en"' if lang == "zh" else '"en"'
    assert f"wikibase:language {langs}" in q and "zh-hans" not in q and "zh-cn" not in q and '"zh,' not in q
    for bad in ("", "Q", "Q0", "P180", "Q1 }", "q42"):
        with pytest.raises(ValueError):
            icon.examples_url(bad, lang)


@pytest.mark.parametrize("notation, url", [
    ("73B57", "https://iconclass.org/en/73B57"),
    ("11H(JOHN THE BAPTIST)", "https://iconclass.org/en/11H%28JOHN%20THE%20BAPTIST%29"),
    ("11HH(MARY MAGDALENE)", "https://iconclass.org/en/11HH%28MARY%20MAGDALENE%29"),
    ("95A(PARIS)", "https://iconclass.org/en/95A%28PARIS%29"),
])
def test_iconclass_url_is_the_canonical_definition_page(notation, url):
    """The form iconclass.org redirects to (checked by replaying the page's own requests for all 46 notations)."""
    assert icon.iconclass_url(notation) == url


def test_every_curated_iconclass_link_is_well_formed():
    from urllib.parse import unquote, urlsplit
    for r in SUBJECTS.rows:
        u = icon.iconclass_url(r["notation"])
        parts = urlsplit(u)
        assert (parts.scheme, parts.netloc) == ("https", "iconclass.org") and parts.path.startswith("/en/"), u
        assert re.fullmatch(r"/en/[A-Za-z0-9%]+", parts.path), u  # spaces and brackets percent-encoded
        assert not parts.query and not parts.fragment and unquote(parts.path[4:]) == r["notation"], u


@pytest.mark.parametrize("notation, group", [("73B57", "bible"), ("11F4", "bible"), ("11H(JEROME)", "saint"),
                                             ("92C4", "myth"), ("25H2", "landscape"), ("41C5", "daily"),
                                             ("41C", "still_life"), ("45H3", "history"), ("61B2", "portrait"),
                                             ("31A", "general"), ("", "general")])
def test_subject_group(notation, group):
    assert icon.subject_group(notation) == group


def test_subject_groups_of_the_list_agree_with_the_notation_rules():
    for r in SUBJECTS.rows:
        assert icon.subject_group(r["notation"]) == r["group"], r


def test_source_lookup_is_on_by_default_and_can_be_switched_off(monkeypatch):
    monkeypatch.delenv("ICON_SOURCES")
    assert icon.sources_enabled() and icon.sources_enabled({}) and icon.sources_enabled({"ICON_SOURCES": "on"})
    assert not icon.sources_enabled({"ICON_SOURCES": "off"})
    for v, on in (("", True), ("1", True), ("yes", True), ("0", False), ("false", False), ("No", False), ("OFF", False)):
        monkeypatch.setenv("ICON_SOURCES", v)
        assert icon.sources_enabled() is on, v


@pytest.mark.parametrize("lang", LANGS)
def test_source_lookup_switched_off_looks_nothing_up(gallery_app, monkeypatch, lang):
    calls = []
    monkeypatch.setattr(icon, "http_get", lambda *a, **k: calls.append(a) or {})
    monkeypatch.setenv("ICON_SOURCES", "off")
    at = open_example(gallery_app, lang)
    html = html_of(at)
    assert calls == [] and ai_box(at) == [] and escape(i18n.t(lang, "icon_l2_src_h")) not in html
    assert escape(i18n.t(lang, "icon_q_portrait_1")) in html  # Level 3 still there


def test_llm_flag_is_on_by_default_and_off_needs_an_off_value(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    for v in ("0", "false", "no", "off", "OFF"):
        monkeypatch.setenv("ICON_LLM_ENABLED", v)
        assert not icon.llm_enabled() and icon.provider().name == "template", v
    for v in ("", "1", "true", "Yes", "on", "maybe"):
        monkeypatch.setenv("ICON_LLM_ENABLED", v)
        assert icon.llm_enabled() and icon.provider().name == "anthropic", v


# ================================================================ the app
def html_of(at):
    return " ".join(m.value for m in at.markdown)


@pytest.fixture
def gallery_app(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    monkeypatch.setenv("APP_MODE", "gallery")
    st.cache_data.clear()
    st.cache_resource.clear()
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=120)
    return at


def open_example(at, lang, i=EX):
    at.run()
    if lang != "en":
        at.radio(key="lang").set_value(lang).run()
    at.button(key=f"ex_{i}").click().run()
    assert not at.exception, at.exception
    return at


def provider_name():
    return f"Anthropic Claude, {icon.CLAUDE_MODEL}"


def ai_box(at):
    return [c for c in at.checkbox if c.key and c.key.startswith("icon_ai_")]


def with_claude(at, monkeypatch, key="test-key"):
    """The AI analysis on, with a test key given as the app's st.secrets (AppTest.secrets): the developer's own
    .streamlit/secrets.toml is never read by these tests."""
    monkeypatch.setenv("ICON_LLM_ENABLED", "on")
    at.secrets["ANTHROPIC_API_KEY"] = key
    return at


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("state", ["claude", "no_key", "off"])
def test_model_opt_in_off_by_default_and_no_network(gallery_app, claude, monkeypatch, lang, state):
    calls = []
    monkeypatch.setattr(icon, "http_get", lambda *a, **k: calls.append(a) or {})
    if state == "claude":
        with_claude(gallery_app, monkeypatch)
    elif state == "no_key":
        with_claude(gallery_app, monkeypatch, key="")  # enabled, but no key in secrets or the environment
    else:
        gallery_app.secrets["ANTHROPIC_API_KEY"] = "test-key"  # a key, but ICON_LLM_ENABLED off (the autouse fixture)
    at = open_example(gallery_app, lang)  # ICON_SOURCES off (tests/conftest.py): the lookup's own tests turn it on
    box = ai_box(at)
    html = html_of(at)
    no_key = escape(i18n.t(lang, "icon_ai_no_key"))
    if state == "claude":  # a tickbox, unticked: nothing is sent until the viewer ticks it
        want_label = i18n.t(lang, "icon_ai_opt_in", provider=provider_name())
        assert len(box) == 1 and box[0].value is False and box[0].label == want_label
        assert escape(i18n.t(lang, "icon_ai_x_anthropic", model=icon.CLAUDE_MODEL)) in html and no_key not in html
    elif state == "no_key":  # a friendly note instead of the tickbox; Level 2 from the sources
        assert box == [] and no_key in html
    else:  # switched off on purpose: no tickbox and no note
        assert box == [] and no_key not in html
    assert escape(i18n.t(lang, "icon_l2_note")) in html
    assert calls == [] and claude.requests == [] and claude.keys == []
    assert at.text_area[0].label == i18n.t(lang, "icon_l3_box")  # the participant's own box is still there


@pytest.mark.parametrize("lang", LANGS)
def test_claude_opt_in_shows_cited_levels_2_and_3_above_the_own_box(gallery_app, claude, monkeypatch, lang):
    monkeypatch.setattr(icon, "http_get", fake_web([]))
    at = open_example(with_claude(gallery_app, monkeypatch), lang)
    ai_box(at)[0].check().run()
    assert not at.exception, at.exception
    html = html_of(at)
    assert escape(i18n.t(lang, "icon_ai_l2_by")) in html and escape(i18n.t(lang, "icon_ai_l3_by")) in html
    assert escape(i18n.t(lang, "icon_how_model", provider=provider_name())) in html  # the model: "How this was found"
    assert escape(i18n.t(lang, "icon_badge_matched")) in html
    assert "The sitter is Paul Alexandre,<sup>" in html and "Painted in 1909.<sup>" in html
    assert 'href="https://www.wikiart.org/en/amedeo-modigliani/portrait-of-paul-alexandre-1909"' in html
    assert 'href="https://www.wikidata.org/wiki/Q139401816"' in html
    assert ">1</a></sup>" in html and ">2</a></sup>" in html and "[9]" not in html  # small numbers, no brackets
    assert escape(i18n.t(lang, "icon_sources_h")) in html
    assert escape(i18n.t(lang, "icon_ai_uncited")) in html  # "He wears a dark suit [9]": no such document
    assert escape(i18n.t(lang, "icon_l2_note")) in html  # the example's own metadata stays
    assert at.text_area[0].label == i18n.t(lang, "icon_l3_box")
    assert html.index(escape(i18n.t(lang, "icon_ai_l3_by"))) < html.index(escape(i18n.t(lang, "icon_l3_private")))
    assert len(claude.requests) == 1 and claude.keys == ["test-key"]
    assert ("繁體中文" in prompt_of(claude.requests[0])) == (lang == "zh")
    # the image was sent: the page must not say it stayed on the server
    assert escape(i18n.t(lang, "icon_ai_x_template")) not in html
    at.run()  # a rerun reuses the session's answer
    assert len(claude.requests) == 1


def test_a_new_session_reuses_the_answer_without_billing_again(claude, monkeypatch):
    """The answer cache is per process, not per session: a second viewer ticking the box for the same example and
    language gets the stored answer."""
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(icon, "http_get", fake_web([]))
    monkeypatch.setenv("APP_MODE", "gallery")
    for _ in range(2):
        at = with_claude(AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=120), monkeypatch)
        at = open_example(at, "en")
        ai_box(at)[0].check().run()
        assert not at.exception, at.exception
    assert len(claude.requests) == 1


@pytest.mark.parametrize("lang", LANGS)
def test_page_shows_seen_in_the_image_emotion_note_and_progress(gallery_app, claude, monkeypatch, lang):
    monkeypatch.setattr(icon, "http_get", fake_web([]))
    claude.text = (icon.L2 + "\nThe sitter is Paul Alexandre [1]. He sits with folded hands [image]. Viewers feel "
                   "uneasy, at 22.5% fear [6]. Saint Paul looks on [image].\n" + icon.L3 + "\nPainted in 1909 [2].")
    at = open_example(with_claude(gallery_app, monkeypatch), lang)
    ai_box(at)[0].check().run()
    assert not at.exception, at.exception
    html = html_of(at)
    seen = f'<sup class="af-seen" title="{escape(i18n.t(lang, "icon_seen_x"))}">*</sup>'
    assert "He sits with folded hands." + seen in html  # [image]: a small "*", not a link, and not grey
    assert escape(i18n.t(lang, "icon_seen_note")) in html  # explained once, under the paragraph
    assert escape(i18n.t(lang, "icon_flag_emotion")) in html
    assert f'<span class="af-uncited" title="{escape(i18n.t(lang, "icon_named_x"))}"> Saint Paul looks on.</span>' in html
    prompt = prompt_of(claude.requests[0])
    assert "approximate colour names" in prompt and re.search(r"#[0-9A-F]{6} \((very |)(dark |light |)[a-z -]+\) \d+%", prompt)
    assert [x.label for x in at.status] == [i18n.t(lang, "icon_prog_done")]  # the progress status, finished


@pytest.mark.parametrize("lang", LANGS)
def test_template_level2_page_cites_every_sentence_and_shows_guided_questions(gallery_app, claude, monkeypatch, lang):
    """ICON_LLM_ENABLED off, ICON_SOURCES on: even with a key configured no model is asked; the sources are looked up
    as soon as the example opens, with no tickbox, and Level 2 is written from them, one cited sentence per fact;
    Level 3 shows guided questions for the example's genre (portrait) above the participant's own box, and no AI
    draft."""
    monkeypatch.setattr(icon, "http_get", fake_web([]))
    gallery_app.secrets["ANTHROPIC_API_KEY"] = "test-key"  # a key, switched off
    monkeypatch.delenv("ICON_SOURCES")  # the app's default: on
    at = open_example(gallery_app, lang)
    assert not at.exception, at.exception
    html = html_of(at)
    q1 = escape(i18n.t(lang, "icon_q_portrait_1"))
    assert ai_box(at) == []
    assert escape(i18n.t(lang, "icon_subj_h")) not in html  # possible subjects: uploads only
    assert escape(i18n.t(lang, "icon_ai_x_template")) in html  # what is looked up, and that the image is not sent
    assert claude.requests == [] and claude.keys == []
    assert escape(i18n.t(lang, "icon_how_nomodel")) in html
    depicts = escape(i18n.t(lang, "icon_s_depicts", v="Paul Alexandre"))
    assert depicts + '<sup><a href="https://www.wikidata.org/wiki/Q139401816"' in html
    wiki = escape(i18n.t(lang, "icon_s_summary", v="Portrait of Paul Alexandre is described here."))
    assert wiki + '<sup><a href="https://en.wikipedia.org/wiki/Portrait_of_Paul_Alexandre"' in html
    # five sentences at most for ordinary viewers: the sixth (the museum's subject terms) is left out
    assert escape(i18n.t(lang, "icon_s_museum_subjects", museum="The Metropolitan Museum of Art", v="Portraits")) \
        not in html
    level2 = next(m.value for m in at.markdown if '<div class="af-summary">' in m.value)
    assert level2.count("<sup>") == 5
    assert escape(i18n.t(lang, "icon_ai_uncited")) not in html  # every sentence cites its source
    assert escape(i18n.t(lang, "icon_sources_h")) in html
    for k in ("icon_ai_l3_by", "icon_ai_l2_by"):
        assert escape(i18n.t(lang, k)) not in html, k
    why = i18n.t(lang, "icon_q_basis_genre", genre=i18n.genre(lang, "portrait"))
    assert escape(i18n.t(lang, "icon_q_for", group=i18n.t(lang, "icon_qg_portrait")) + f" ({why})") in html
    assert html.index(escape(i18n.t(lang, "icon_l3_private"))) < html.index(q1)  # the own box first
    ours = {e.label: e for e in at.expander if e.label in (i18n.t(lang, "icon_how_h"), i18n.t(lang, "icon_q_more"))}
    assert len(ours) == 2 and not any(e.proto.expanded for e in ours.values())
    assert q1 in " ".join(m.value for m in ours[i18n.t(lang, "icon_q_more")].markdown)
    assert at.text_area[0].label == i18n.t(lang, "icon_l3_box")
    assert [x.label for x in at.status] == [i18n.t(lang, "icon_prog_done")]


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("status, etype, code, msg", [(429, "rate_limit_error", None, "icon_ai_rate"),
                                                      (402, "billing_error", None, "icon_ai_billing"),
                                                      (429, "rate_limit_error", "enforced_spend_limit_reached",
                                                       "icon_ai_billing"),
                                                      (401, "authentication_error", None, "icon_ai_auth"),
                                                      (529, "overloaded_error", None, "icon_ai_busy")])
def test_api_errors_show_a_bilingual_note_and_the_sources_level2(gallery_app, claude, monkeypatch, lang, status,
                                                                 etype, code, msg):
    monkeypatch.setattr(icon, "http_get", fake_web([]))
    claude.raises = api_error(status, etype, code)
    at = open_example(with_claude(gallery_app, monkeypatch), lang)
    ai_box(at)[0].check().run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    html = html_of(at)
    assert escape(i18n.t(lang, msg)) in html
    assert escape(i18n.t(lang, "icon_s_depicts", v="Paul Alexandre")) in html  # the sources' Level 2 instead
    assert at.text_area[0].label == i18n.t(lang, "icon_l3_box")


def test_opt_in_with_sources_offline_still_answers(gallery_app, claude, monkeypatch):
    def offline(*a, **k):
        raise ConnectionError("offline")
    monkeypatch.setattr(icon, "http_get", offline)
    at = open_example(with_claude(gallery_app, monkeypatch), "en")
    ai_box(at)[0].check().run()
    assert not at.exception, at.exception
    assert escape(i18n.t("en", "icon_sources_failed", names="Wikidata")) in html_of(at)
    prompt = prompt_of(claude.requests[0])
    assert "[1] WikiArt:" in prompt and "[2] Level 1" in prompt and "[3]" not in prompt


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("prov", ["anthropic", "template"])
def test_privacy_wording_names_the_provider(gallery_app, claude, monkeypatch, lang, prov):
    at = with_claude(gallery_app, monkeypatch) if prov == "anthropic" else gallery_app
    at.run()
    if lang != "en":
        at.radio(key="lang").set_value(lang).run()
    at.radio(key="page").set_value("about").run()
    want = i18n.t(lang, f"privacy_ai_{prov}")
    other = i18n.t(lang, "privacy_ai_template" if prov == "anthropic" else "privacy_ai_anthropic")
    html = html_of(at)
    assert escape(i18n.t(lang, "about_privacy") + " " + want) in html and escape(other) not in html
    if prov == "anthropic":
        assert "Anthropic" in want and "30" in want and ("train" in want or "訓練" in want)
    llm_note = i18n.t(lang, "about_panofsky_llm", provider="")[:12]
    assert (escape(llm_note) in html) == (prov != "template")  # the About text says when a model is enabled
    assert claude.requests == []


@pytest.mark.parametrize("lang", LANGS)
def test_default_privacy_wording_says_uploads_never_leave_the_server(gallery_app, monkeypatch, lang):
    gallery_app.secrets["ANTHROPIC_API_KEY"] = "test-key"  # configured but switched off: the wording must not say it
    at = gallery_app
    at.run()
    if lang != "en":
        at.radio(key="lang").set_value(lang).run()
    at.radio(key="page").set_value("about").run()
    html = html_of(at)
    text = i18n.t(lang, "privacy_ai_template")
    assert escape(i18n.t(lang, "about_privacy") + " " + text) in html
    assert ("never leave the server" in text) if lang == "en" else ("絕不會離開伺服器" in text)
    assert "Anthropic" not in html and "Claude" not in html
    for k in ("upload_privacy", "about_privacy", "icon_ai_x_template", "privacy_ai_anthropic"):
        assert ("this computer" not in i18n.t(lang, k)) and ("本機" not in i18n.t(lang, k)), k


def test_study_app_does_not_use_the_ai_analysis():
    if not (ROOT / "study" / "study_app.py").exists():
        pytest.skip("repository-only files (an extracted bundle)")
    tree = ast.parse((ROOT / "study" / "study_app.py").read_text(encoding="utf-8"))
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
        {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not mods & {"iconography", "streamlit_app", "anthropic", "requests"}


def _full_live_ready():
    try:
        import torch  # noqa: F401
        import inference as inf
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(inf.CLIP_MODEL, "pytorch_model.bin", revision=inf.CLIP_REVISION)
        return isinstance(cached, str) and icon.INDEX_FILE.exists()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _full_live_ready(), reason="needs torch, the cached CLIP checkpoint and the built index")
def test_full_mode_upload_of_a_resaved_example_is_identified(monkeypatch):
    """Full mode, live inference: a JPEG re-save of an example (not byte-identical) matches its index entry; Level 2
    looks up its sources by default (titles and artists only); the image itself is never sent anywhere."""
    import io
    import requests
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    monkeypatch.setenv("APP_MODE", "full"); monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("ICON_MATCH_THRESHOLD", raising=False)
    monkeypatch.setenv("ICON_INDEX", "local")  # app/assets/wikiart_index.npz (tests/conftest.py turns it off)
    sent = []
    real = requests.Session.request

    def guard(self, method, url, *a, **k):
        if "huggingface.co" in str(url) or "hf.co" in str(url):
            return real(self, method, url, *a, **k)
        sent.append(url)
        raise AssertionError(f"real network request: {url}")
    monkeypatch.setattr(requests.Session, "request", guard)
    monkeypatch.delenv("ICON_SOURCES")  # the app's default: on
    st.cache_data.clear(); st.cache_resource.clear()
    # the full engine (GPU when available) must not outlive this test: engine() is cached without a mode key
    try:
        _full_mode_upload_checks(AppTest, sent, monkeypatch)
    finally:
        st.cache_data.clear(); st.cache_resource.clear()


def _unrelated_images():
    """Non-artwork images: a drawn bar chart, a noise "photo", a screenshot-like page, and real photos when this
    machine has them (not shipped with the repository)."""
    from PIL import ImageDraw
    chart = Image.new("RGB", (640, 480), "white"); d = ImageDraw.Draw(chart)
    for k, h in enumerate((120, 260, 190, 330, 90)):
        d.rectangle((60 + k * 110, 430 - h, 130 + k * 110, 430), fill=(40 + 40 * k, 90, 200))
    d.line((40, 430, 620, 430), fill="black", width=3); d.line((40, 40, 40, 430), fill="black", width=3)
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8))
    page = Image.new("RGB", (800, 600), (250, 250, 250)); d = ImageDraw.Draw(page)
    for y in range(60, 560, 28):
        d.rectangle((60, y, 60 + (y * 37) % 600, y + 12), fill=(60, 60, 70))
    out = {"bar chart": chart, "noise": noise, "text page": page}
    for name, path in (("photo: portrait", "/opt/pytorch/test/onnx/assets/grace_hopper_517x606.jpg"),
                       ("photo: flower", "/workspace/.venv/lib/python3.12/site-packages/sklearn/datasets/images/flower.jpg"),
                       ("photo: temple", "/workspace/.venv/lib/python3.12/site-packages/sklearn/datasets/images/china.jpg")):
        if Path(path).exists():
            out[name] = Image.open(path).convert("RGB")
    return out


@pytest.mark.skipif(not _full_live_ready(), reason="needs torch, the cached CLIP checkpoint and the built index")
def test_unrelated_images_are_not_identified_as_artworks():
    import io
    import inference as inf
    idx = icon.load_index(clip=f"{inf.CLIP_MODEL}@{inf.CLIP_REVISION}")
    eng = inf.load_engine(device="cpu", vision_only=True)
    for name, im in _unrelated_images().items():
        b = io.BytesIO(); im.save(b, "PNG")
        r = inf.predict(eng, core.load_upload(b.getvalue()))
        m = icon.match(idx, r["embedding"], icon.DEFAULT_THRESHOLD, icon.DEFAULT_MARGIN)
        assert not m["recognised"] and m["artwork"] is None, (name, m["score"], m["next"])
        assert m["score"] < 0.9, (name, m["score"])  # nowhere near the threshold


def _full_mode_upload_checks(AppTest, sent, monkeypatch):
    looked = []  # the source lookup (faked): what it asks for, never the image
    monkeypatch.setattr(icon, "http_get", lambda url, params=None: looked.append((url, params)) or
                        {"results": {"bindings": []}})
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=900); at.run()
    import io
    b = io.BytesIO(); Image.open(EXAMPLES[EX]["path"]).convert("RGB").save(b, "JPEG", quality=90)
    at.file_uploader(key="upload").set_value(("photo.jpg", b.getvalue(), "image/jpeg")).run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    html = html_of(at)
    assert escape(i18n.t("en", "icon_not_recognised")) not in html
    import re
    m = re.search(r"Identified as: Amedeo Modigliani — Portrait of Paul Alexandre \(1909\) \(similarity ([01]\.\d{3})\)", html)
    assert m and float(m.group(1)) >= icon.DEFAULT_THRESHOLD
    assert ai_box(at) == [] and sent == []  # no tickbox: the lookup runs by default
    assert looked and all(u in (icon.WIKIDATA_SPARQL, icon.WIKIDATA_API) for u, _ in looked)  # API: title search
    assert all(len(str(p)) < 2000 for _, p in looked)  # queries, not image data
    assert escape(i18n.t("en", "icon_ai_x_template")) in html
    assert escape(i18n.t("en", "icon_not_recognised_tip")) not in html
    # identified: the possible subjects (local CLIP zero-shot) sit in the collapsed "How this was found", ranked,
    # each with its Iconclass code (plain text), a "See examples" link and the raw CLIP similarity (no %)
    exp = [e for e in at.expander if e.label == i18n.t("en", "icon_how_h")]
    assert len(exp) == 1 and exp[0].proto.expanded is False
    inside = " ".join(m.value for m in exp[0].markdown)
    level2 = next(m.value for m in at.markdown if escape(i18n.t("en", "icon_l2_h")) in m.value)
    assert "Possible subject (not verified)" not in level2  # not in the card itself
    items = re.findall(r"<li>(\d)\. Possible subject \(not verified\): ([^<]+) · "
                       r'<span class="af-subj-code" title="[^"]+">Iconclass ([^<]+)</span> · '
                       r'<a href="(https://query\.wikidata\.org/embed\.html#[^"]+)"[^>]*>See examples</a>'
                       r" · CLIP similarity (0\.\d\d)</li>", inside)
    assert 1 <= len(items) <= 3 and [i[0] for i in items] == [str(k) for k in range(1, len(items) + 1)], inside
    assert "iconclass.org" not in inside and "login" not in inside  # the code is plain text, no login note
    by_code = {r["notation"]: r for r in SUBJECTS.rows}
    assert all(i[3] == escape(icon.examples_url(by_code[unescape(i[2])]["wikidata"], "en")) for i in items)
    sims = [float(i[4]) for i in items]
    assert sims == sorted(sims, reverse=True) and all(0.05 < x < 0.5 for x in sims)
    assert sims[-1] >= sims[0] - 0.04 - 0.01  # within 0.04 of the best (two decimals shown)
    assert "John the Baptist" not in [i[1] for i in items] and "The nude human figure" not in [i[1] for i in items]
    assert "%" not in re.sub(r"<[^>]+>", "", "".join(re.findall(r"<li>.*?</li>", inside)))  # no percentages shown
    n = len(SUBJECTS.rows)
    rank = i18n.t("en", "icon_subj_rank", n=n, d="0.04")
    assert f'<p class="af-subj-rank" style="margin:.1rem 0">{escape(rank)}</p>' in inside
    assert "not a probability" in rank and "more than 0.04 below the best one are not shown" in rank
    assert any(e.label == i18n.t("en", "icon_q_more") for e in at.expander)  # the guided questions, collapsed
    assert "Historical persons (portraits)" in [i[1] for i in items]  # a portrait
    looked.clear()
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8))
    b = io.BytesIO(); noise.save(b, "PNG")
    at.button(key="upload_change").click().run()  # the preview replaced the upload box
    at.get("file_uploader")[0].set_value(("noise.png", b.getvalue(), "image/png")).run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    html = html_of(at)
    # not identified: "Artwork not recognised" once (the card), one sentence, the photo tip, at most 2 possible
    # subjects in words; their scores, the long tip and the 3 most similar works are under "How this was found"
    assert html.count(escape(i18n.t("en", "icon_not_recognised"))) == 1
    level2 = next(m.value for m in at.markdown if escape(i18n.t("en", "icon_l2_h")) in m.value)
    for k in ("icon_badge_none", "icon_nr_line", "icon_nr_tip"):
        assert escape(i18n.t("en", k)) in level2, k
    subj = re.search(r"It may show (.+?) \(a guess from the picture, not checked\)\.", level2)
    assert subj and 1 <= len(re.split(r",| or ", subj.group(1))) <= 2 and not re.search(r"\d", subj.group(1))
    assert escape(i18n.t("en", "icon_subj_h")) not in level2 and "CLIP" not in level2
    how = " ".join(m.value for e in at.expander if e.label == i18n.t("en", "icon_how_h") for m in e.markdown)
    for k in ("icon_subj_h", "icon_not_recognised_tip"):
        assert escape(i18n.t("en", k)) in how, k
    assert "1. Possible subject (not verified): " in how and escape(i18n.t("en", "icon_sum_similar", k=3)) in how
    assert escape(i18n.t("en", "icon_no_index")) not in html and sent == []
    assert looked == [] and sent == []  # nothing identified: no source lookups for the similar works
    at.radio(key="lang").set_value("zh").run()  # the same page in Traditional Chinese
    assert not at.exception, at.exception
    html = html_of(at)
    zh = re.findall(r"<li>(\d)\. 可能的主題（未經核實）：([^<]+) · <span class=\"af-subj-code\"[^>]*>Iconclass [^<]+</span>"
                    r' · <a href="(https://query\.wikidata\.org/embed\.html#[^"]+)"[^>]*>查看範例</a>'
                    r" · CLIP 相似度 (0\.\d\d)</li>", html)
    assert zh and [z[0] for z in zh] == [str(k) for k in range(1, len(zh) + 1)], zh
    assert all(re.search(r"[\u4e00-\u9fff]", z[1]) for z in zh), zh
    assert all("zh-tw%2Czh-hant%2Czh-hk%2Cen" in z[2] for z in zh)  # Traditional Chinese labels in the grid
    assert escape(i18n.t("zh", "icon_sum_similar", k=3)) in html and html.count(escape(i18n.t("zh", "icon_not_recognised"))) == 1
    assert escape(i18n.t("zh", "icon_nr_line")) in html and escape(i18n.t("zh", "icon_subj_h")) in html
    assert escape(i18n.t("zh", "icon_subj_rank", n=len(SUBJECTS.rows), d="0.04")) in html and "並不是機率" in html
    assert "登入" not in html and "login" not in i18n.t("en", "icon_subj_x")



def test_api_key_files_are_never_committed_or_bundled():
    import subprocess
    if subprocess.run(["git", "rev-parse"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("not inside a git repository (an extracted bundle)")
    for p in ("app/.streamlit/secrets.toml", "app/assets/wikiart_index.npz"):
        assert subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT).returncode == 0, p
    pkg = (APP / "package.sh").read_text(encoding="utf-8")
    assert 'find "$STAGE" -name secrets.toml -delete' in pkg and 'rm -f "$STAGE/app/assets/wikiart_index.npz"' in pkg
    # the deletion must come after every copy into the bundle (it once ran before app/.streamlit was copied)
    lines = pkg.splitlines()
    delete = next(i for i, l in enumerate(lines) if 'find "$STAGE" -name secrets.toml -delete' in l)
    copies = [i for i, l in enumerate(lines) if re.match(r"\s*(cp|tar -x|rsync)\b", l) and "$STAGE" in l]
    assert copies and max(copies) < delete, (max(copies), delete)
    tar = next(i for i, l in enumerate(lines) if l.startswith("tar -C"))
    assert delete < tar
