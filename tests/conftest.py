"""Shared by every test module (pytest only). The app looks up Level 2's published sources by default (ICON_SOURCES,
on), which would send real requests to Wikidata, Wikipedia and museum APIs whenever a test opens an example or an
upload, including in the apps that some tests start as subprocesses (they inherit this environment). The suite
turns the lookup off here; the tests about the lookup turn it back on with monkeypatch.setenv("ICON_SOURCES", "on")
and fake the network."""
import os

os.environ["ICON_SOURCES"] = "off"
# The artwork index likewise: cloud_live would download the Cloud index from Hugging Face at startup. Off here; the
# tests that need an index set ICON_INDEX themselves (local file, or ICON_INDEX_PATH: a copy of the Cloud index).
os.environ["ICON_INDEX"] = "off"
# The AI analysis (Claude, Anthropic API) likewise: off for every test and every app a test starts, whatever key is
# in .streamlit/secrets.toml. The tests about it set ICON_LLM_ENABLED on, give a test key (AppTest.secrets) and fake
# the client; the guard below fails any test that would build a real Anthropic client (a real, billed request).
os.environ["ICON_LLM_ENABLED"] = "off"
# Level 2's links are checked before they are shown (HEAD/GET to WikiArt, Wikipedia, Wikidata, museums, Iconclass):
# off here, so every link counts as working; the tests about the check turn it on and fake link_status.
os.environ["ICON_LINK_CHECK"] = "off"

import sys  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_real_anthropic_client(monkeypatch):
    icon = sys.modules.get("iconography")  # imported by the test module (or the app it runs) before this runs
    if icon is not None and hasattr(icon, "_client"):
        def refuse(key):
            raise AssertionError("a test tried to build a real Anthropic client")
        monkeypatch.setattr(icon, "_client", refuse)
    if icon is not None:  # no module sees another's cached answers or source lookups (memory caches, per process)
        for name in ("clear_answer_cache", "clear_ident_cache", "clear_web_cache", "clear_source_cache",
                     "clear_link_cache", "clear_suggested"):
            if hasattr(icon, name):
                getattr(icon, name)()
