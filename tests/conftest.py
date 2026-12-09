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
