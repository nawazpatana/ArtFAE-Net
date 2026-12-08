"""Streamlit Cloud deploys this git repository (main file streamlit_cloud/streamlit_app.py, which runs app/ in
cloud_live mode), not artfae_demo/ and not this disk. A file the app reads that exists here but is not tracked by git
(for example a new *.npz, which .gitignore ignores unless un-ignored by name) works locally and breaks on Cloud.

  1. Every file under app/assets/ must be tracked, except the files listed in LOCAL_ONLY (never loaded on Cloud).
  2. The entry point, its requirements and the app's own modules must be tracked.
  3. Every file under app/ that the app actually opens in gallery mode (Cloud's torch-free mode: page load, an
     example, Compare, About) must be tracked; recorded with an audit hook on open().

  artfae_demo/.venv/bin/python -m pytest -c pytest-demo.ini tests/test_cloud_assets.py
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

# files under app/assets that Cloud never needs: relative path -> why
LOCAL_ONLY = {
    "app/assets/wikiart_index.npz": "artwork index (~72 MB): loaded in full mode only, built locally, gitignored",
}
# read by Streamlit when present, but must never be in git: Cloud takes secrets from the app's settings page
NEVER_TRACKED = {"app/.streamlit/secrets.toml"}

pytestmark = pytest.mark.skipif(
    not (ROOT / "streamlit_cloud").is_dir()
    or subprocess.run(["git", "rev-parse"], cwd=ROOT, capture_output=True).returncode != 0,
    reason="needs the git repository (not an extracted bundle)")


def tracked() -> set:
    out = subprocess.run(["git", "ls-files", "-z", "--", "app", "streamlit_cloud"], cwd=ROOT, capture_output=True,
                         check=True).stdout
    return {p for p in out.decode().split("\0") if p}


def missing(paths, files=None) -> list:
    files = tracked() if files is None else files
    return sorted(p for p in paths if p not in files and p not in LOCAL_ONLY and p not in NEVER_TRACKED)


def test_every_asset_on_disk_is_tracked_except_the_local_only_ones():
    on_disk = {p.relative_to(ROOT).as_posix() for p in (APP / "assets").rglob("*")
               if p.is_file() and "__pycache__" not in p.parts}
    assert {"app/assets/iconclass_subjects.npz", "app/assets/iconclass_subjects.json",
            "app/assets/text_embeddings.npz"} <= on_disk
    assert missing(on_disk) == [], "used by Streamlit Cloud but not in git: un-ignore them in .gitignore and commit"


def test_the_local_only_list_names_only_untracked_files():
    files = tracked()
    assert not [p for p in LOCAL_ONLY if p in files]  # a tracked file does not belong in LOCAL_ONLY
    assert not [p for p in NEVER_TRACKED if p in files]  # API keys


def test_cloud_entry_point_requirements_and_app_modules_are_tracked():
    sys.path.insert(0, str(ROOT / "streamlit_cloud"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("cloud_entry_check", ROOT / "streamlit_cloud" / "streamlit_app.py")
    src = (ROOT / "streamlit_cloud" / "streamlit_app.py").read_text(encoding="utf-8")
    import ast
    own = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(src))
               if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "OWN_MODULES")
    need = {"streamlit_cloud/streamlit_app.py", "streamlit_cloud/requirements.txt", "app/streamlit_app.py",
            "app/.streamlit/config.toml"} | {f"app/{m}.py" for m in own}
    assert spec is not None and missing(need) == []


def test_files_the_app_opens_in_gallery_mode_are_tracked(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    opened, recording = set(), [True]

    def hook(event, args):
        if recording[0] and event == "open" and args and isinstance(args[0], (str, bytes, Path)):
            p = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
            try:
                rel = p.resolve().relative_to(ROOT).as_posix()
            except ValueError:
                return
            if rel.startswith("app/") and "__pycache__" not in rel:
                opened.add(rel)
    sys.addaudithook(hook)  # cannot be removed: switched off below
    try:
        monkeypatch.setenv("APP_MODE", "gallery")
        st.cache_data.clear(); st.cache_resource.clear()
        at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=120)
        at.run()
        at.button(key="ex_0").click().run()
        for page in ("compare", "about"):
            at.radio(key="page").set_value(page).run()
        assert not at.exception, at.exception
    finally:
        recording[0] = False
        st.cache_data.clear(); st.cache_resource.clear()
    assets = {p for p in opened if p.startswith("app/assets/")}
    assert "app/assets/precomputed/gallery.json" in assets and "app/assets/examples/examples.json" in assets, assets
    assert "app/assets/wikiart_index.npz" not in opened  # local-only: never read outside full mode
    assert missing(opened) == []
