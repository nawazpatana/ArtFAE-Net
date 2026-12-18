"""Streamlit Community Cloud entry point: the demo in cloud_live mode.

The 12 gallery examples show precomputed results (app/assets/precomputed/gallery.json); uploads run live on the
CPU with CLIP ViT-L/14@336's vision tower only (fp32) and precomputed text embeddings, within the ~2.7 GB limit.

Streamlit Cloud settings: main file path streamlit_cloud/streamlit_app.py, Python 3.12. Cloud installs
streamlit_cloud/requirements.txt (the dependency file next to the entry point), not app/requirements.txt.
Runs app/streamlit_app.py unchanged with APP_MODE=cloud_live (an APP_MODE set in the environment still wins,
e.g. APP_MODE=gallery for the torch-free version).

Python: live mode runs only on SUPPORTED_PYTHONS, the versions that have a CPU torch wheel line in the requirements
and were run end to end. On another Python (Cloud may preselect its newest, e.g. 3.14, where transformers 4.57.6
cannot build the CLIP vision tower) the install succeeds without torch; the app then runs in gallery mode, and the
log says which Python it found and how to redeploy, instead of every upload failing with "The model could not be
loaded".

Fresh modules after a git pull: Streamlit Cloud updates the files of a running app without restarting the
Python process, and Streamlit only reloads modules next to the main script (this folder). The app's own modules
in app/ would stay the old versions in sys.modules while app/streamlit_app.py (run anew every time) is already
new, e.g. a new page asking an old i18n for a new key (KeyError). So before every run, if any of those modules'
files changed since they were imported, all of them are dropped together (they import each other) and Streamlit's
caches are cleared (cached results and the engine may come from the old code); the app then imports the new set.

Each file's stamp is taken by an import hook just before Python reads the file, not after the run: a pull that lands
while a run is still going (an upload takes seconds) would otherwise record the new file's stamp for the old module,
which then never reloads (seen on Cloud as AttributeError: module 'iconography' has no attribute 'SUBJECT_WITHIN').
"""
import importlib.abc
import importlib.machinery
import os
import runpy
import sys
import types
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
SUPPORTED_PYTHONS = ("3.12", "3.13")  # = the torch lines in streamlit_cloud/requirements.txt (tests/test_cloud_assets.py)
OWN_MODULES = ("core", "i18n", "ui", "gallery", "inference", "visual", "iconography", "guided", "interpretation",
               "cloud_env")  # app/*.py modules the app imports by name
_STATE = "_artfae_module_stamps"  # survives Streamlit's reruns: {module name: (mtime_ns, size) at import}


def _stamp(path: Path):
    st = path.stat()
    return st.st_mtime_ns, st.st_size


def _own(name):
    mod = sys.modules.get(name)
    f = getattr(mod, "__file__", None)
    return mod if f and Path(f).resolve().parent == APP_DIR else None


def drop_stale_modules() -> list:
    """Remove the app's own modules from sys.modules if any of their files changed; returns the changed names."""
    stamps = _stamps()
    changed = []
    for name in OWN_MODULES:
        mod = _own(name)
        if mod is None:
            continue
        try:
            now = _stamp(Path(mod.__file__))
        except OSError:  # the file was removed by the update
            now = None
        if name in stamps and stamps[name] != now:
            changed.append(name)
    if changed:
        _drop_all(changed)
    return changed


def _stamps() -> dict:
    return sys.modules.setdefault(_STATE, types.ModuleType(_STATE)).__dict__.setdefault("stamps", {})


class _StampOnImport(importlib.abc.MetaPathFinder):
    """Records an own module's file stamp when it is found, i.e. before its file is read; finds nothing itself."""

    def find_spec(self, name, path=None, target=None):
        if name not in OWN_MODULES:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and spec.origin and Path(spec.origin).resolve().parent == APP_DIR:
            try:
                _stamps()[name] = _stamp(Path(spec.origin))
            except OSError:
                pass
        return None  # the normal finders import it


def install_import_stamps() -> bool:
    """Put the stamping hook first in sys.meta_path, once per process (it survives Streamlit's reruns).

    If the app's modules are already loaded when the hook is first installed, a previous version of this entry point
    imported them and its stamps can't be trusted (a running Cloud process updated by a pull): they are dropped once,
    so the app imports them again under the hook. Returns True if it dropped them."""
    if any(type(f).__name__ == "_StampOnImport" for f in sys.meta_path):
        return False
    sys.meta_path.insert(0, _StampOnImport())
    loaded = [name for name in OWN_MODULES if _own(name) is not None]
    if not loaded:
        return False
    _drop_all(loaded)
    return True


def _drop_all(names):
    for name in OWN_MODULES:
        if _own(name) is not None:
            del sys.modules[name]
    _stamps().clear()
    try:
        import streamlit as st
        st.cache_data.clear()
        st.cache_resource.clear()
    except Exception:  # noqa: BLE001  (never block the app on cache clearing)
        pass
    print(f"artfae cloud entry: reloaded app modules after a file change ({', '.join(names)})",
          file=sys.stderr, flush=True)


def record_stamps():
    """Fallback for an own module imported before the hook existed (none in practice)."""
    stamps = _stamps()
    for name in OWN_MODULES:
        mod = _own(name)
        if mod is not None and name not in stamps:
            try:
                stamps[name] = _stamp(Path(mod.__file__))
            except OSError:
                pass


def cloud_mode(version_info=sys.version_info, env=os.environ) -> tuple:
    """(APP_MODE to run, log message or None). An APP_MODE in the environment wins; cloud_live needs a Python in
    SUPPORTED_PYTHONS, otherwise the torch-free gallery mode runs."""
    py = f"{version_info[0]}.{version_info[1]}"
    mode = env.get("APP_MODE", "cloud_live")
    if mode == "cloud_live" and py not in SUPPORTED_PYTHONS:
        return "gallery", (f"ArtFAE-Net: this app runs on Python {py}, but live analysis needs Python "
                           f"{' or '.join(SUPPORTED_PYTHONS)} (torch CPU wheel and transformers 4.57.6; see "
                           "streamlit_cloud/requirements.txt). Showing the example gallery only. Fix: delete the app on "
                           "Streamlit Cloud and deploy it again with Python 3.12 under 'Advanced settings'.")
    return mode, None


_mode, _warning = cloud_mode()
if _warning and not os.environ.get("_ARTFAE_PYTHON_WARNED"):
    print(_warning, file=sys.stderr, flush=True)  # once per process, into the Cloud log
    os.environ["_ARTFAE_PYTHON_WARNED"] = "1"
os.environ["APP_MODE"] = _mode
# Hugging Face downloads without hf_xet (installed with huggingface_hub): on a cold start it kept about 380 MB more
# resident after fetching CLIP and the index (peak 2,305 vs 1,923 MiB, 2026-12-18), too close to Cloud's ~2.7 GB.
# Read once, when huggingface_hub is first imported (by the app, after this line). Set it to 0 in the app's
# environment to use xet again.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
install_import_stamps()
drop_stale_modules()
try:
    runpy.run_path(str(APP_DIR / "streamlit_app.py"), run_name="__main__")
finally:  # also when Streamlit stops or reruns the script with an exception
    record_stamps()
