"""Streamlit Community Cloud, whichever main file the app was deployed with (standard library only).

Deployed with main file app/streamlit_app.py, Cloud runs this folder directly: it installs app/requirements.txt (the
dependency file next to the main file, CPU-only torch on Linux x86_64) and nothing sets APP_MODE, so the app used to
run in "full" mode. app/streamlit_app.py therefore calls apply() before it imports anything that loads
huggingface_hub. On Cloud it:
  * sets HF_HUB_DISABLE_XET=1 unless the environment sets it (huggingface_hub reads it once, at import; with hf_xet
    a cold start kept ~400 MiB more resident, tests/test_index_runtime.py), and
  * makes "cloud_live" the default APP_MODE ("gallery" on a Python without a CPU torch line in the requirements).
An APP_MODE from the environment or from Streamlit secrets still wins (core.app_mode). Deployed with main file
streamlit_cloud/streamlit_app.py, that entry point sets both itself, the same way. Locally nothing changes.

Cloud is recognised by where it checks the repository out (/mount/src/<repo>) or its container host name.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CLOUD_CHECKOUT = "/mount/src/"
CLOUD_HOSTNAME = "streamlit"
SUPPORTED_PYTHONS = ("3.12", "3.13")  # = the CPU torch lines in app/ and streamlit_cloud/requirements.txt
_WARNED = "_ARTFAE_PYTHON_WARNED"


def on_streamlit_cloud(env=os.environ, path: str | Path = __file__, cwd: str | Path | None = None) -> bool:
    places = [str(Path(path).resolve()), str(Path(cwd if cwd is not None else os.getcwd()))]
    return any(p.startswith(CLOUD_CHECKOUT) for p in places) or env.get("HOSTNAME") == CLOUD_HOSTNAME


def default_mode(version_info=sys.version_info) -> tuple[str, str | None]:
    """(APP_MODE to use on Cloud when none is configured, warning for the log or None)."""
    py = f"{version_info[0]}.{version_info[1]}"
    if py in SUPPORTED_PYTHONS:
        return "cloud_live", None
    return "gallery", (f"ArtFAE-Net: this app runs on Python {py}, but live analysis needs Python "
                       f"{' or '.join(SUPPORTED_PYTHONS)} (CPU torch wheel and transformers 4.57.6; see "
                       "app/requirements.txt). Showing the example gallery only. Fix: delete the app on Streamlit "
                       "Cloud and deploy it again with Python 3.12 under 'Advanced settings'.")


def apply(env=os.environ, version_info=sys.version_info, path: str | Path = __file__, cwd=None) -> str | None:
    """On Streamlit Cloud: HF_HUB_DISABLE_XET=1 (unless set) and the default APP_MODE, returned for
    core.app_mode(default=...). None elsewhere (local runs: "full" stays the default)."""
    if not on_streamlit_cloud(env, path, cwd):
        return None
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    mode, warning = default_mode(version_info)
    if warning and not env.get(_WARNED):
        print(warning, file=sys.stderr, flush=True)  # once per process, into the Cloud log
        env[_WARNED] = "1"
    return mode
