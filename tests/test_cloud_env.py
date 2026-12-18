"""Streamlit Cloud with main file app/streamlit_app.py (1.13.2): app/cloud_env.py recognises Cloud and makes cloud_live
the default mode, with hf_xet off before huggingface_hub is imported. Locally nothing changes.

  pytest tests/test_cloud_env.py -v
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
import cloud_env  # noqa: E402
import core  # noqa: E402

PY312 = (3, 12, 9, "final", 0)


@pytest.mark.parametrize("env,path,cwd,want", [
    ({}, "/mount/src/artfae-net/app/cloud_env.py", "/mount/src/artfae-net", True),  # Cloud's checkout
    ({}, "/home/u/ArtFAE-Net/app/cloud_env.py", "/mount/src/artfae-net", True),
    ({"HOSTNAME": "streamlit"}, "/srv/app/cloud_env.py", "/srv", True),               # Cloud's container name
    ({"HOSTNAME": "laptop"}, "/home/u/ArtFAE-Net/app/cloud_env.py", "/home/u/ArtFAE-Net", False),
    ({}, "/workspace/ArtFAE-Net/app/cloud_env.py", "/workspace/ArtFAE-Net", False),
    ({}, "/home/u/mount/src/x/app/cloud_env.py", "/home/u", False),                  # only at the root
])
def test_recognises_streamlit_cloud(env, path, cwd, want):
    assert cloud_env.on_streamlit_cloud(env, path, cwd) is want


def test_on_cloud_xet_off_and_cloud_live_by_default(capsys):
    env = {"HOSTNAME": "streamlit"}
    assert cloud_env.apply(env, PY312, "/x/app/cloud_env.py", "/x") == "cloud_live"
    assert env["HOSTNAME"] == "streamlit" and env["HF_HUB_DISABLE_XET"] == "1"
    env = {"HOSTNAME": "streamlit", "HF_HUB_DISABLE_XET": "0"}  # the app's own setting wins
    cloud_env.apply(env, PY312, "/x/app/cloud_env.py", "/x")
    assert env["HF_HUB_DISABLE_XET"] == "0"
    assert capsys.readouterr().err == ""


def test_on_cloud_with_an_unsupported_python_the_gallery_runs_and_the_log_says_why(capsys):
    env = {"HOSTNAME": "streamlit"}
    assert cloud_env.apply(env, (3, 14, 0, "final", 0), "/x/app/cloud_env.py", "/x") == "gallery"
    assert cloud_env.apply(env, (3, 14, 0, "final", 0), "/x/app/cloud_env.py", "/x") == "gallery"
    err = capsys.readouterr().err
    assert err.count("Python 3.14") == 1 and "Python 3.12" in err  # once per process


def test_locally_nothing_changes():
    env = {"HOSTNAME": "laptop"}
    assert cloud_env.apply(env, PY312, "/home/u/ArtFAE-Net/app/cloud_env.py", "/home/u/ArtFAE-Net") is None
    assert env == {"HOSTNAME": "laptop"}


def test_same_pythons_as_the_cloud_entry_point():
    entry = ROOT / "streamlit_cloud" / "streamlit_app.py"
    if not entry.exists():
        pytest.skip("the Cloud entry point is not in the bundle")
    import ast
    import re
    m = re.search(r"^SUPPORTED_PYTHONS = (\(.*?\))", entry.read_text(), re.M)
    assert m and ast.literal_eval(m.group(1)) == cloud_env.SUPPORTED_PYTHONS


def test_app_mode_order_environment_then_secrets_then_the_cloud_default(monkeypatch):
    monkeypatch.delenv("APP_MODE", raising=False)
    assert core.app_mode(None) == "full"
    assert core.app_mode(None, default="cloud_live") == "cloud_live"
    assert core.app_mode({"APP_MODE": "gallery"}, default="cloud_live") == "gallery"
    monkeypatch.setenv("APP_MODE", "full")
    assert core.app_mode({"APP_MODE": "gallery"}, default="cloud_live") == "full"


def test_cloud_env_runs_before_anything_that_can_import_huggingface_hub():
    src = (APP / "streamlit_app.py").read_text()
    first_import = src.index("\nimport ")
    apply_at = src.index("CLOUD_DEFAULT_MODE = cloud_env.apply()")
    app_imports = [src.index(f"\nimport {m}") for m in ("core", "iconography", "numpy", "streamlit")]
    assert all(apply_at < i for i in app_imports)
    before = [l.split()[1] for l in src[first_import:apply_at].splitlines() if l.startswith(("import ", "from "))]
    assert set(before) <= {"base64", "copy", "dataclasses", "datetime", "hashlib", "io", "json", "logging", "sys",
                           "pathlib", "cloud_env"}, before  # the standard library only, then cloud_env


PROBE = r"""
import os, sys
assert "huggingface_hub" not in sys.modules
from streamlit.testing.v1 import AppTest
at = AppTest.from_file({app!r}, default_timeout=600)
at.run()
assert not at.exception, at.exception
at.button(key="ex_4").click().run()
assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
caps = [c.value for c in at.caption]
print("PRECOMPUTED", any(c.startswith("Precomputed with the full pipeline") for c in caps))
print("UPLOADS", len(at.get("file_uploader")))
import huggingface_hub.constants as hc
print("XET_DISABLED", hc.HF_HUB_DISABLE_XET)
"""


def test_main_file_app_streamlit_app_on_cloud_runs_cloud_live_without_xet():
    """A fresh interpreter as on Cloud with main file app/streamlit_app.py: no APP_MODE, host name "streamlit".
    Examples come precomputed (cloud_live, not full), uploads are on, and huggingface_hub, imported by the app,
    reads HF_HUB_DISABLE_XET=1."""
    pytest.importorskip("transformers")
    env = {k: v for k, v in os.environ.items() if k not in ("APP_MODE", "HF_HUB_DISABLE_XET")}
    env.update(HOSTNAME="streamlit", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", PROBE.format(app=str(APP / "streamlit_app.py"))], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    out = dict(l.split(" ", 1) for l in r.stdout.splitlines() if l.split(" ", 1)[0] in
               ("PRECOMPUTED", "UPLOADS", "XET_DISABLED"))
    assert out == {"PRECOMPUTED": "True", "UPLOADS": "1", "XET_DISABLED": "True"}, (out, r.stderr[-2000:])
