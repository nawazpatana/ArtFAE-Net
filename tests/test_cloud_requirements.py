"""Streamlit Community Cloud installs a CPU-only torch, on Python 3.12: streamlit_cloud/requirements.txt when the app's
main file is streamlit_cloud/streamlit_app.py, app/requirements.txt when it is app/streamlit_app.py (1.13.2: the
deployment ran that one, with the CUDA torch and ~2 GB of nvidia packages). app/requirements-gpu.txt keeps the CUDA
build for local GPU runs, with the same pins.

Cloud's rule (docs.streamlit.io, "App dependencies"): it uses the first dependency file it finds, searching the
entrypoint's folder before the repository root, and within a folder in the order uv.lock, Pipfile, environment.yml,
requirements.txt, pyproject.toml. So the file next to streamlit_cloud/streamlit_app.py must be requirements.txt,
and the root pyproject.toml (the research code: CUDA torch, torchvision, scikit-learn, ...) is never used.

The resolution test runs uv (Cloud's installer) for Linux x86_64; it is skipped without uv or network.
    pytest tests/test_cloud_requirements.py -v
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT / "streamlit_cloud"
REQ = CLOUD / "requirements.txt"
CLOUD_ORDER = ("uv.lock", "Pipfile", "environment.yml", "requirements.txt", "pyproject.toml")
CLOUD_ONLY = ("huggingface_hub",)  # pinned for Cloud only (the version transformers 4.57.6 works with)
PYTHONS = ("3.12", "3.13")  # 3.12 is the one to select; both run end to end (tests/test_cloud_assets.py)
UNSUPPORTED = ("3.14", "3.15")  # transformers 4.57.6 cannot load CLIP on 3.14: no torch there, gallery mode
CPU_WHEEL = re.compile(r"^torch @ https://download\.pytorch\.org/whl/cpu/torch-(?P<v>[\d.]+)%2Bcpu-"
                       r"cp(?P<a>\d+)-cp(?P<b>\d+)-manylinux_2_28_x86_64\.whl ; python_version == \"(?P<py>3\.\d+)\""
                       r"(?P<linux> and sys_platform == \"linux\" and platform_machine == \"x86_64\")?$")
APP_REQ = ROOT / "app" / "requirements.txt"
GPU_REQ = ROOT / "app" / "requirements-gpu.txt"
NOT_LINUX_X86 = 'torch==2.13.0 ; sys_platform != "linux" or platform_machine != "x86_64"'  # PyPI: CPU builds there
CPU_FILES = {"streamlit_cloud": REQ, "app": APP_REQ}  # what Cloud installs, for each possible main file


def lines(path):
    out = []
    for raw in path.read_text().splitlines():
        s = raw.split(" #")[0].strip() if not raw.lstrip().startswith("torch @") else raw.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def pins(path):
    return {m.group(1).lower(): m.group(2) for s in lines(path) if (m := re.match(r"^([A-Za-z0-9_.-]+)==(\S+)$", s))}


@pytest.mark.parametrize("folder", list(CPU_FILES))
def test_cloud_uses_the_requirements_file_next_to_the_main_file(folder):
    d = ROOT / folder
    assert (d / "streamlit_app.py").is_file()
    first_here = next((n for n in CLOUD_ORDER if (d / n).exists()), None)
    assert first_here == "requirements.txt", f"Cloud would use {folder}/{first_here}"


@pytest.mark.parametrize("folder", list(CPU_FILES))
def test_only_pinned_packages_and_cpu_torch_wheels(folder):
    req = CPU_FILES[folder]
    torch, other = [], []
    for s in lines(req):
        assert not s.startswith(("-", ".")) and "git+" not in s, f"no options, index URLs, local or VCS installs: {s}"
        (torch if s.startswith("torch") else other).append(s)
    assert other and all(re.match(r"^[A-Za-z0-9_.-]+==\S+$", s) for s in other), other
    assert not any(re.match(r"^(nvidia|triton|torchvision)", s, re.I) for s in other)
    found = {}
    for s in torch:
        if folder == "app" and s == NOT_LINUX_X86:
            continue
        m = CPU_WHEEL.match(s)
        assert m, f"torch must be a CPU wheel URL with a python_version marker: {s}"
        assert m["a"] == m["b"] == m["py"].replace(".", ""), s  # the wheel's tag matches its marker
        assert bool(m["linux"]) == (folder == "app"), s  # app/: also installed locally, on any platform
        found[m["py"]] = m["v"]
    assert set(found) == set(PYTHONS) and len(set(found.values())) == 1, found
    assert (NOT_LINUX_X86 in torch) == (folder == "app")


def test_same_versions_in_all_three_files():
    """streamlit_cloud/ and app/requirements.txt: identical pins; app/requirements-gpu.txt: the same, with PyPI's
    torch (CUDA on Linux) and without the Cloud-only pins."""
    cloud, app, gpu = pins(REQ), pins(APP_REQ), pins(GPU_REQ)
    assert cloud == app
    torch_v = {CPU_WHEEL.match(s)["v"] for s in lines(REQ) if s.startswith("torch")}
    assert torch_v == {gpu.pop("torch")}
    extra = {k: cloud.pop(k) for k in CLOUD_ONLY}
    assert all(extra.values()) and cloud == gpu


@pytest.mark.parametrize("folder", list(CPU_FILES))
@pytest.mark.parametrize("py", PYTHONS)
def test_resolves_on_linux_with_cpu_torch_only(py, folder, tmp_path):
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv is not installed")
    out = tmp_path / "resolved.txt"
    r = subprocess.run([uv, "pip", "compile", str(CPU_FILES[folder]), "--python-version", py, "--python-platform",
                        "x86_64-manylinux_2_28", "--no-header", "--quiet", "-o", str(out)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode and re.search(r"fetch|connect|dns|network|timed out|offline", r.stderr, re.I):
        pytest.skip(f"no network: {r.stderr.strip().splitlines()[-1]}")
    assert r.returncode == 0, r.stderr
    resolved = [s for s in out.read_text().splitlines() if s and not s.lstrip().startswith("#")]
    assert not [s for s in resolved if re.match(r"^(nvidia|triton)", s, re.I)], "CUDA packages pulled in"
    torch = [s for s in resolved if s.startswith("torch")]
    assert len(torch) == 1 and f"cp{py.replace('.', '')}" in torch[0] and "%2Bcpu" in torch[0], torch


@pytest.mark.parametrize("folder", list(CPU_FILES))
@pytest.mark.parametrize("py", UNSUPPORTED)
def test_unsupported_python_installs_without_torch(py, folder, tmp_path):
    """No torch line applies, so torch is not installed: the Cloud entry then runs the gallery and logs the fix
    (tests/test_cloud_assets.py). On 3.14 torch used to install and the model then failed to load."""
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv is not installed")
    out = tmp_path / "r.txt"
    r = subprocess.run([uv, "pip", "compile", str(CPU_FILES[folder]), "--python-version", py, "--python-platform",
                        "x86_64-manylinux_2_28", "--no-header", "--quiet", "-o", str(out)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode and re.search(r"fetch|connect|dns|network|timed out|offline", r.stderr, re.I):
        pytest.skip("no network")
    assert r.returncode == 0, r.stderr
    resolved = [s for s in out.read_text().splitlines() if s and not s.lstrip().startswith("#")]
    assert not [s for s in resolved if re.match(r"^(torch|nvidia|triton)", s, re.I)]
    assert any(s.startswith("streamlit==") for s in resolved)
