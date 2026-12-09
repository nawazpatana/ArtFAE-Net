"""Streamlit Community Cloud installs streamlit_cloud/requirements.txt, with a CPU-only torch, on Python 3.12.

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
                       r"cp(?P<a>\d+)-cp(?P<b>\d+)-manylinux_2_28_x86_64\.whl ; python_version == \"(?P<py>3\.\d+)\"$")


def lines(path):
    out = []
    for raw in path.read_text().splitlines():
        s = raw.split(" #")[0].strip() if not raw.lstrip().startswith("torch @") else raw.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def pins(path):
    return {m.group(1).lower(): m.group(2) for s in lines(path) if (m := re.match(r"^([A-Za-z0-9_.-]+)==(\S+)$", s))}


def test_cloud_uses_the_requirements_file_next_to_the_entrypoint():
    assert (CLOUD / "streamlit_app.py").is_file()
    first_here = next((n for n in CLOUD_ORDER if (CLOUD / n).exists()), None)
    assert first_here == "requirements.txt", f"Cloud would use streamlit_cloud/{first_here}"


def test_only_pinned_packages_and_cpu_torch_wheels():
    torch, other = [], []
    for s in lines(REQ):
        assert not s.startswith(("-", ".")) and "git+" not in s, f"no options, local or VCS installs: {s}"
        (torch if s.startswith("torch") else other).append(s)
    assert other and all(re.match(r"^[A-Za-z0-9_.-]+==\S+$", s) for s in other), other
    assert not any(re.match(r"^(nvidia|triton|torchvision)", s, re.I) for s in other)
    found = {}
    for s in torch:
        m = CPU_WHEEL.match(s)
        assert m, f"torch must be a CPU wheel URL with a python_version marker: {s}"
        assert m["a"] == m["b"] == m["py"].replace(".", ""), s  # the wheel's tag matches its marker
        found[m["py"]] = m["v"]
    assert set(found) == set(PYTHONS) and len(set(found.values())) == 1, found


def test_same_versions_as_the_app_requirements():
    """The Cloud file differs from app/requirements.txt only in its torch wheel and the extra pins below."""
    cloud, app = pins(REQ), pins(ROOT / "app/requirements.txt")
    torch_v = {CPU_WHEEL.match(s)["v"] for s in lines(REQ) if s.startswith("torch")}
    assert torch_v == {app.pop("torch")}
    extra = {k: cloud.pop(k) for k in CLOUD_ONLY}
    assert all(extra.values()) and cloud == app


@pytest.mark.parametrize("py", PYTHONS)
def test_resolves_on_linux_with_cpu_torch_only(py, tmp_path):
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv is not installed")
    out = tmp_path / "resolved.txt"
    r = subprocess.run([uv, "pip", "compile", str(REQ), "--python-version", py, "--python-platform",
                        "x86_64-manylinux_2_28", "--no-header", "--quiet", "-o", str(out)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode and re.search(r"fetch|connect|dns|network|timed out|offline", r.stderr, re.I):
        pytest.skip(f"no network: {r.stderr.strip().splitlines()[-1]}")
    assert r.returncode == 0, r.stderr
    resolved = [s for s in out.read_text().splitlines() if s and not s.lstrip().startswith("#")]
    assert not [s for s in resolved if re.match(r"^(nvidia|triton)", s, re.I)], "CUDA packages pulled in"
    torch = [s for s in resolved if s.startswith("torch")]
    assert len(torch) == 1 and f"cp{py.replace('.', '')}" in torch[0] and "%2Bcpu" in torch[0], torch


@pytest.mark.parametrize("py", UNSUPPORTED)
def test_unsupported_python_installs_without_torch(py, tmp_path):
    """No torch line applies, so torch is not installed: the Cloud entry then runs the gallery and logs the fix
    (tests/test_cloud_assets.py). On 3.14 torch used to install and the model then failed to load."""
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv is not installed")
    out = tmp_path / "r.txt"
    r = subprocess.run([uv, "pip", "compile", str(REQ), "--python-version", py, "--python-platform",
                        "x86_64-manylinux_2_28", "--no-header", "--quiet", "-o", str(out)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode and re.search(r"fetch|connect|dns|network|timed out|offline", r.stderr, re.I):
        pytest.skip("no network")
    assert r.returncode == 0, r.stderr
    resolved = [s for s in out.read_text().splitlines() if s and not s.lstrip().startswith("#")]
    assert not [s for s in resolved if re.match(r"^(torch|nvidia|triton)", s, re.I)]
    assert any(s.startswith("streamlit==") for s in resolved)
