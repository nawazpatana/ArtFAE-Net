"""Streamlit Cloud deploys this git repository (main file streamlit_cloud/streamlit_app.py, which runs app/ in
cloud_live mode), not artfae_demo/ and not this disk. A file the app reads that exists here but is not tracked by git
(for example a new *.npz, which .gitignore ignores unless un-ignored by name) works locally and breaks on Cloud.

  1. Every file under app/assets/ must be tracked, except the files listed in LOCAL_ONLY (never loaded on Cloud).
  2. The entry point, its requirements and the app's own modules must be tracked.
  3. Every file under app/ that the app actually opens in gallery mode (Cloud's torch-free mode: page load, an
     example, Compare, About) must be tracked; recorded with an audit hook on open().
  4. Live mode (cloud_live, what an upload runs): Cloud installs streamlit_cloud/requirements.txt only on the Python
     versions in CLOUD_PYTHONS, the CLIP vision tower loads on this Python, and a model load plus one prediction
     in a fresh process opens only tracked repository files and stays under Cloud's memory limit.

  artfae_demo/.venv/bin/python -m pytest -c pytest-demo.ini tests/test_cloud_assets.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

# files under app/assets that Cloud never needs: relative path -> why
LOCAL_ONLY = {
    "app/assets/wikiart_index.npz": "the extended artwork index (~171 MB): built locally, gitignored; Cloud "
                                    "downloads the same bytes from the dataset pinned in iconography.CLOUD_INDEX",
    "app/assets/wikiart_index.artemis49k.npz": "the 49k index kept when scripts/build_wikiart_full_index.py "
                                               "replaced it",
    "app/assets/wikiart_index_full.npz": "the Cloud index built locally (scripts/build_cloud_index.py); Cloud "
                                          "downloads it from the Hugging Face dataset pinned in iconography.CLOUD_INDEX",
    "app/assets/wikiart_index_cloud.npz": "the 49k Cloud index Cloud used until 1.13.0 (scripts/build_cloud_index.py "
                                           "--src app/assets/wikiart_index.artemis49k.npz)",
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


# --------------------------------------------------------------------------- live mode (cloud_live)
# Pythons on which the Cloud entry was run end to end (CLIP download, model load, one upload) with exactly
# streamlit_cloud/requirements.txt, in a clean clone. Not 3.14: transformers 4.57.6 cannot build
# CLIPVisionModelWithProjection there ("'CLIPConfig' object has no attribute 'hidden_size'"), so the app installed
# but showed "The model could not be loaded" (2026-12-09). Add a version here, and its torch line to the
# requirements, only after running the app on it.
CLOUD_PYTHONS = ("3.12", "3.13")
CLOUD_MEMORY_LIMIT_MIB = 2.7 * 1024  # Community Cloud's documented maximum ("approximately 2.7GBs", Feb 2024)
REQ = ROOT / "streamlit_cloud/requirements.txt"


def entry_cloud_mode():
    """SUPPORTED_PYTHONS and cloud_mode() from the Cloud entry, without running the app."""
    import ast
    src = (ROOT / "streamlit_cloud/streamlit_app.py").read_text(encoding="utf-8")
    keep = [n for n in ast.parse(src).body
            if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SUPPORTED_PYTHONS")
            or (isinstance(n, ast.FunctionDef) and n.name == "cloud_mode")]
    ns = {"os": __import__("os"), "sys": sys}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "streamlit_app.py", "exec"), ns)
    return ns["SUPPORTED_PYTHONS"], ns["cloud_mode"]


def test_live_mode_pythons_agree_entry_requirements_and_this_test():
    marked = re.findall(r'^torch @ \S+ ; python_version == "(3\.\d+)"$', REQ.read_text(), re.M)
    supported, _ = entry_cloud_mode()
    assert sorted(marked) == sorted(CLOUD_PYTHONS) == sorted(supported)


@pytest.mark.parametrize("version,env,mode,warns", [
    ((3, 12, 3), {}, "cloud_live", False),
    ((3, 13, 1), {}, "cloud_live", False),
    ((3, 14, 0), {}, "gallery", True),       # what Cloud ran: the install had no torch line for 3.14
    ((3, 15, 0), {}, "gallery", True),
    ((3, 14, 0), {"APP_MODE": "gallery"}, "gallery", False),
    ((3, 12, 3), {"APP_MODE": "gallery"}, "gallery", False),
])
def test_cloud_entry_runs_live_mode_only_on_a_supported_python(version, env, mode, warns):
    """On an unsupported Python the entry runs the gallery and logs how to redeploy, instead of every upload
    failing with "The model could not be loaded"."""
    _, cloud_mode = entry_cloud_mode()
    got, msg = cloud_mode(version, env)
    assert got == mode and (msg is not None) == warns
    if warns:
        assert f"Python {version[0]}.{version[1]}" in msg and "Python 3.12" in msg and "Advanced settings" in msg


def test_clip_vision_tower_loads_on_this_python(tmp_path):
    """The step that failed on Cloud's Python 3.14, offline: a tiny CLIP saved as CLIPModel, loaded the way
    app/inference.py loads the vision tower (CLIPVisionModelWithProjection.from_pretrained, .bin weights)."""
    pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    small = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
    cfg = tr.CLIPConfig(text_config=small, projection_dim=8,
                        vision_config={**small, "image_size": 28, "patch_size": 14, "projection_dim": 8})
    tr.CLIPModel(cfg).save_pretrained(tmp_path, safe_serialization=False)
    vision = tr.CLIPVisionModelWithProjection.from_pretrained(tmp_path, use_safetensors=False)
    assert vision.config.hidden_size == 16


LIVE_PROBE = r"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
envs = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}  # the interpreter (its venv may sit in the repo)
opened = set()
def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, Path)):
        p = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
        try:
            p = p.resolve()
            if not p.is_file() or any(e == p or e in p.parents for e in envs):  # files actually read
                return
            rel = p.relative_to(root).as_posix()
        except (ValueError, OSError):
            return
        if "__pycache__" not in rel:
            opened.add(rel)
sys.addaudithook(hook)
sys.path.insert(0, str(root / "app"))
import inference as inf
engine = inf.load_engine(device="cpu", vision_only=True)  # what cloud_live loads: R1 and R3, 5 seeds each
example = json.loads((root / "app/assets/examples/examples.json").read_text())[0]["file"]
import iconography as icon
idx = icon.index_for("cloud_live", icon.index_mode(), clip=f"{inf.CLIP_MODEL}@{inf.CLIP_REVISION}")
for mode in ("r1", "r3"):
    r = inf.predict_path(engine, root / "app/assets/examples" / example, mode=mode, prior_correction=False)
    m = icon.match(idx, r["embedding"], icon.DEFAULT_THRESHOLD, icon.DEFAULT_MARGIN)
# VmHWM: this process's peak RSS since exec (getrusage's ru_maxrss would include the parent's peak at fork)
hwm = next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("VmHWM:")) / 1024
print(json.dumps({"opened": sorted(opened), "peak_rss_mib": hwm, "index": len(idx) if idx else 0,
                  "recognised": m["recognised"]}))
"""


def test_live_mode_opens_only_tracked_files_and_fits_in_cloud_memory(tmp_path):
    """Model load, the Cloud index and one prediction + identification per mode, as on Cloud (CPU, vision tower
    only), in a fresh process: every repository file it opens (heads, normalisers, priors, text embeddings, code) is
    in git, peak memory < limit."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    import inference as inf
    if not isinstance(hub.try_to_load_from_cache(inf.CLIP_MODEL, "pytorch_model.bin", revision=inf.CLIP_REVISION), str):
        pytest.skip("the pinned CLIP checkpoint is not in the local Hugging Face cache")
    probe = tmp_path / "probe.py"
    probe.write_text(LIVE_PROBE)
    from test_cloud_index import published_copy
    copy = published_copy(tmp_path)  # outside the repository, as the Hugging Face cache is on Cloud
    if copy is None:
        pytest.skip("no copy of the Cloud index (Hugging Face cache or scripts/build_cloud_index.py)")
    env = {k: v for k, v in __import__("os").environ.items() if k != "APP_MODE"}
    r = subprocess.run([sys.executable, str(probe), str(ROOT)], capture_output=True, text=True, timeout=900,
                       env={**env, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "APP_MODE": "cloud_live",
                            "ICON_INDEX": "hub", "ICON_INDEX_PATH": str(copy)})
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    files = set(subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True)
                .stdout.decode().split("\0"))
    opened = set(out["opened"])
    assert {f"app/assets/models/{m}/s{s}/best.pt" for m in ("r1", "r3") for s in range(42, 47)} <= opened
    assert "app/assets/text_embeddings.npz" in opened
    assert sorted(p for p in opened if p not in files) == [], "opened in live mode but not in git"
    assert out["index"] == 117_713 and out["recognised"]  # the Cloud index is loaded and identifies the example
    print(f"live mode peak RSS with the Cloud index: {out['peak_rss_mib']:.0f} MiB (limit {CLOUD_MEMORY_LIMIT_MIB:.0f})")
    assert out["peak_rss_mib"] < CLOUD_MEMORY_LIMIT_MIB, out["peak_rss_mib"]
