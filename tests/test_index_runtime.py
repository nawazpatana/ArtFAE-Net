"""How the artwork index runs in the app (1.13.1): memory-mapped from an unpacked copy (not held in process memory),
loaded once per server process starting at the first page view (never inside an upload), and per-step timings in
the server log (index, engine, CLIP, retrieval, sources, Claude), with hosts only: never URLs, queries or text.

  pytest tests/test_index_runtime.py -v
Torch-free; no network (requests and the hub are faked).
"""
import hashlib
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(APP))
import iconography as icon  # noqa: E402

CLIP = "openai/clip-vit-large-patch14-336@ce19dc912ca5cd21c8a653c79e251e808ccabcd1"


class Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def messages(self, name=None):
        return [r.getMessage() for r in self.records if name is None or r.name == name]

    @property
    def text(self):
        return "\n".join(self.messages())


@pytest.fixture
def logs():
    """Records of the "artfae" loggers. A handler on "artfae" itself: the app sets propagate=False there, so pytest's
    logs (on the root logger) misses them once any app test has run in this process."""
    h, root = Records(), logging.getLogger("artfae")
    old = root.level
    root.addHandler(h)
    root.setLevel(logging.INFO)
    yield h
    root.removeHandler(h)
    root.setLevel(old)


def small_index(path, n=6):
    rng = np.random.default_rng(1)
    E = rng.normal(size=(n, 768)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    rows = [{"artwork_id": f"Baroque/artist-{i}_work-{i}", "artist": f"Artist {i}", "title": f"Wörk {i}",
             "year": "1650", "style": "Baroque", "url": f"https://www.wikiart.org/en/artist-{i}/work-{i}"}
            for i in range(n)]
    icon.save_index(path, E, rows, CLIP, "2026-12-18", fields=icon.CLOUD_FIELDS)
    return E, rows, hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ================================================================ memory-mapped index
def test_mapped_index_equals_the_in_memory_one_and_is_file_backed(tmp_path, monkeypatch):
    monkeypatch.setenv("ICON_INDEX_CACHE", str(tmp_path / "cache"))
    E, rows, sha = small_index(tmp_path / "i.npz")
    mem = icon.load_index(tmp_path / "i.npz", clip=CLIP)
    mapped = icon.load_index(tmp_path / "i.npz", clip=CLIP, mmap_key=sha)
    assert isinstance(mapped.embeddings, np.memmap) and not mapped.embeddings.flags.writeable
    assert isinstance(mapped.meta, np.memmap) and isinstance(mem.meta, bytes)
    assert mapped.embeddings.dtype == np.float16 and np.array_equal(np.asarray(mapped.embeddings), mem.embeddings)
    assert [mapped.row(i) for i in range(6)] == [mem.row(i) for i in range(6)]
    assert mapped.row(2)["title"] == "Wörk 2"  # UTF-8 rows decode from the mapped bytes
    q = E[4]
    assert icon.match(mapped, q, 0.95, 0.0)["artwork"]["artwork_id"] == rows[4]["artwork_id"]
    files = sorted(p.name for p in (tmp_path / "cache").iterdir())
    assert files == [f"{sha}.embeddings.npy", f"{sha}.meta.npy"]  # no temporary files left


def test_unpacked_copy_is_reused_and_rewritten_when_its_size_is_wrong(tmp_path, monkeypatch):
    monkeypatch.setenv("ICON_INDEX_CACHE", str(tmp_path / "cache"))
    _, rows, sha = small_index(tmp_path / "i.npz")
    icon.load_index(tmp_path / "i.npz", mmap_key=sha)
    emb = tmp_path / "cache" / f"{sha}.embeddings.npy"
    before = emb.stat().st_mtime_ns
    icon.load_index(tmp_path / "i.npz", mmap_key=sha)
    assert emb.stat().st_mtime_ns == before  # reused, not unpacked again (a restart in the same container)
    emb.write_bytes(emb.read_bytes()[:100])  # a truncated copy (e.g. killed while unpacking without the rename)
    idx = icon.load_index(tmp_path / "i.npz", mmap_key=sha)
    assert idx is not None and idx.embeddings.shape == (6, 768) and idx.row(5)["artwork_id"] == rows[5]["artwork_id"]


def test_unwritable_cache_falls_back_to_memory(tmp_path, monkeypatch, logs):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    monkeypatch.setenv("ICON_INDEX_CACHE", str(blocker / "cache"))
    _, _, sha = small_index(tmp_path / "i.npz")
    if True:
        idx = icon.load_index(tmp_path / "i.npz", mmap_key=sha)
    assert idx is not None and not isinstance(idx.embeddings, np.memmap) and isinstance(idx.meta, bytes)
    assert "not memory-mapped" in logs.text


def test_other_clip_is_refused_before_anything_is_unpacked(tmp_path, monkeypatch):
    monkeypatch.setenv("ICON_INDEX_CACHE", str(tmp_path / "cache"))
    _, _, sha = small_index(tmp_path / "i.npz")
    assert icon.load_index(tmp_path / "i.npz", clip="other@clip", mmap_key=sha) is None
    assert not (tmp_path / "cache").exists()


def test_fetch_maps_the_verified_file_and_logs_its_steps(tmp_path, monkeypatch, logs):
    monkeypatch.setenv("ICON_INDEX_CACHE", str(tmp_path / "cache"))
    _, _, sha = small_index(tmp_path / "i.npz")
    spec = {**icon.CLOUD_INDEX, "sha256": sha}
    if True:
        idx = icon.fetch_cloud_index(CLIP, spec, path=tmp_path / "i.npz")
    assert isinstance(idx.embeddings, np.memmap)
    assert (tmp_path / "cache" / f"{sha}.embeddings.npy").is_file()  # keyed by the verified SHA-256
    steps = [m.split()[1] for m in logs.messages("artfae.timing")]
    assert steps == ["index_sha256", "index_load"]  # a local copy: nothing downloaded
    if True:
        assert icon.fetch_cloud_index(CLIP, {**spec, "sha256": "0" * 64}, path=tmp_path / "i.npz") is None
    assert not (tmp_path / "cache" / f"{'0' * 64}.embeddings.npy").exists()  # a refused file is never unpacked


# ================================================================ timings
def test_timed_logs_the_step_and_plain_fields_even_when_it_raises(logs):
    if True:
        with icon.timed("retrieval", n=5):
            pass
        with pytest.raises(ValueError), icon.timed("claude", model="m"):
            raise ValueError
    msgs = logs.messages("artfae.timing")
    assert len(msgs) == 2 and msgs[0].startswith("timing retrieval ") and msgs[0].endswith(" s n=5")
    assert msgs[1].startswith("timing claude ") and msgs[1].endswith(" s model=m")


def test_http_timing_names_the_host_only(monkeypatch, logs):
    import requests

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": 1}
    monkeypatch.setattr(requests, "get", lambda *a, **k: R())
    url = "https://query.wikidata.org/sparql"
    if True:
        assert icon.http_get(url, {"query": "SELECT ?secret-title WHERE {}"}) == {"ok": 1}
        assert icon.http_get("https://www.wikidata.org/w/api.php?action=wbsearchentities&search=Adam") == {"ok": 1}
    msgs = logs.messages("artfae.timing")
    assert [m.split()[1] for m in msgs] == ["http", "http"]
    assert msgs[0].endswith("host=query.wikidata.org") and msgs[1].endswith("host=www.wikidata.org")
    assert not any("secret" in m or "Adam" in m or "?" in m or "/" in m for m in msgs)


def test_claude_request_is_timed_without_the_prompt(logs):
    class Msg:
        stop_reason, usage = "end_turn", None
        content = [type("B", (), {"type": "text", "text": "answer"})()]

    class Client:
        class messages:  # noqa: N801
            @staticmethod
            def create(**kw):
                return Msg()
    p = icon.Provider("anthropic", "claude-haiku-5-5", "test-key-not-real")
    if True:
        text, err = icon.ask_claude(p, b"\xff\xd8jpeg", "a private prompt", client_factory=lambda key: Client())
    assert (text, err) == ("answer", None)
    msgs = logs.messages("artfae.timing")
    assert len(msgs) == 1 and msgs[0].startswith("timing claude ") and "model=claude-haiku-5-5" in msgs[0]
    assert "private" not in msgs[0] and "test-key" not in msgs[0]


# ================================================================ the app: once per process, from the page view
@pytest.fixture
def app_with_small_index(tmp_path, monkeypatch):
    import streamlit as st
    _, _, sha = small_index(tmp_path / "cloud.npz")
    monkeypatch.setenv("APP_MODE", "cloud_live")
    monkeypatch.setenv("ICON_INDEX", "hub")
    monkeypatch.setenv("ICON_INDEX_PATH", str(tmp_path / "cloud.npz"))
    monkeypatch.setenv("ICON_INDEX_CACHE", str(tmp_path / "cache"))
    monkeypatch.setitem(icon.CLOUD_INDEX, "sha256", sha)
    st.cache_resource.clear()  # a fresh "server process" for this test
    yield
    st.cache_resource.clear()


def test_index_loads_once_per_process_starting_at_the_page_view(app_with_small_index, logs):
    """The download/load starts at the first page view (in a background thread), not in an upload; reruns,
    another language and a second session reuse it (st.cache_resource): "loading started" is logged once."""
    pytest.importorskip("torch")
    import time
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=300)
    at.run()  # the first page view: no upload
    assert not at.exception, at.exception
    started = lambda: [m for m in logs.messages("artfae.app") if m.startswith("artwork index: loading started")]  # noqa: E731
    assert len(started()) == 1
    for _ in range(100):  # the background thread finishes without any upload
        if any(m.startswith("artwork index: 6 artworks") for m in logs.messages("artfae.app")):
            break
        time.sleep(0.1)
    else:
        pytest.fail("the index was not loaded after the page view: " + logs.text[-2000:])
    at.radio(key="lang").set_value("zh").run()  # reruns
    at.run()
    other = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=300)
    other.run()  # another session of the same server process
    assert not at.exception and not other.exception
    assert len(started()) == 1
    assert [m.split()[1] for m in logs.messages("artfae.timing")].count("index_load") == 1


def _clip_cached():
    try:
        import torch  # noqa: F401
        import inference as inf
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(inf.CLIP_MODEL, "pytorch_model.bin", revision=inf.CLIP_REVISION), str)
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _clip_cached(), reason="needs torch and the cached CLIP checkpoint")
def test_an_upload_is_matched_against_the_index_once_not_on_every_rerun(app_with_small_index, logs, monkeypatch):
    """identify() is called twice per run and Streamlit reruns on every click; the scan of the index runs once per
    image (session memory)."""
    import io
    from PIL import Image
    from streamlit.testing.v1 import AppTest
    sys.path.insert(0, str(APP))
    import core
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    b = io.BytesIO()
    Image.open(core.load_examples()[5]["path"]).convert("RGB").save(b, "JPEG", quality=88)
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=900)
    at.run()
    at.file_uploader(key="upload").set_value(("photo.jpg", b.getvalue(), "image/jpeg")).run()
    assert not at.exception and not at.error, (at.exception, [e.value for e in at.error])
    at.radio(key="lang").set_value("zh").run()  # reruns: no new scan
    at.radio(key="lang").set_value("en").run()
    assert not at.exception
    scans = [m for m in logs.messages("artfae.timing") if m.startswith("timing retrieval ")]
    assert len(scans) == 1 and scans[0].endswith("n=6"), scans


@pytest.mark.skipif(not (ROOT / "streamlit_cloud").is_dir(), reason="the Cloud entry point is not in the bundle")
def test_cloud_entry_turns_hf_xet_off_before_the_app_imports_huggingface_hub():
    """A cold start downloaded CLIP (1.7 GB) and the index with hf_xet and kept ~380 MB more resident (2,305 vs
    1,923 MiB peak). The entry point sets HF_HUB_DISABLE_XET=1 unless the environment sets it, before the app runs
    (huggingface_hub reads it once, at import)."""
    src = (ROOT / "streamlit_cloud" / "streamlit_app.py").read_text()
    code = src[src.index('os.environ["APP_MODE"] = _mode'):]
    assert 'os.environ.setdefault("HF_HUB_DISABLE_XET", "1")' in code
    assert code.index("HF_HUB_DISABLE_XET") < code.index("runpy.run_path")
    import importlib.util
    spec = importlib.util.find_spec("huggingface_hub")
    if spec is not None:  # the installed version still reads it from the environment at import
        consts = Path(spec.origin).with_name("constants.py").read_text()
        assert 'os.environ.get("HF_HUB_DISABLE_XET")' in consts
