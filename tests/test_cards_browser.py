"""Gallery cards in a real browser: the whole card opens the results (mouse, Enter, Space), focus is visible, hover
lifts the card; EN and zh-TW; in gallery and cloud_live mode; and the server log has no deprecation warning.

  pytest tests/test_cards_browser.py -v
Needs playwright (pip install playwright==1.58.0) with its Chromium (python -m playwright install chromium);
skipped otherwise. cloud_live also needs torch (streamlit_cloud/requirements.txt). The server is started with
this interpreter: python -m streamlit run app/streamlit_app.py.
"""
import glob
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import i18n  # noqa: E402

EXE = (glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")) or [None])[0]
LANG_PILL = {"en": "EN", "zh": "繁中"}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module", params=["gallery", "cloud_live"])
def server(request, tmp_path_factory):
    if request.param == "cloud_live":
        pytest.importorskip("torch")
    port, log = free_port(), tmp_path_factory.mktemp("srv") / "server.log"
    env = {**os.environ, "APP_MODE": request.param, "HF_HUB_OFFLINE": "1"}
    with open(log, "w") as fh:
        p = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app/streamlit_app.py"),
                              "--server.headless", "true", "--server.port", str(port)], cwd=ROOT, env=env,
                             stdout=fh, stderr=subprocess.STDOUT)
    import urllib.request
    for _ in range(90):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2)
            break
        except Exception:
            time.sleep(1)
    yield f"http://127.0.0.1:{port}/", log, request.param
    p.terminate(); p.wait(30)


def settle(page, extra=0.6):
    page.wait_for_selector(".st-key-af_header", timeout=180_000)
    time.sleep(0.4)
    for _ in range(900):
        if not page.query_selector('[data-testid="stStatusWidgetRunningIcon"], [data-testid="stSpinner"]'):
            break
        time.sleep(0.2)
    time.sleep(extra)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(executable_path=EXE) if EXE else p.chromium.launch()
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"no Chromium for playwright: {e}")
        yield b
        b.close()


def open_page(browser, url, lang, width=1440):
    page = browser.new_context(viewport={"width": width, "height": 1600}, is_mobile=width < 600).new_page()
    page.goto(url); settle(page)
    page.locator(".st-key-lang_box label", has_text=LANG_PILL[lang]).click(); settle(page)
    return page


@pytest.mark.parametrize("lang", ["en", "zh"])
@pytest.mark.parametrize("width", [1440, 390])
def test_whole_card_opens_results_on_click(server, browser, lang, width):
    url, _, _ = server
    page = open_page(browser, url, lang, width)
    for i in (2, 3):  # in the first two rows at every width (the rest wait behind "Show more" on a phone)
        card = page.locator(f".st-key-card_{i}").bounding_box()
        btn = page.locator(f".st-key-ex_{i} button").bounding_box()
        assert btn["width"] >= card["width"] - 4 and btn["height"] >= card["height"] - 4, (card, btn)  # no small button
        label = page.locator(f".st-key-ex_{i} button").inner_text()
        assert label.startswith(i18n.t(lang, "card_label", caption="")[:2])  # accessible name, localised
    for frac in (0.3, 0.85):  # the image, then the title / artist line
        page.goto(url); settle(page)
        page.locator(".st-key-lang_box label", has_text=LANG_PILL[lang]).click(); settle(page)
        page.locator(".st-key-card_2").scroll_into_view_if_needed(); time.sleep(0.3)
        card = page.locator(".st-key-card_2").bounding_box()
        page.mouse.click(card["x"] + card["width"] / 2, card["y"] + card["height"] * frac); settle(page)
        assert page.query_selector(".af-result"), f"click at {frac:.0%} of the card height did not open the results"
    page.context.close()


@pytest.mark.parametrize("lang", ["en", "zh"])
@pytest.mark.parametrize("key", ["Enter", " "])
def test_keyboard_opens_results_with_visible_focus(server, browser, lang, key):
    url, _, _ = server
    page = open_page(browser, url, lang)
    for _ in range(80):  # Tab until a card has the focus
        page.keyboard.press("Tab")
        if page.evaluate("document.activeElement.closest('[class*=\"st-key-ex_\"]') !== null"):
            break
    else:
        pytest.fail("Tab never reached a gallery card")
    style = page.evaluate("(() => { const c = document.activeElement.closest('[class*=\"st-key-card_\"]'); "
                          "const s = getComputedStyle(c); return [s.outlineStyle, parseFloat(s.outlineWidth)]; })()")
    assert style[0] == "solid" and style[1] >= 2, style  # visible focus outline on the card
    page.keyboard.press(key); settle(page)
    assert page.query_selector(".af-result")
    page.context.close()


def test_hover_lifts_card_and_log_is_clean(server, browser):
    url, log, _ = server
    page = open_page(browser, url, "en")
    c = page.locator(".st-key-card_0").bounding_box()
    page.mouse.move(c["x"] + 40, c["y"] + 40); time.sleep(0.6)
    assert page.evaluate("getComputedStyle(document.querySelector('.st-key-card_0')).transform") != "none"
    assert page.evaluate("getComputedStyle(document.querySelector('.st-key-card_0')).cursor") in ("pointer", "auto")
    page.context.close()
    text = Path(log).read_text().lower()
    assert "deprecat" not in text and "will be removed" not in text and "traceback" not in text, text[-2000:]


BROWSE_JS = """(browse) => {
  const bs = [...document.querySelectorAll('[data-testid="stFileUploader"] button')].filter(b => {
    const r = b.getBoundingClientRect(), s = getComputedStyle(b);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none';
  });
  const isBrowse = b => getComputedStyle(b, '::after').content.includes(browse) || /browse|選擇檔案/i.test(b.innerText);
  return {browse: bs.filter(isBrowse).length, uploaders: document.querySelectorAll('[data-testid="stFileUploader"]').length,
          remove: bs.filter(b => (b.getAttribute('aria-label') || '').startsWith('Remove')).map(b => getComputedStyle(b, '::after').content)};
}"""


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_exactly_one_browse_button_with_and_without_a_file(server, browser, lang):
    url, _, mode = server
    if mode == "gallery":
        pytest.skip("gallery mode has no upload control")
    page = open_page(browser, url, lang)
    browse = i18n.t(lang, "browse")
    before = page.evaluate(BROWSE_JS, browse)
    assert before["uploaders"] == 1 and before["browse"] == 1, before
    data = (ROOT / "app/assets/examples" / sorted(p.name for p in (ROOT / "app/assets/examples").glob("*.jpg"))[0]).read_bytes()
    page.locator('[data-testid="stFileUploaderDropzoneInput"]').first.set_input_files(
        files=[{"name": "my_photo.jpg", "mimeType": "image/jpeg", "buffer": data}])
    page.wait_for_selector(".af-result", timeout=600_000); settle(page)
    after = page.evaluate(BROWSE_JS, browse)
    assert after["uploaders"] == 0 and after["browse"] == 0, after  # the image's preview replaces the upload box
    assert page.locator("img.af-upthumb").is_visible() and page.get_by_text("my_photo.jpg").first.is_visible()
    for k, label in (("upload_change", "upload_change_btn"), ("upload_remove", "upload_remove")):
        assert page.locator(f".st-key-{k} button").inner_text().endswith(i18n.t(lang, label))
    page.locator(".st-key-upload_change button").click(); settle(page)
    again = page.evaluate(BROWSE_JS, browse)
    assert again["uploaders"] == 1 and again["browse"] == 1, again  # "Change image": one empty upload box
    assert page.query_selector(".af-result")  # the current image's results stay until a new one is chosen
    page.locator(".st-key-upload_cancel button").click(); settle(page)
    page.locator(".st-key-upload_remove button").click(); settle(page)
    gone = page.evaluate(BROWSE_JS, browse)
    assert gone["uploaders"] == 1 and gone["browse"] == 1 and not page.query_selector(".af-result"), gone
    page.context.close()


VISIBLE_CARDS = """() => [...document.querySelectorAll('[class*="st-key-card_"]')].filter(c => {
  const r = c.getBoundingClientRect(); return r.width > 0 && r.height > 0; }).map(c => Math.round(c.getBoundingClientRect().top))"""


@pytest.mark.parametrize("width,cols", [(1440, 6), (820, 3), (390, 2)])
def test_gallery_shows_two_rows_then_show_more(server, browser, width, cols):
    """6 / 3 / 2 cards per row on a desktop / tablet / phone, at most 2 rows; "Show more" only when cards are hidden."""
    url, _, _ = server
    page = open_page(browser, url, "en", width)
    tops = page.evaluate(VISIBLE_CARDS)
    rows = sorted(set(tops))
    assert len(rows) == min(2, -(-12 // cols)) and all(tops.count(t) == cols for t in rows), (width, tops)
    more = page.locator(".st-key-gallery_more button")
    if cols * 2 >= 12:
        assert not more.is_visible()
    else:
        assert more.is_visible() and more.inner_text().endswith(i18n.t("en", "gallery_more"))
        more.click(); settle(page)
        assert len(page.evaluate(VISIBLE_CARDS)) == 12
        assert page.locator(".st-key-gallery_more button").inner_text().endswith(i18n.t("en", "gallery_less"))
    page.context.close()
