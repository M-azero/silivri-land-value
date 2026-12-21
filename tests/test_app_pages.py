"""Smoke test: every page of the web app runs without an exception (headless, no browser).

    python -m pytest tests/  (or: python tests/test_app_pages.py)
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PAGES = ["views/home.py", "views/location_value.py", "views/fair_price.py", "views/search.py",
         "views/filter_map.py", "views/scenarios.py", "views/price_index.py", "views/model_info.py",
         "views/upload.py", "views/update_model.py", "views/downloads.py"]


def run_page(page: str) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    if page != PAGES[0]:
        at.switch_page(page)
        at.run()
    return at


def test_pages():
    for page in PAGES:
        at = run_page(page)
        assert not at.exception, f"{page}: {at.exception}"
        text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
        assert "Supervisor" in text, f"{page}: supervisor name missing"


if __name__ == "__main__":
    import time
    for page in PAGES:
        t0 = time.time()
        at = run_page(page)
        status = "OK" if not at.exception else f"ERROR: {at.exception[0].message[:300]}"
        errs = [e.value for e in at.error]
        print(f"{page:28s} {time.time() - t0:5.1f}s  {status}  {('st.error: ' + str(errs)[:200]) if errs else ''}")
