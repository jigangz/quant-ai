"""Capture the README screenshots.

    python scripts/capture_screenshots.py [BASE_URL]

Writes docs/screenshots/*.png (1440x900). Any address works: the deployed site, or a local one next to
`python -m scripts.build_demo_snapshot --serve`. Requires: pip install playwright && playwright install chromium
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "https://quant-ai-ui.vercel.app"
OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
PAGES = {"dashboard": "/dashboard?ticker=AAPL", "portfolio": "/portfolio", "screener": "/screener", "leaderboard": "/leaderboard"}


def shoot(page, name: str, route: str) -> None:
    page.goto(f"{BASE}{route}", timeout=60_000)
    page.wait_for_load_state("networkidle", timeout=60_000)
    page.wait_for_timeout(1500)  # charts draw after the last answer
    page.screenshot(path=str(OUT / f"{name}.png"))
    print(f"saved {name}.png")


OUT.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    browser = p.chromium.launch()
    context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="en-US")
    page = context.new_page()
    shoot(page, "tour", "/screener")  # the first visit shows the tour
    page.evaluate("localStorage.setItem('quant-ai:tour-done', '1')")
    for name, route in PAGES.items():
        shoot(page, name, route)
    browser.close()
