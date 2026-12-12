"""Screenshot every tab at desktop and mobile width (light and dark). Needs a running app and Playwright.

Usage: python scripts/screenshots.py http://127.0.0.1:7860 docs/screenshots
"""

from pathlib import Path
import sys

from playwright.sync_api import sync_playwright

TABS = ["Summary", "Intervals", "Rankings", "Agreement", "Disagreements", "Table", "Anomalies", "Extract"]
SIZES = {"desktop": (1280, 900), "mobile": (390, 844)}
# Cropped copies for the top-level README: the tab and its chart, without the upload controls above (heights in px).
README_CROPS = {"Intervals": 480, "Anomalies": 705}


def main(url, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for size, (width, height) in SIZES.items():
            for mode in ("light", "dark"):
                page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
                page.goto(url + ("?__theme=dark" if mode == "dark" else ""), wait_until="load")
                page.wait_for_timeout(4000)
                if mode == "dark":
                    page.get_by_label("dark").check()
                    page.wait_for_timeout(3000)
                for tab in TABS if mode == "light" else ["Summary", "Intervals", "Anomalies"]:
                    if tab == "Extract" and not page.get_by_text("Extract", exact=True).count():
                        continue  # the tab is shown only when the GPU service is connected
                    target = page.get_by_role("tab", name=tab, exact=True)
                    if target.count() and target.first.is_visible():
                        target.first.click()
                    else:  # narrow screens: Gradio moves the remaining tabs into the "More tabs" menu
                        page.get_by_label("More tabs").click()
                        page.wait_for_timeout(400)
                        page.locator(".overflow-dropdown button", has_text=tab).first.click()
                    page.wait_for_timeout(2500)
                    page.screenshot(path=str(out / f"{tab.lower()}-{size}-{mode}.png"), full_page=True)
                    if size == "desktop" and mode == "light" and tab in README_CROPS:
                        box = page.get_by_role("tab", name=tab, exact=True).first.bounding_box()
                        top = box["y"] + page.evaluate("window.scrollY") - 12
                        page.screenshot(path=str(out / f"readme-{tab.lower()}.png"), full_page=True,
                                        clip={"x": 0, "y": top, "width": width, "height": README_CROPS[tab]})
                    print("saved", tab, size, mode, flush=True)
                page.close()
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
