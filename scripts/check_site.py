#!/usr/bin/env python3
"""Open the published site in a headless browser, click through the main features,
take screenshots and record errors, so changes can be checked without a phone.

Usage: python scripts/check_site.py SITE_URL OUTPUT_DIR
"""
import json
import os
import sys
import time

from playwright.sync_api import sync_playwright

SITE = sys.argv[1].rstrip("/") + "/"
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
report = {"site": SITE, "when": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "runs": {}}

DEVICES = {
    "iphone": dict(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True,
                   user_agent="Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1"),
    "desktop": dict(viewport={"width": 1400, "height": 900}),
}


def run(p, name, opts):
    log = {"console_errors": [], "page_errors": [], "failed_requests": [], "steps": []}
    browser = p.chromium.launch()
    ctx = browser.new_context(timezone_id="America/New_York", locale="en-US", geolocation={"latitude": 42.33, "longitude": -83.05}, permissions=["geolocation"], **opts)
    page = ctx.new_page()
    page.on("console", lambda m: m.type in ("error", "warning") and log["console_errors"].append(f"{m.type}: {m.text}"[:400]))
    page.on("pageerror", lambda e: log["page_errors"].append(str(e)[:400]))
    page.on("response", lambda r: r.status >= 400 and log["failed_requests"].append(f"{r.status} {r.url}"[:300]))
    page.on("requestfailed", lambda r: log["failed_requests"].append(f"failed {r.url} {r.failure}"[:300]))

    def shot(label, wait=0):
        if wait:
            page.wait_for_timeout(wait * 1000)
        path = f"{name}-{len(log['steps']):02d}-{label}.png"
        page.screenshot(path=os.path.join(OUT, path))
        log["steps"].append(path)

    def click(sel):
        try:
            page.click(sel, timeout=5000)
        except Exception as e:
            log["page_errors"].append(f"could not click {sel}: {e}"[:300])

    page.goto(SITE + f"?check={int(time.time())}", wait_until="load", timeout=60000)
    shot("start", 10)
    page.evaluate("() => { const s = document.querySelector('#scrub'); if (!s) return; document.querySelector('#play').click(); s.value = s.max; s.dispatchEvent(new Event('input')); }")
    shot("2hr-future", 6)
    click('[data-pf="week"]'); shot("7day-now", 10)
    page.evaluate("""() => { const s = document.querySelector('#scrub'); if (!s) return;
        document.querySelector('#play').click();                 // pause
        s.value = Math.round(s.max * 0.25); s.dispatchEvent(new Event('input')); }""")
    shot("7day-hrrr", 6)
    page.evaluate("""() => { const s = document.querySelector('#scrub'); if (!s) return; s.value = Math.round(s.max * 0.7); s.dispatchEvent(new Event('input')); }""")
    shot("7day-ecmwf", 6)
    click("#qTemp"); shot("temps-on", 6)
    click("#lay"); page.wait_for_timeout(600); click('[data-ts="both"]')
    page.evaluate("() => document.querySelector('#scrim').click()"); shot("temps-shaded", 5)
    click("#qWind"); shot("wind-off", 3)
    click("#qRain"); shot("rain-totals-7day", 8)
    page.evaluate("""() => { const s = document.querySelector('#scrub'); if (!s) return; s.value = Math.round(s.max * 0.95); s.dispatchEvent(new Event('input')); }""")
    shot("rain-totals-7day-end", 6)
    click("#lay"); shot("layers-panel", 2)
    page.evaluate("() => document.querySelector('#scrim').click()")
    page.wait_for_timeout(500)
    click('[data-pf="now"]')
    page.evaluate("() => document.querySelector('#handle').dispatchEvent(new PointerEvent('pointerup'))")
    shot("forecast-sheet", 4)
    log["manifest"] = page.evaluate("""async () => { try { const m = await (await fetch('data/manifest.json?x=' + Date.now())).json();
        return { generated: new Date(m.generated * 1000).toISOString(), runs: m.runs, errors: m.errors,
                 frames: m.frames.length, wide: (m.wide || []).length }; } catch (e) { return String(e); } }""")
    browser.close()
    return log


with sync_playwright() as p:
    for name, opts in DEVICES.items():
        try:
            report["runs"][name] = run(p, name, opts)
        except Exception as e:
            report["runs"][name] = {"crashed": str(e)[:500]}

with open(os.path.join(OUT, "report.json"), "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2)[:4000])
