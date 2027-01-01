#!/usr/bin/env python3
"""Deep check of the published site in a headless browser (iPhone and desktop sizes).

- Screenshots of every main view and control.
- Functional tests of the buttons, menus, legends and keys (pass/fail with details).
- A flicker test: samples the radar many times a second while it plays and reports any
  sudden drop in how much radar is on screen (a "flash").
- Data checks on the published manifest (frame spacing, estimate flags, freshness).

Usage: python scripts/check_site.py SITE_URL OUTPUT_DIR
"""
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image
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


def radar_amount(png_bytes):
    """Share of pixels that look like radar/precipitation colours (saturated), ignoring the grey basemap."""
    a = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB")).astype(np.int16)
    sat = a.max(-1) - a.min(-1)
    return float((sat > 60).mean())


def run(p, name, opts):
    log = {"tests": [], "console_errors": [], "page_errors": [], "failed_requests": [], "steps": [], "flicker": {}}
    browser = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])   # WebGL2 without a GPU
    ctx = browser.new_context(timezone_id="America/New_York", locale="en-US",
                              geolocation={"latitude": 42.33, "longitude": -83.05}, permissions=["geolocation"], **opts)
    page = ctx.new_page()
    page.on("console", lambda m: m.type in ("error", "warning") and log["console_errors"].append(f"{m.type}: {m.text}"[:400]))
    page.on("pageerror", lambda e: log["page_errors"].append(str(e)[:400]))
    page.on("response", lambda r: r.status >= 400 and log["failed_requests"].append(f"{r.status} {r.url}"[:300]))
    dl = log.setdefault("radar_download", {"files": 0, "kb": 0.0})

    def count_bytes(r):          # radar maps fetched (cached copies report 0 here only if not re-sent)
        if "/data/" in r.url and (".webp" in r.url or "_t.png" in r.url or "_flow.png" in r.url) and r.status == 200:
            try:
                dl["files"] += 1; dl["kb"] = round(dl["kb"] + int(r.headers.get("content-length", 0)) / 1024, 1)
            except Exception:
                pass
    page.on("response", count_bytes)

    def shot(label, wait=0):
        if wait:
            page.wait_for_timeout(int(wait * 1000))
        path = f"{name}-{len(log['steps']):02d}-{label}.png"
        page.screenshot(path=os.path.join(OUT, path))
        log["steps"].append(path)

    def test(label, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"error: {e}"[:300]
        log["tests"].append({"test": label, "ok": bool(ok), "detail": str(detail)[:300]})

    js = page.evaluate

    def click(sel):
        try:
            page.click(sel, timeout=5000)
        except Exception as e:
            log["page_errors"].append(f"could not click {sel}: {str(e)[:150]}")

    text = lambda sel: js(f"() => (document.querySelector({json.dumps(sel)}) || {{}}).textContent || ''")
    has_class = lambda sel, c: js(f"() => !!document.querySelector({json.dumps(sel)})?.classList.contains({json.dumps(c)})")
    visible = lambda sel: js(f"() => {{ const e = document.querySelector({json.dumps(sel)}); if (!e) return false; const s = getComputedStyle(e); return s.display !== 'none' && s.visibility !== 'hidden' && e.getBoundingClientRect().height > 0; }}")
    scrub_to = lambda frac: js(f"() => {{ const s = document.querySelector('#scrub'); if (!s) return null; s.value = Math.round(s.max * {frac}); s.dispatchEvent(new Event('input')); return [+s.value, +s.max]; }}")
    count = lambda sel: js(f"() => document.querySelectorAll({json.dumps(sel)}).length")

    def flicker(label, seconds=8):
        """Play and sample the screen; report the biggest drop in radar between two samples in a row."""
        if text("#pi").strip() == "▶":
            js("() => document.querySelector('#play').click()")
        page.wait_for_timeout(2500)          # let the first frames load
        vals, t0 = [], time.time()
        clip = {"x": 0, "y": 0, "width": opts["viewport"]["width"] - 60, "height": opts["viewport"]["height"] - 330}
        labels = []
        while time.time() - t0 < seconds:
            labels.append(text("#ptime"))
            vals.append(radar_amount(page.screenshot(clip=clip)))
        v = np.array(vals)
        drops = [(v[i] - v[i + 1]) / v[i] if v[i] > 0.002 else 0 for i in range(len(v) - 1)]
        big = [f"{labels[i]} -> {labels[i + 1]}: -{d:.0%}" for i, d in enumerate(drops) if d > 0.3]
        log["flicker"][label + "_drops"] = big
        log["flicker"][label] = {"samples": len(v), "mean_radar": round(float(v.mean()), 4),
                                 "worst_drop": round(max(drops), 3) if drops else 0.0,
                                 "flash_like": int(sum(d > 0.5 for d in drops))}
        if text("#pi").strip() != "▶":
            js("() => document.querySelector('#play').click()")   # pause again

    def play_blank(label, seconds=8):
        """Play the loop and count screen refreshes with no radar drawn."""
        if text("#pi").strip() == "▶":
            js("() => document.querySelector('#play').click()")
        r = js(f"""() => new Promise((done) => {{ let n = 0, blank = 0, run = 0, worst = 0, st = 0, stWorst = 0; const t0 = performance.now();
            const tick = () => {{ n++; const now = performance.now(); if (!squall.onScreen()) {{ blank++; run++; worst = Math.max(worst, run); }} else run = 0;
              // an old frame left on screen under the current one (live radar under the forecast, or the reverse)
              if (squall.stale && squall.stale()) {{ if (!st) st = now; stWorst = Math.max(stWorst, now - st); }} else st = 0;
              if (now - t0 < {seconds * 1000}) requestAnimationFrame(tick); else done({{ refreshes: n, blank, longest_blank: worst, longest_stale_ms: Math.round(stWorst) }}); }};
            requestAnimationFrame(tick); }})""")
        if text("#pi").strip() != "▶":
            js("() => document.querySelector('#play').click()")
        log["flicker"][label] = r
        return r

    def drag_flicker(label, jump, seconds=5):
        """Drag the slider the way a finger does (an input event every 30 ms, `jump` frames each) and,
        on every screen refresh, ask the app whether any radar is on screen. Any refresh with nothing
        drawn is a blank flash."""
        if text("#pi").strip() != "▶":
            js("() => document.querySelector('#play').click()")
        r = js(f"""() => new Promise((done) => {{
            const s = document.querySelector('#scrub'); let d = 1, n = 0, blank = 0, run = 0, worst = 0, moves = 0;
            const drag = setInterval(() => {{ let v = +s.value + d * {jump}; if (v > +s.max || v < 0) {{ d = -d; v = +s.value + d * {jump}; }}
              s.value = v; s.dispatchEvent(new Event('input')); moves++; }}, 30);
            const t0 = performance.now();
            const tick = () => {{ n++; if (!squall.onScreen()) {{ blank++; run++; worst = Math.max(worst, run); }} else run = 0;
              if (performance.now() - t0 < {seconds * 1000}) requestAnimationFrame(tick); else {{ clearInterval(drag); done({{ refreshes: n, blank, longest_blank: worst, slider_moves: moves }}); }} }};
            requestAnimationFrame(tick); }})""")
        log["flicker"][label] = r
        return r

    page.goto(SITE + f"?check={int(time.time())}", wait_until="load", timeout=60000)
    page.wait_for_timeout(9000)
    shot("start")
    test("page loaded without script errors", lambda: (not log["page_errors"], log["page_errors"][:2]))
    test("opens paused (no autoplay)", lambda: (text("#pi").strip() == "▶", text("#pi") + " " + text("#ptime")))
    test("forecast panel filled in", lambda: (text("#temp").strip() not in ("", "--"), text("#temp") + " " + text("#place")))
    test("location button shows 'on you' after locating", lambda: (has_class("#me", "here"), js("() => document.querySelector('#me').className")))

    # ---- lightning (GOES GLM flashes from the `lightning` branch): data loaded, and drawn over the Gulf
    page.wait_for_timeout(1500)
    lt = js("() => window.squall && squall.lightning ? squall.lightning() : null") or {}
    log["lightning"] = lt
    test("lightning data loaded (updated within 90 min)", lambda: (bool(lt) and not lt.get("err") and lt.get("ageMin") is not None and lt["ageMin"] <= 90, lt))
    if lt.get("n"):
        back = js("() => { const c = squall.map.getCenter(); return [c.lat, c.lng, squall.map.getZoom()]; }")
        js("() => squall.toNow && squall.toNow()")          # paused at Now (forecast frames show no lightning)
        # the busiest 2-degree box of the last 15 minutes
        spot = js("""() => fetch('https://raw.githubusercontent.com/kramem12/Squall/lightning/strikes.json?m=' + Math.floor(Date.now() / 60000)).then((r) => r.json()).then((d) => {
            const c = new Map(), now = Date.now() / 1000; for (let i = 0; i < d.f.length; i += 3) { if (now - (d.t - d.f[i]) > 1800) continue;
              const la = d.lat0 + d.f[i + 1] / d.q, lo = d.lon0 + d.f[i + 2] / d.q, k = Math.floor(la / 2) + ',' + Math.floor(lo / 2); c.set(k, (c.get(k) || 0) + 1); }
            let best = null, bn = 0; c.forEach((n, k) => { if (n > bn) { bn = n; best = k; } }); if (!best) return null;
            const [a, b] = best.split(',').map(Number); return [a * 2 + 1, b * 2 + 1, bn]; })""")
        log["lightning_spot"] = spot
        if spot:
            js(f"() => squall.map.setView([{spot[0]}, {spot[1]}], 7, {{ animate: false }})"); page.wait_for_timeout(2500)
            log["lightning_zoom7"] = js("() => squall.lightning()")
            shot("lightning-zoom7")
            test("lightning drawn on the map at Now", lambda: ((log["lightning_zoom7"] or {}).get("drawn", 0) > 0, log["lightning_zoom7"]))
        js("() => squall.map.setView([28.5, -88], 5, { animate: false })"); page.wait_for_timeout(2500)
        log["lightning_gulf"] = js("() => squall.lightning()")
        shot("lightning-gulf")
        js(f"() => squall.map.setView([{back[0]}, {back[1]}], {back[2]}, {{ animate: false }})"); page.wait_for_timeout(1000)

    # ---- 6 hr view
    if not has_class('[data-pf="now"]', "on"):
        click('[data-pf="now"]'); page.wait_for_timeout(2000)
    test("6 hr: timeline ends", lambda: (text("#ticks span:first-child").startswith("−") and "hr" in text("#ticks span:last-child"),
                                         text("#ticks span:first-child") + " … " + text("#ticks span:last-child")))
    n6 = js("() => +(document.querySelector('#scrub')?.max || 0) + 1")
    test("6 hr: has 5-minute frames (60+)", lambda: (n6 >= 60, f"{n6} frames"))
    scrub_to(0.9); page.wait_for_timeout(1500)
    test("6 hr: future frame shows a time", lambda: (any(x in text("#ptime") for x in ("AM", "PM")), text("#ptime")))
    click("#nowb"); page.wait_for_timeout(800)
    test("6 hr: Now pill brings the slider back to now", lambda: (js("() => { const a = squall.at(); return a.frame === a.now; }"), js("() => squall.at()")))
    scrub_to(0.9); page.wait_for_timeout(1000)
    # snowfall totals in the 6-hour view: a period total from the 7-day data (it used to show nothing here)
    if not has_class("#qRain", "on"): click("#qRain"); page.wait_for_timeout(1500)
    js("() => document.querySelector('#qLegR [data-tot=\"snow\"]').click()"); page.wait_for_timeout(6000)
    sp = js("() => squall.snowPeriod && squall.snowPeriod()")
    log["snow_period_6hr"] = sp
    test("6 hr: snowfall totals have a period total to show", lambda: (bool(sp) and not sp.get("err") and bool(sp.get("label")), sp))
    shot("snow-totals-6hr")
    js("() => document.querySelector('#qLegR [data-tot=\"rain\"]').click()"); page.wait_for_timeout(800)
    shot("6hr-future")
    test("6 hr: radar colour key shown", lambda: (visible("#model .rkey"), text("#model")))
    flicker("6hr")
    test("6 hr: playback never blanks the radar", lambda: (play_blank("6hr_play", 16)["blank"] == 0, log["flicker"]["6hr_play"]))
    test("6 hr: playback leaves no old radar behind (live under forecast or the reverse)",
         lambda: (log["flicker"]["6hr_play"].get("longest_stale_ms", 0) < 1000, log["flicker"]["6hr_play"]))
    # live radar zoomed in over the strongest echo on screen
    scrub_to(0.05); page.wait_for_timeout(4000)
    img = np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB")).astype(np.int16)
    h, w = img.shape[:2]; sat = (img.max(-1) - img.min(-1))[: h - 330, : w - 60]; ys, xs = np.nonzero(sat > 90)
    if len(xs):
        back = js("() => { const c = squall.map.getCenter(); return [c.lat, c.lng, squall.map.getZoom()]; }")
        cx, cy = int(np.median(xs)), int(np.median(ys))
        js(f"() => squall.map.setZoomAround(L.point({cx}, {cy}), 6, {{ animate: false }})"); shot("6hr-past-region", 4)
        js(f"() => squall.map.setZoomAround(L.point({cx}, {cy}), 10, {{ animate: false }})"); shot("6hr-past-zoom10", 4)
        js(f"() => squall.map.setView([{back[0]}, {back[1]}], {back[2]}, {{ animate: false }})"); page.wait_for_timeout(1500)
    drag_flicker("6hr_drag", 1)
    drag_flicker("6hr_fling", 7)
    test("6 hr: dragging the slider never blanks the radar",
         lambda: (log["flicker"]["6hr_drag"]["blank"] + log["flicker"]["6hr_fling"]["blank"] == 0,
                  f'drag {log["flicker"]["6hr_drag"]} fling {log["flicker"]["6hr_fling"]}'))

    # ---- 7 days
    click('[data-pf="week"]'); page.wait_for_timeout(9000)
    n7 = js("() => +(document.querySelector('#scrub')?.max || 0) + 1")
    test("7 days: frames loaded (150+ with 15-minute steps)", lambda: (n7 >= 150, f"{n7} frames"))
    test("7 days: key has rain, snow and ice", lambda: (all(w in text("#model") for w in ("Rain", "Snow", "Ice")), text("#model")))
    scrub_to(0.6); page.wait_for_timeout(800); click("#nowb"); page.wait_for_timeout(800)
    test("7 days: Now pill brings the slider back to now", lambda: (js("() => { const a = squall.at(); return a.frame === a.now; }"), js("() => squall.at()") | {"time": text("#ptime")}))
    est = []
    for frac in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8):
        scrub_to(frac); page.wait_for_timeout(400); est.append(text("#ptime"))
    test("7 days: some frames marked 'est.'", lambda: (any("est." in e for e in est), est))
    scrub_to(0.12); shot("7day-hrrr", 3)
    scrub_to(0.7); shot("7day-ecmwf", 3)
    flicker("7day")
    test("7 days: playback never blanks the radar", lambda: (play_blank("7day_play")["blank"] == 0, log["flicker"]["7day_play"]))
    test("7 days: radar drawn by the graphics chip (WebGL2)", lambda: (js("() => !!(window.squall && squall.RV.ok)"), js("() => window.squall ? 'RV.ok=' + squall.RV.ok : 'no handle'")))

    scrub_to(0.1); page.wait_for_timeout(1500)
    drag_flicker("7day_drag", 1)        # slow drag through neighbouring frames
    drag_flicker("7day_fling", 9)       # fast fling: frames not loaded yet; the old one must stay on screen
    test("7 days: dragging the slider never blanks the radar",
         lambda: (log["flicker"]["7day_drag"]["blank"] + log["flicker"]["7day_fling"]["blank"] == 0,
                  f'drag {log["flicker"]["7day_drag"]} fling {log["flicker"]["7day_fling"]}'))

    # zoomed in to town level over the heaviest precipitation on screen: edges should be smooth, not blocky
    scrub_to(0.12); page.wait_for_timeout(3000)
    img = np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB")).astype(np.int16)
    h, w = img.shape[:2]
    sat = (img.max(-1) - img.min(-1))[: h - 330, : w - 60]
    ys, xs = np.nonzero(sat > 90)
    if len(xs):
        cx, cy = int(np.median(xs)), int(np.median(ys))
        back = js("() => { const c = squall.map.getCenter(); return [c.lat, c.lng, squall.map.getZoom()]; }")
        for z in (9, 11):
            js(f"() => squall.map.setZoomAround(L.point({cx}, {cy}), {z}, {{ animate: false }})")
            shot(f"7day-zoom{z}", 3)
        log["steps"].append(f"zoom target {cx},{cy}")
        js("() => squall.map.setView([42, -97], 4, { animate: false })")
        scrub_to(0.12); shot("7day-wide-hrrr", 3)
        scrub_to(0.7); shot("7day-wide-ecmwf", 3)
        js(f"() => squall.map.setView([{back[0]}, {back[1]}], {back[2]}, {{ animate: false }})"); page.wait_for_timeout(1500)

    # ---- buttons, keys and legend
    click("#qTemp"); page.wait_for_timeout(5000)
    test("temperature on: key opens under its button", lambda: (has_class("#qLegT", "open"), text("#qLegT")[:30]))
    test("temperature on: legend folds", lambda: (has_class("#legend", "min"), js("() => document.querySelector('#legend').className")))
    shot("temps-on")
    click("#qRain"); page.wait_for_timeout(5000)
    test("rain on turns temperature off", lambda: (not has_class("#qTemp", "on") and has_class("#qRain", "on"),
                                                   "temp on=%s rain on=%s" % (has_class("#qTemp", "on"), has_class("#qRain", "on"))))
    test("rain key open, temperature key closed", lambda: (has_class("#qLegR", "open") and not has_class("#qLegT", "open"), ""))
    shot("rain-totals-7day")
    click("#legend"); page.wait_for_timeout(600)
    test("opening the legend folds the rain key and shows the arrow tab", lambda: (not has_class("#qLegR", "open") and visible("#keytab"), ""))
    shot("legend-open")
    click("#keytab"); page.wait_for_timeout(600)
    test("arrow tab brings the key back and folds the legend",
         lambda: (has_class("#qLegR", "open") and has_class("#legend", "min") and not visible("#keytab"), ""))
    click("#qWind"); page.wait_for_timeout(800)
    test("wind button turns wind off", lambda: (not has_class("#qWind", "on"), ""))
    click("#qWind"); page.wait_for_timeout(800)
    test("wind button turns wind back on", lambda: (has_class("#qWind", "on"), ""))

    # ---- layers menu
    click("#lay"); page.wait_for_timeout(700)
    test("layers menu opens with a Done button", lambda: (has_class("#layers", "open") and visible("#lclose"), ""))
    shot("layers-panel")
    js("() => document.querySelector('[data-u=\"metric\"]').click()"); page.wait_for_timeout(500)
    test("metric units change the rain key to mm", lambda: ("mm" in text("#qLegR"), text("#qLegR")[:20]))
    js("() => document.querySelector('[data-u=\"imperial\"]').click()"); page.wait_for_timeout(300)
    click("#lclose"); page.wait_for_timeout(600)
    test("Done closes the layers menu", lambda: (not has_class("#layers", "open"), ""))

    # ---- picking a spot and saving it
    before = text("#place")
    size = opts["viewport"]
    page.mouse.click(size["width"] * 0.35, size["height"] * 0.35, button="right")     # right-click = long-press
    page.wait_for_timeout(4000)
    test("long-press / right-click picks a new spot", lambda: (text("#place") != before, f"{before} -> {text('#place')}"))
    click("#star"); page.wait_for_timeout(500)
    test("star saves the place", lambda: (text("#star").strip() == "★" and "Saved places" in text("#favwrap"), text("#favwrap")[:60]))
    click("#star")

    # ---- forecast panel
    click('[data-pf="now"]'); page.wait_for_timeout(1500)
    js("() => document.querySelector('#handle').dispatchEvent(new PointerEvent('pointerup'))")
    page.wait_for_timeout(1500)
    test("forecast panel opens with the 10-day outlook chart and graphs", lambda: (
        count("#outlook .oscroll > svg") == 1 and count("#outlook svg text.oh") >= 5 and count("#graphs .graph > svg") == 3,
        "outlook=%s highs=%s graphs=%s" % (count("#outlook .oscroll > svg"), count("#outlook svg text.oh"), count("#graphs .graph > svg"))))
    test("forecast panel has the 48-hour chart (a column every 3 hours)", lambda: (
        count("#next48 .oscroll > svg") == 1 and count("#next48 svg text.od") >= 13 and count("#next48 svg text.oh") >= 13,
        "svg=%s heads=%s temps=%s read=%s" % (count("#next48 .oscroll > svg"), count("#next48 svg text.od"), count("#next48 svg text.oh"), text("#n48read"))))
    shot("forecast-sheet")
    # history dropdown under the graphs: opens to the last 48 hours of the same three graphs
    js("() => document.querySelector('#hist').scrollIntoView({ block: 'start' })")
    click("#hist summary"); page.wait_for_timeout(3000)
    hist = lambda: js("""() => ({ n: document.querySelectorAll('#histg .graph > svg').length,
      pts: [...document.querySelectorAll('#histg .graph > svg')].map((s) => +s.dataset.n),
      sums: [...document.querySelectorAll('#histg .gs')].map((s) => s.textContent),
      msg: (document.querySelector('#histg .hmsg') || {}).textContent || '' })""")
    test("history dropdown shows the last 48 hours (3 graphs of 49 hourly points, with summaries)", lambda: (lambda r: (
        r["n"] == 3 and all(p == 49 for p in r["pts"]) and len(r["sums"]) == 3, r))(hist()))
    shot("history")
    click("#hist summary")

    # ---- can the page read live-radar pixels (needed to recolour them)? and fronts
    log["probe"] = js("""async () => { const out = {}; const now = new Date(Date.now() - 15 * 60000), p = (n) => String(n).padStart(2, '0');
      const ts = `${now.getUTCFullYear()}${p(now.getUTCMonth() + 1)}${p(now.getUTCDate())}${p(now.getUTCHours())}${p(Math.floor(now.getUTCMinutes() / 5) * 5)}`;
      const urls = { tile: 'https://mesonet.agron.iastate.edu/cache/tile.py/1.0.0/nexrad-n0q-900913/6/16/23.png',
        tile_c: `https://mesonet.agron.iastate.edu/c/tile.py/1.0.0/ridge::USCOMP-N0Q-${ts}/6/16/23.png`,
        wms: 'https://mesonet.agron.iastate.edu/cgi-bin/wms/nexrad/n0q.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.1.1&LAYERS=nexrad-n0q&STYLES=&SRS=EPSG:3857&BBOX=-10000000,4000000,-9000000,5000000&WIDTH=256&HEIGHT=256&FORMAT=image/png&TRANSPARENT=true',
        ramp: 'https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/n0q_ramp.png' };
      for (const [k, u] of Object.entries(urls)) { try { const r = await fetch(u, { mode: 'cors' }); out[k] = r.status + ' ' + (r.headers.get('content-type') || '') + ' ' + (await r.blob()).size; } catch (e) { out[k] = 'blocked: ' + e.message; } }
      out.fronts = (window.squall && squall.fronts) ? squall.fronts() : 'n/a';
      out.live = (window.squall && squall.live) ? squall.live() : 'n/a';
      if (window.squall && squall.calLoad) { try { await squall.calLoad(); } catch (e) { out.calErr = String(e); } }
      out.cal = (window.squall && squall.cal) ? squall.cal() : 'n/a';
      out.outlook = (window.squall && squall.outlook) ? squall.outlook() : 'n/a';
      out.calAmounts = document.querySelectorAll('#cal .calg .am').length;
      return out; }""")
    pr = log["probe"] if isinstance(log["probe"], dict) else {}
    test("30-day outlook has daily amounts for the first 10 days (and a line for them in each day)", lambda: (
        isinstance(pr.get("cal"), dict) and (pr["cal"].get("amounts") or 0) >= 9 and pr.get("calAmounts", 0) >= 28,
        "amounts=%s lines=%s chart=%s" % (pr.get("cal", {}).get("amounts") if isinstance(pr.get("cal"), dict) else pr.get("cal"),
                                         pr.get("calAmounts"), (pr.get("outlook") or {}).get("amounts") if isinstance(pr.get("outlook"), dict) else None)))

    # ---- published data
    m = js("""async () => { try { return await (await fetch('data/manifest.json?x=' + Date.now())).json(); } catch (e) { return null; } }""")
    if m:
        ft = sorted(f["t"] for f in m["frames"])
        gaps = sorted(set(b - a for a, b in zip(ft, ft[1:])))
        nt = sorted(f["t"] for f in m.get("now", []))
        ngaps = sorted(set(b - a for a, b in zip(nt, nt[1:])))
        log["manifest"] = {"generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(m["generated"])), "runs": m.get("runs"),
                           "errors": m.get("errors"), "frames": len(ft), "est_frames": sum(1 for f in m["frames"] if f.get("interp")),
                           "frame_gaps_min": [g // 60 for g in gaps][:8], "now_frames": len(nt), "now_gaps_min": [g // 60 for g in ngaps][:5],
                           "wx_grids": len(m.get("wx", []))}
        test("data: no build errors", lambda: (not m.get("errors"), m.get("errors")))
        test("data: 7-day frames 15 min apart at first", lambda: (bool(gaps) and gaps[0] == 900, [g // 60 for g in gaps][:6]))
        test("data: 6-hour frames every 5 minutes", lambda: (bool(ngaps) and ngaps[0] == 300, [g // 60 for g in ngaps][:5]))
        test("data: maps are fresh (under 4 h old)", lambda: (time.time() - m["generated"] < 4 * 3600, log["manifest"]["generated"]))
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
for name, r in report["runs"].items():
    print("==", name)
    for t in r.get("tests", []):
        print(("PASS " if t["ok"] else "FAIL ") + t["test"], "-", t["detail"][:120])
    print("flicker", r.get("flicker"), "errors", r.get("page_errors"))
