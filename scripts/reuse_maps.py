#!/usr/bin/env python3
"""Copy the currently published forecast maps into the new site build.

Used when a change only touches the app (not the map-building code), so the job can
publish in a few minutes instead of rebuilding every map. The scheduled run every
3 hours still rebuilds everything with fresh data.

Usage: python scripts/reuse_maps.py SITE_URL OUTPUT_DIR
"""
import concurrent.futures as cf
import os
import sys

import requests

site, out = sys.argv[1].rstrip("/"), sys.argv[2]
os.makedirs(out, exist_ok=True)
s = requests.Session()
r = s.get(f"{site}/data/manifest.json", timeout=30)
r.raise_for_status()
manifest = r.json()
fmt = manifest.get("fmt", "")
def entry_files(e, fmt):
    """files behind one manifest entry: value maps X.webp + X_t.png (+ motion field), or an old colour PNG"""
    if not fmt.startswith("values"):
        return [e["file"]] if "file" in e else []
    return ([e["file"][:-4] + ".webp", e["file"][:-4] + "_t.png"] if "file" in e else []) + ([e["flow"]] if "flow" in e else [])
WX_FILES = [x for w in manifest.get("wx", []) for x in (w["wind"], w["acc"])]
files = [x for e in manifest.get("frames", []) + manifest.get("wide", []) for x in entry_files(e, fmt)]
files += [x for e in manifest.get("now", []) for x in entry_files(e, manifest.get("nowFmt", fmt))]   # fallback if the hourly 6-hour update fails
files += WX_FILES
for key in ("pts", "nowPts"):                         # spot time series tiles (colour the time slider)
    P = manifest.get(key)
    if P:
        files += [f"{P['folder']}/{ty}_{tx}.png" for ty in range(-(-P["ny"] // P["tile"])) for tx in range(-(-P["nx"] // P["tile"]))]
if len(files) < 10:
    sys.exit("published site has too few maps to reuse")


def get(name):
    resp = s.get(f"{site}/data/{name}", timeout=60)
    resp.raise_for_status()
    os.makedirs(os.path.dirname(os.path.join(out, name)), exist_ok=True)
    with open(os.path.join(out, name), "wb") as f:
        f.write(resp.content)


with cf.ThreadPoolExecutor(8) as ex:
    list(ex.map(get, files))
for extra in ("n0q_palette.json", "fronts_srp.txt"):     # optional small files
    try:
        get(extra)
    except Exception:
        pass
with open(os.path.join(out, "manifest.json"), "wb") as f:
    f.write(r.content)
print(f"reused {len(files)} map files from {site}")
