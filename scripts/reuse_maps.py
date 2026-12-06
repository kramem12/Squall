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
vals = manifest.get("fmt") == "values-v1"           # radar frames stored as values: X.webp + X_t.png
radar = [f["file"] for f in manifest.get("frames", [])] + [w["file"] for w in manifest.get("wide", [])]
WX_FILES = [x for w in manifest.get("wx", []) for x in (w["wind"], w["acc"])]
radar += [n["file"] for n in manifest.get("now", [])]      # kept as a fallback if the hourly 6-hour update fails
files = [x for n in radar for x in ((n[:-4] + ".webp", n[:-4] + "_t.png") if vals else (n,))]
files += WX_FILES
if len(files) < 10:
    sys.exit("published site has too few maps to reuse")


def get(name):
    resp = s.get(f"{site}/data/{name}", timeout=60)
    resp.raise_for_status()
    with open(os.path.join(out, name), "wb") as f:
        f.write(resp.content)


with cf.ThreadPoolExecutor(8) as ex:
    list(ex.map(get, files))
with open(os.path.join(out, "manifest.json"), "wb") as f:
    f.write(r.content)
print(f"reused {len(files)} map files from {site}")
