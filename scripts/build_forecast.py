#!/usr/bin/env python3
"""Build Squall's 7-day forecast radar maps.

Hours 1-48: NOAA HRRR (3 km) composite reflectivity, coloured by HRRR's
            categorical precipitation type (rain / snow / ice and freezing rain).
Days 2-7:   ECMWF IFS open data (0.1 degree, falling back to 0.25 degree) total
            precipitation turned into a radar-style intensity, coloured by ECMWF
            precipitation type.

Every frame is drawn on one Web Mercator canvas over the lower 48 states and
saved as a small palette PNG. A manifest.json lists the frames for the app.

Usage: python scripts/build_forecast.py OUTPUT_DIR
"""
import concurrent.futures as cf
import datetime as dt
import json
import math
import os
import sys
import tempfile
import time

import numpy as np
import requests
from PIL import Image

UTC = dt.timezone.utc
NOW = dt.datetime.now(UTC)
HORIZON_H = 168                      # 7 days
HRRR_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "Squall weather app forecast builder (GitHub Actions)"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- target grids
def merc_y(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def make_grid(west, east, south, north, width):
    """Pixel-centre lat/lon of a Web Mercator image, so Leaflet can lay it on the map as-is."""
    yn, ys, xw, xe = merc_y(north), merc_y(south), math.radians(west), math.radians(east)
    height = int(round(width * (yn - ys) / (xe - xw)))
    x = xw + (np.arange(width) + 0.5) * (xe - xw) / width
    y = yn - (np.arange(height) + 0.5) * (yn - ys) / height
    return {"W": width, "H": height, "bounds": [[south, west], [north, east]],
            "lon": np.degrees(x)[None, :].repeat(height, 0), "lat": np.degrees(np.arctan(np.sinh(y)))[:, None].repeat(width, 1)}


# Sharp map: the whole HRRR domain at ~2.6 km a pixel (HRRR is 3 km).
DETAIL = make_grid(-131.0, -60.0, 20.0, 55.5, 2520)
# Wide map: North America at ~6-8 km a pixel, finer than ECMWF's own 0.1 degree grid, so nothing is lost.
WIDE = make_grid(-170.0, -50.0, 7.0, 72.0, 1600)
HRRR_WIDE_MASK = None          # wide-map pixels that HRRR covers, filled in by build_hrrr


def unit_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


# ---------------------------------------------------------------- colours
# NWS-style reflectivity scale. Index 0 is transparent.
# Rain never uses blue, so blue always means snow and pink always means ice or a mix.
RAIN = [(10, "#a6e3a0"), (15, "#6fd16a"), (20, "#38b83c"), (25, "#169a26"), (30, "#0b7a1d"), (35, "#f2e41d"),
        (40, "#f5bd12"), (45, "#f58c0f"), (50, "#ee4b10"), (55, "#d3141c"), (60, "#a10a18"), (65, "#ff3ad8"),
        (70, "#b52ad6"), (75, "#ffffff")]
SNOW = [(10, "#b8e3ff"), (15, "#8ccaff"), (20, "#5aa9ff"), (25, "#3381f5"), (30, "#1c5bd9"), (35, "#0f3aa8")]
MIX = [(10, "#ffc2ea"), (20, "#ff8fd6"), (30, "#ff52bd"), (40, "#d81b98")]
PALETTE = [(0, 0, 0)]
OFFSET = {}
for name, scale in (("rain", RAIN), ("snow", SNOW), ("mix", MIX)):
    OFFSET[name] = len(PALETTE)
    PALETTE += [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for _, c in scale]
FLAT_PALETTE = [v for rgb in PALETTE for v in rgb] + [0] * (768 - 3 * len(PALETTE))
ALPHA = bytes([0] + [205] * (len(PALETTE) - 1))


def colourize(dbz, ptype):
    """dbz: float array on the target grid (nan = no data). ptype: 0 rain, 1 snow, 2 mix."""
    out = np.zeros(dbz.shape, np.uint8)
    d = np.nan_to_num(dbz, nan=-99.0)
    for code, name, scale in ((0, "rain", RAIN), (1, "snow", SNOW), (2, "mix", MIX)):
        th = np.array([t for t, _ in scale], float)
        k = np.searchsorted(th, d, side="right") - 1          # -1 means below the first threshold
        sel = (ptype == code) & (k >= 0)
        out[sel] = OFFSET[name] + k[sel]
    return out


def save_png(idx, path):
    img = Image.fromarray(idx, "P")
    img.putpalette(FLAT_PALETTE)
    img.info["transparency"] = ALPHA
    img.save(path, optimize=True, transparency=ALPHA)


# ---------------------------------------------------------------- HRRR
def hrrr_url(run, fxx, idx=False):
    return f"{HRRR_BASE}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{fxx:02d}.grib2" + (".idx" if idx else "")


def latest_hrrr_run():
    """Newest 00/06/12/18 UTC run whose 48-hour forecast is already published."""
    base = NOW.replace(minute=0, second=0, microsecond=0)
    base -= dt.timedelta(hours=base.hour % 6)
    for k in range(5):
        run = base - dt.timedelta(hours=6 * k)
        r = SESSION.head(hrrr_url(run, 48, idx=True), timeout=20)
        if r.status_code == 200:
            return run
    raise RuntimeError("no recent HRRR run with 48 h forecasts")


WANT = {"REFC": ":REFC:entire atmosphere:", "CSNOW": ":CSNOW:surface:", "CFRZR": ":CFRZR:surface:", "CICEP": ":CICEP:surface:"}


def hrrr_fetch(run, fxx, folder):
    """Download only the 4 GRIB messages we need, using the .idx byte offsets."""
    lines = SESSION.get(hrrr_url(run, fxx, idx=True), timeout=30).text.strip().splitlines()
    starts = [int(l.split(":")[1]) for l in lines]
    path = os.path.join(folder, f"hrrr_{fxx:02d}.grib2")
    with open(path, "wb") as f:
        for key, pat in WANT.items():
            for i, l in enumerate(lines):
                if pat in l and " ave" not in l and "acc" not in l:
                    end = starts[i + 1] - 1 if i + 1 < len(lines) else ""
                    for attempt in range(3):
                        r = SESSION.get(hrrr_url(run, fxx), headers={"Range": f"bytes={starts[i]}-{end}"}, timeout=60)
                        if r.status_code in (200, 206):
                            f.write(r.content)
                            break
                        time.sleep(2 + attempt * 3)
                    else:
                        raise RuntimeError(f"HRRR f{fxx:02d} {key}: HTTP {r.status_code}")
                    break
    return path


def build_hrrr(outdir, frames):
    import pygrib
    from scipy.spatial import cKDTree

    run = latest_hrrr_run()
    log("HRRR run", run.isoformat())
    hours = [f for f in range(1, 49) if run + dt.timedelta(hours=f) >= NOW - dt.timedelta(minutes=40)]
    tmp = tempfile.mkdtemp()
    with cf.ThreadPoolExecutor(8) as ex:
        paths = dict(zip(hours, ex.map(lambda f: hrrr_fetch(run, f, tmp), hours)))
    lookup = None
    for fxx in hours:
        grbs = pygrib.open(paths[fxx])
        fields = {}
        for g in grbs:
            fields.setdefault(g.shortName.lower(), g)
        refc = fields.get("refc")
        if refc is None:
            log("HRRR f%02d has no REFC, skipped" % fxx)
            continue
        if lookup is None:     # nearest HRRR grid cell for each pixel, built once
            lat, lon = refc.latlons()
            tree = cKDTree(unit_xyz(lat.ravel(), lon.ravel()))
            dist, nn = tree.query(unit_xyz(DETAIL["lat"].ravel(), DETAIL["lon"].ravel()), k=1, workers=-1)
            inside = dist < 4.0 / 6371.0
            lookup = (nn, inside)
            global HRRR_WIDE_MASK
            wd, _ = tree.query(unit_xyz(WIDE["lat"].ravel(), WIDE["lon"].ravel()), k=1, workers=-1)
            HRRR_WIDE_MASK = (wd < 4.0 / 6371.0).reshape(WIDE["H"], WIDE["W"])
        nn, inside = lookup
        vals = np.ma.filled(refc.values, np.nan).ravel()
        dbz = np.where(inside, vals[nn], np.nan).reshape(DETAIL["H"], DETAIL["W"])
        ptype = np.zeros(dbz.shape, np.uint8)
        for name, code in (("csnow", 1), ("cfrzr", 2), ("cicep", 2)):
            if name in fields:
                v = np.ma.filled(fields[name].values, 0).ravel()[nn].reshape(DETAIL["H"], DETAIL["W"])
                ptype[v >= 0.5] = code
        valid = run + dt.timedelta(hours=fxx)
        name = f"hrrr_{valid:%Y%m%d%H}.png"
        save_png(colourize(dbz, ptype), os.path.join(outdir, name))
        frames.append({"t": int(valid.timestamp()), "src": "hrrr", "file": name})
        grbs.close()
    log("HRRR frames", len(hours))
    return run


# ---------------------------------------------------------------- ECMWF
EC_PTYPE = {1: 0, 3: 2, 5: 1, 6: 1, 7: 2, 8: 2, 12: 2}   # code table 4.201 -> rain/snow/mix


def bilinear(lat_axis, lon_axis, field, G):
    """Sample a regular lat/lon field at every target pixel."""
    from scipy.ndimage import map_coordinates
    lon_axis = ((lon_axis + 180) % 360) - 180
    order = np.argsort(lon_axis)
    lon_axis, field = lon_axis[order], field[:, order]
    if lat_axis[0] > lat_axis[-1]:
        lat_axis, field = lat_axis[::-1], field[::-1]
    fi = np.interp(G["lat"], lat_axis, np.arange(len(lat_axis)))
    fj = np.interp(G["lon"], lon_axis, np.arange(len(lon_axis)))
    return map_coordinates(field, [fi, fj], order=1, mode="nearest")


def nearest(lat_axis, lon_axis, field, G):
    lon_axis = ((lon_axis + 180) % 360) - 180
    order = np.argsort(lon_axis)
    lon_axis, field = lon_axis[order], field[:, order]
    if lat_axis[0] > lat_axis[-1]:
        lat_axis, field = lat_axis[::-1], field[::-1]
    i = np.clip(np.rint(np.interp(G["lat"], lat_axis, np.arange(len(lat_axis)))).astype(int), 0, len(lat_axis) - 1)
    j = np.clip(np.rint(np.interp(G["lon"], lon_axis, np.arange(len(lon_axis)))).astype(int), 0, len(lon_axis) - 1)
    return field[i, j]


# ECMWF open data mirrors. We fetch only the two GRIB messages we need from each file
# (using its .index byte offsets), with short retries and a hard time budget, so a busy
# mirror can never stall the whole job.
EC_BASES = [("aws", "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com"),
            ("google", "https://storage.googleapis.com/ecmwf-open-data"),
            ("ecmwf", "https://data.ecmwf.int/forecasts")]
EC_BUDGET_S = 18 * 60


class Busy(Exception):
    pass


def get_retry(url, deadline, headers=None, tries=3):
    err = None
    for k in range(tries):
        if time.time() > deadline:
            raise Busy("time budget used up")
        try:
            r = SESSION.get(url, headers=headers, timeout=45)
        except requests.RequestException as e:
            err = e
        else:
            if r.status_code in (200, 206):
                return r
            if r.status_code == 404:
                raise FileNotFoundError(url)
            err = f"HTTP {r.status_code}"
        time.sleep(4 * (k + 1))
    raise Busy(f"{url.rsplit('/', 1)[-1]}: {err}")


def ec_stem(base, run, step, resol):
    return f"{base}/{run:%Y%m%d}/{run:%H}z/ifs/{resol}/oper/{run:%Y%m%d%H}0000-{step}h-oper-fc" + ("-sfc" if resol == "0p1" else "")


def ec_step(base, run, step, resol, deadline):
    stem = ec_stem(base, run, step, resol)
    parts = []
    for line in get_retry(stem + ".index", deadline).text.splitlines():
        try:
            j = json.loads(line)
        except ValueError:
            continue
        if j.get("param") in ("tp", "ptype") and j.get("levtype", "sfc") == "sfc":
            parts.append((int(j["_offset"]), int(j["_length"])))
    if not parts:
        raise RuntimeError(f"step {step}: no tp/ptype in index")
    return b"".join(get_retry(stem + ".grib2", deadline, {"Range": f"bytes={o}-{o + n - 1}"}).content for o, n in parts)


def build_ecmwf(outdir, frames, wide, hrrr_end):
    import pygrib

    deadline = time.time() + EC_BUDGET_S
    # Only the 00 and 12 UTC runs reach 7 days, so try the newest of those first.
    base = NOW.replace(minute=0, second=0, microsecond=0)
    base -= dt.timedelta(hours=base.hour % 12)
    runs = [base - dt.timedelta(hours=12 * k) for k in range(4)]
    steps = list(range(0, 145, 3)) + list(range(150, 241, 6))
    path, last_err = None, None
    for run in runs:
        need = [s for s in steps if NOW - dt.timedelta(hours=2) < run + dt.timedelta(hours=s) <= NOW + dt.timedelta(hours=HORIZON_H + 3)]
        if not need:
            continue
        prev = steps[max(0, steps.index(need[0]) - 1)]
        get = sorted(set(need + [prev]))
        for resol in ("0p1", "0p25"):
            for name, url in EC_BASES:
                if time.time() > deadline:
                    raise Busy(f"ECMWF time budget used up ({last_err})")
                try:
                    # is this run fully published here? (its last step exists)
                    get_retry(ec_stem(url, run, get[-1], resol) + ".index", deadline, tries=1)
                    with cf.ThreadPoolExecutor(6) as ex:
                        blobs = list(ex.map(lambda st: ec_step(url, run, st, resol, deadline), get))
                    path = os.path.join(tempfile.mkdtemp(), "ec.grib2")
                    with open(path, "wb") as f:
                        for blob in blobs:
                            f.write(blob)
                    log("ECMWF run", run.isoformat(), name, resol, "steps", len(get))
                    break
                except FileNotFoundError:
                    last_err = f"{run:%d %HZ} {resol} not on {name} yet"
                    log("ECMWF", last_err)
                except Exception as e:  # busy mirror: move on quickly
                    last_err = f"{name} {resol}: {e}"
                    log("ECMWF", run.isoformat(), last_err[:200])
            if path:
                break
        if path:
            break
    if not path:
        raise RuntimeError(f"ECMWF unavailable: {last_err}")

    # keep only North America from each global field, so memory stays small
    tp, pt, crop = {}, {}, None
    for g in pygrib.open(path):
        if crop is None:
            lat, lon = g.latlons()
            la, lo = lat[:, 0].copy(), lon[0, :].copy()
            lo180 = ((lo + 180) % 360) - 180
            (ws, ww), (wn, we) = WIDE["bounds"]
            rows = np.where((la >= ws - 2) & (la <= wn + 2))[0]
            cols = np.where((lo180 >= ww - 2) & (lo180 <= we + 2))[0]
            crop = lambda a, r=rows, c=cols: a[np.ix_(r, c)]
            la_c, lo_c = la[rows], lo[cols]
            del lat, lon
        v = crop(np.ma.filled(g.values, np.nan)).astype(np.float32)
        if g.shortName == "tp":
            tp[int(g.endStep)] = v
        elif g.shortName == "ptype":
            pt[int(g.endStep)] = v
    if crop is None:
        raise RuntimeError("ECMWF file had no fields")
    (ds, dw), (dn, de) = DETAIL["bounds"]
    in_detail = (WIDE["lat"] >= ds) & (WIDE["lat"] <= dn) & (WIDE["lon"] >= dw) & (WIDE["lon"] <= de)

    def render(G, rate, code):
        r = bilinear(la_c, lo_c, rate, G)
        with np.errstate(divide="ignore", invalid="ignore"):
            dbz = np.where(r >= 0.05, 10 * np.log10(200.0 * np.power(r, 1.6)), np.nan)   # Marshall-Palmer Z-R
        ptype = np.zeros(dbz.shape, np.uint8)
        if code is not None:
            c = nearest(la_c, lo_c, code, G).astype(int)
            for k, p in EC_PTYPE.items():
                ptype[c == k] = p
        return dbz, ptype

    steps_sorted = sorted(tp)
    for a, b in zip(steps_sorted, steps_sorted[1:]):
        if b not in need:
            continue
        valid = run + dt.timedelta(hours=b)
        rate = np.clip((tp[b] - tp[a]) * 1000.0 / (b - a), 0, None)   # mm per hour
        code = np.nan_to_num(pt[b], nan=0) if b in pt else None
        sharp = valid > hrrr_end
        # Wide North America map, with a hole where a sharper map is drawn on top (HRRR area, or the sharp ECMWF box).
        dbz, ptype = render(WIDE, rate, code)
        hole = in_detail if sharp or HRRR_WIDE_MASK is None else HRRR_WIDE_MASK
        dbz[hole] = np.nan
        wname = f"ecw_{valid:%Y%m%d%H}.png"
        save_png(colourize(dbz, ptype), os.path.join(outdir, wname))
        wide.append({"t": int(valid.timestamp()), "file": wname})
        if sharp:
            dbz, ptype = render(DETAIL, rate, code)
            name = f"ecmwf_{valid:%Y%m%d%H}.png"
            save_png(colourize(dbz, ptype), os.path.join(outdir, name))
            frames.append({"t": int(valid.timestamp()), "src": "ecmwf", "file": name, "span": b - a})
    log("ECMWF frames", sum(f["src"] == "ecmwf" for f in frames))
    return run


def carry_over(outdir, frames, wide, hrrr_end):
    """ECMWF was unreachable: reuse the still-current ECMWF maps from the live site."""
    site = os.environ.get("SITE_URL", "").rstrip("/")
    if not site:
        return None
    old = SESSION.get(f"{site}/data/manifest.json", timeout=30).json()
    keep_f = [f for f in old.get("frames", []) if f.get("src") == "ecmwf" and f["t"] > hrrr_end.timestamp()]
    keep_w = [w for w in old.get("wide", []) if w["t"] >= (NOW - dt.timedelta(hours=2)).timestamp()]
    for item in keep_f + keep_w:
        r = SESSION.get(f"{site}/data/{item['file']}", timeout=60)
        r.raise_for_status()
        with open(os.path.join(outdir, item["file"]), "wb") as f:
            f.write(r.content)
    frames += keep_f
    wide += keep_w
    log("carried over", len(keep_f), "ECMWF frames and", len(keep_w), "wide maps from the last publish")
    return old.get("runs", {}).get("ecmwf")


# ---------------------------------------------------------------- main
def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "_site/data"
    os.makedirs(outdir, exist_ok=True)
    frames, wide, runs, errors = [], [], {}, []
    try:
        runs["hrrr"] = build_hrrr(outdir, frames).isoformat()
    except Exception as e:
        errors.append(f"HRRR: {e}")
        log("HRRR failed:", e)
    hrrr_end = max((dt.datetime.fromtimestamp(f["t"], UTC) for f in frames), default=NOW)
    try:
        runs["ecmwf"] = build_ecmwf(outdir, frames, wide, hrrr_end if runs.get("hrrr") else NOW - dt.timedelta(hours=3)).isoformat()
    except Exception as e:
        errors.append(f"ECMWF: {e}")
        log("ECMWF failed:", e)
        try:
            prev_run = carry_over(outdir, frames, wide, hrrr_end)
            if prev_run:
                runs["ecmwf"] = prev_run
        except Exception as e2:
            log("carry-over failed:", e2)
    frames.sort(key=lambda f: f["t"])
    wide.sort(key=lambda f: f["t"])
    manifest = {"generated": int(NOW.timestamp()), "bounds": DETAIL["bounds"], "size": [DETAIL["W"], DETAIL["H"]],
                "wideBounds": WIDE["bounds"], "wideSize": [WIDE["W"], WIDE["H"]],
                "runs": runs, "errors": errors, "frames": frames, "wide": wide}
    with open(os.path.join(outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
    log("wrote", len(frames), "frames;", "errors:", errors or "none")
    if not frames:
        sys.exit(1)


if __name__ == "__main__":
    main()
