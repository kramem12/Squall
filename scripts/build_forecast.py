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
WEST, EAST, SOUTH, NORTH = -127.0, -65.0, 21.0, 52.5
WIDTH = 2200                         # px; about 2.6 km per pixel at 40 N
HRRR_BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "Squall weather app forecast builder (GitHub Actions)"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- target grid
def merc_y(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


Y_N, Y_S = merc_y(NORTH), merc_y(SOUTH)
X_W, X_E = math.radians(WEST), math.radians(EAST)
HEIGHT = int(round(WIDTH * (Y_N - Y_S) / (X_E - X_W)))
_x = X_W + (np.arange(WIDTH) + 0.5) * (X_E - X_W) / WIDTH
_y = Y_N - (np.arange(HEIGHT) + 0.5) * (Y_N - Y_S) / HEIGHT
T_LON = np.degrees(_x)[None, :].repeat(HEIGHT, 0)
T_LAT = np.degrees(np.arctan(np.sinh(_y)))[:, None].repeat(WIDTH, 1)


def unit_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


# ---------------------------------------------------------------- colours
# NWS-style reflectivity scale. Index 0 is transparent.
RAIN = [(10, "#04e9e7"), (15, "#019ff4"), (20, "#0300f4"), (25, "#02fd02"), (30, "#01c501"), (35, "#008e00"),
        (40, "#fdf802"), (45, "#e5bc00"), (50, "#fd9500"), (55, "#fd0000"), (60, "#d40000"), (65, "#bc0000"),
        (70, "#f800fd"), (75, "#9854c6")]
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
            dist, nn = tree.query(unit_xyz(T_LAT.ravel(), T_LON.ravel()), k=1, workers=-1)
            inside = dist < 4.0 / 6371.0
            lookup = (nn, inside)
        nn, inside = lookup
        vals = np.ma.filled(refc.values, np.nan).ravel()
        dbz = np.where(inside, vals[nn], np.nan).reshape(HEIGHT, WIDTH)
        ptype = np.zeros(dbz.shape, np.uint8)
        for name, code in (("csnow", 1), ("cfrzr", 2), ("cicep", 2)):
            if name in fields:
                v = np.ma.filled(fields[name].values, 0).ravel()[nn].reshape(HEIGHT, WIDTH)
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


def bilinear(lat_axis, lon_axis, field):
    """Sample a regular lat/lon field at every target pixel."""
    from scipy.ndimage import map_coordinates
    lon_axis = ((lon_axis + 180) % 360) - 180
    order = np.argsort(lon_axis)
    lon_axis, field = lon_axis[order], field[:, order]
    if lat_axis[0] > lat_axis[-1]:
        lat_axis, field = lat_axis[::-1], field[::-1]
    fi = np.interp(T_LAT, lat_axis, np.arange(len(lat_axis)))
    fj = np.interp(T_LON, lon_axis, np.arange(len(lon_axis)))
    return map_coordinates(field, [fi, fj], order=1, mode="nearest")


def nearest(lat_axis, lon_axis, field):
    lon_axis = ((lon_axis + 180) % 360) - 180
    order = np.argsort(lon_axis)
    lon_axis, field = lon_axis[order], field[:, order]
    if lat_axis[0] > lat_axis[-1]:
        lat_axis, field = lat_axis[::-1], field[::-1]
    i = np.clip(np.rint(np.interp(T_LAT, lat_axis, np.arange(len(lat_axis)))).astype(int), 0, len(lat_axis) - 1)
    j = np.clip(np.rint(np.interp(T_LON, lon_axis, np.arange(len(lon_axis)))).astype(int), 0, len(lon_axis) - 1)
    return field[i, j]


def build_ecmwf(outdir, frames, after):
    import pygrib
    from ecmwf.opendata import Client

    # Only the 00 and 12 UTC runs reach 7 days, so try the newest of those first.
    base = NOW.replace(minute=0, second=0, microsecond=0)
    base -= dt.timedelta(hours=base.hour % 12)
    runs = [base - dt.timedelta(hours=12 * k) for k in range(4)]
    steps = list(range(0, 145, 3)) + list(range(150, 241, 6))
    last_err, path = None, None
    for run in runs:
        need = [s for s in steps if after < run + dt.timedelta(hours=s) <= NOW + dt.timedelta(hours=HORIZON_H + 3)]
        if not need:
            continue
        prev = steps[max(0, steps.index(need[0]) - 1)]
        get = sorted(set(need + [prev]))
        for source, resol in (("aws", "0p1"), ("ecmwf", "0p1"), ("aws", "0p25"), ("ecmwf", "0p25"), ("azure", "0p25")):
            target = os.path.join(tempfile.mkdtemp(), "ec.grib2")
            try:
                client = Client(source=source, model="ifs", resol=resol)
                try:
                    client.retrieve(date=int(f"{run:%Y%m%d}"), time=run.hour, type="fc", stream="oper", step=get, param=["tp", "ptype"], target=target)
                except Exception:
                    client.retrieve(date=int(f"{run:%Y%m%d}"), time=run.hour, type="fc", stream="oper", step=get, param=["tp"], target=target)
                path = target
                log("ECMWF run", run.isoformat(), source, resol, "steps", len(get))
                break
            except Exception as e:  # not published yet on this mirror / resolution
                last_err = e
                log("ECMWF", run.isoformat(), source, resol, "failed:", str(e)[:160])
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
            rows = np.where((la >= SOUTH - 2) & (la <= NORTH + 2))[0]
            cols = np.where((lo180 >= WEST - 2) & (lo180 <= EAST + 2))[0]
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
    steps_sorted = sorted(tp)
    for a, b in zip(steps_sorted, steps_sorted[1:]):
        if b not in need:
            continue
        rate = np.clip((tp[b] - tp[a]) * 1000.0 / (b - a), 0, None)   # mm per hour
        rate_t = bilinear(la_c, lo_c, rate)
        with np.errstate(divide="ignore", invalid="ignore"):
            dbz = np.where(rate_t >= 0.05, 10 * np.log10(200.0 * np.power(rate_t, 1.6)), np.nan)   # Marshall-Palmer
        ptype = np.zeros(dbz.shape, np.uint8)
        if b in pt:
            code = nearest(la_c, lo_c, np.nan_to_num(pt[b], nan=0)).astype(int)
            for c, p in EC_PTYPE.items():
                ptype[code == c] = p
        valid = run + dt.timedelta(hours=b)
        name = f"ecmwf_{valid:%Y%m%d%H}.png"
        save_png(colourize(dbz, ptype), os.path.join(outdir, name))
        frames.append({"t": int(valid.timestamp()), "src": "ecmwf", "file": name, "span": b - a})
    log("ECMWF frames", sum(f["src"] == "ecmwf" for f in frames))
    return run


# ---------------------------------------------------------------- main
def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "_site/data"
    os.makedirs(outdir, exist_ok=True)
    frames, runs, errors = [], {}, []
    try:
        runs["hrrr"] = build_hrrr(outdir, frames).isoformat()
    except Exception as e:
        errors.append(f"HRRR: {e}")
        log("HRRR failed:", e)
    hrrr_end = max((dt.datetime.fromtimestamp(f["t"], UTC) for f in frames), default=NOW)
    try:
        runs["ecmwf"] = build_ecmwf(outdir, frames, hrrr_end).isoformat()
    except Exception as e:
        errors.append(f"ECMWF: {e}")
        log("ECMWF failed:", e)
    frames.sort(key=lambda f: f["t"])
    manifest = {"generated": int(NOW.timestamp()), "bounds": [[SOUTH, WEST], [NORTH, EAST]], "size": [WIDTH, HEIGHT],
                "runs": runs, "errors": errors, "frames": frames}
    with open(os.path.join(outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
    log("wrote", len(frames), "frames;", "errors:", errors or "none")
    if not frames:
        sys.exit(1)


if __name__ == "__main__":
    main()
