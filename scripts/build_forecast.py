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

# Regular 0.25 degree grid over North America for wind, temperature and precipitation totals.
# The app reads these numbers straight from small PNGs, so it never has to call a weather API for the map.
REG = {"west": -170.0, "south": 7.0, "dx": 0.25, "nx": 481, "ny": 261}
REG["lon"] = (REG["west"] + REG["dx"] * np.arange(REG["nx"]))[None, :].repeat(REG["ny"], 0)
REG["lat"] = (REG["south"] + REG["dx"] * (REG["ny"] - 1) - REG["dx"] * np.arange(REG["ny"]))[:, None].repeat(REG["nx"], 1)   # row 0 = north
HRRR_WX = {}                   # valid unix time -> dict(u, v, t, apcp, mask) on REG
EC_WX = {}                     # valid unix time -> dict(u, v, t, tp) on REG
SHARP = {}                     # valid unix time -> (dBZ as uint8 = 2*(dBZ+10), 0 = none; ptype) on DETAIL, for in-between frames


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


def keep(t, dbz, ptype, src):
    q = np.where(np.isfinite(dbz), np.clip(np.rint((dbz + 10) * 2), 1, 255), 0).astype(np.uint8)
    SHARP[t] = (q, ptype.astype(np.uint8), src)


FMT = "values-v2"     # value maps + motion fields (in-between frames drawn by the app)


def save_vals(dbz, ptype, path, half=False):
    """Store the radar values, not colours, so the app can colour every screen pixel smoothly at any
    zoom. For a frame named X.png this writes:
      X.webp   greyscale radar strength, code = 2*(dBZ+10) in half-dBZ steps; empty = 34 (7 dBZ, just
               under the first colour, so the app's smooth interpolation fades edges naturally). Lossless:
               lossy WebP flattens 4x4 blocks, which shows as square edges when zoomed in.
      X_t.png  precipitation type at half resolution as rain/snow/ice weights in R/G/B (255 = that type),
               so the app blends type boundaries smoothly too."""
    q = np.where(np.isfinite(dbz), np.clip(np.rint((dbz + 10) * 2), 36, 255), 34).astype(np.uint8)
    if half:      # for data coarser than the grid (ECMWF 0.1 degree): 2x2 averages, a quarter of the bytes, same detail
        h, w = q.shape[0] // 2 * 2, q.shape[1] // 2 * 2
        q = np.rint(q[:h, :w].reshape(h // 2, 2, w // 2, 2).astype(np.float32).mean((1, 3))).astype(np.uint8)
        ptype = np.asarray(ptype)[:h:2, :w:2]
    Image.fromarray(q, "L").save(path[:-4] + ".webp", lossless=True, quality=50, method=2)
    # empty pixels take the type of the nearest precipitation, so no rain-coloured fringe appears around snow
    t = np.clip(np.nan_to_num(ptype), 0, 2).astype(np.uint8)[::2, ::2]
    e = q[::2, ::2] >= 40
    if e.any() and not e.all():
        from scipy.ndimage import distance_transform_edt
        iy, ix = distance_transform_edt(~e, return_distances=False, return_indices=True)
        t = t[iy, ix]
    rgb = (np.arange(3)[None, None, :] == t[..., None]).astype(np.uint8) * 255
    Image.fromarray(rgb, "RGB").save(path[:-4] + "_t.png", optimize=True)


def value_files(name):
    """The files save_vals writes for a frame listed as name (X.png)."""
    return [name[:-4] + ".webp", name[:-4] + "_t.png"]


def entry_files(e):
    """All files behind one manifest entry: its value maps and, if any, its motion field."""
    return (value_files(e["file"]) if "file" in e else []) + ([e["flow"]] if "flow" in e else [])


def save_flow(qa, qb, path):
    """How the precipitation moves from one real frame to the next (optical flow), stored small.
    The app draws every in-between moment itself by sliding both frames part-way along this motion,
    so in-between frames no longer have to be downloaded. R/G = x/y motion in grid pixels:
    (value - 128) * scale. Returns the scale."""
    import cv2
    small = lambda q: cv2.resize(q, (q.shape[1] // 2, q.shape[0] // 2), interpolation=cv2.INTER_AREA)
    flow = cv2.calcOpticalFlowFarneback(small(qa), small(qb), None, 0.5, 4, 21, 3, 7, 1.5, 0) * 2.0
    f8 = cv2.resize(flow, (max(1, qa.shape[1] // 8), max(1, qa.shape[0] // 8)), interpolation=cv2.INTER_AREA)
    m = float(np.abs(f8).max())
    scale = 0.5 if m < 63 else 1.0 if m < 127 else 2.0
    enc = np.clip(np.rint(f8 / scale) + 128, 0, 255).astype(np.uint8)
    Image.fromarray(np.dstack([enc[..., 0], enc[..., 1], np.zeros_like(enc[..., 0])]), "RGB").save(path, optimize=True)
    return scale


def stamp_hashes(entries, outdir):
    """A short fingerprint of each entry's files, used in the app's URLs: a map that didn't change
    between builds keeps its URL, so phones reuse the copy they already downloaded."""
    import hashlib
    for e in entries:
        for key, names in (("h", value_files(e["file"]) if "file" in e else []), ("fh", [e["flow"]] if "flow" in e else [])):
            if names:
                h = hashlib.md5()
                for n in names:
                    with open(os.path.join(outdir, n), "rb") as f:
                        h.update(f.read())
                e[key] = h.hexdigest()[:10]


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


WANT = {"REFC": ":REFC:entire atmosphere:", "CSNOW": ":CSNOW:surface:", "CFRZR": ":CFRZR:surface:", "CICEP": ":CICEP:surface:",
        "UGRD": ":UGRD:10 m above ground:", "VGRD": ":VGRD:10 m above ground:", "TMP": ":TMP:2 m above ground:",
        "APCP": ":APCP:surface:0-"}   # precipitation accumulated since the run started


def hrrr_fetch(run, fxx, folder, want=None):
    """Download only the 4 GRIB messages we need, using the .idx byte offsets."""
    lines = SESSION.get(hrrr_url(run, fxx, idx=True), timeout=30).text.strip().splitlines()
    starts = [int(l.split(":")[1]) for l in lines]
    path = os.path.join(folder, f"hrrr_{fxx:02d}.grib2")
    got = []
    with open(path, "wb") as f:
        for key, pat in (want or WANT).items():
            for i, l in enumerate(lines):
                if pat in l and " ave" not in l and (key == "APCP") == ("acc" in l):
                    end = starts[i + 1] - 1 if i + 1 < len(lines) else ""
                    for attempt in range(3):
                        r = SESSION.get(hrrr_url(run, fxx), headers={"Range": f"bytes={starts[i]}-{end}"}, timeout=60)
                        if r.status_code in (200, 206):
                            f.write(r.content)
                            break
                        time.sleep(2 + attempt * 3)
                    else:
                        raise RuntimeError(f"HRRR f{fxx:02d} {key}: HTTP {r.status_code}")
                    got.append(key)
                    break
    return path, got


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
        path, keys = paths[fxx]
        grbs = pygrib.open(path)
        fields = dict(zip(keys, grbs))           # messages are in the order we wrote them
        refc = fields.get("REFC")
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
            rd, rnn = tree.query(unit_xyz(REG["lat"].ravel(), REG["lon"].ravel()), k=1, workers=-1)
            reg = (rnn, (rd < 4.0 / 6371.0).reshape(REG["ny"], REG["nx"]))
            # HRRR winds are relative to its Lambert grid: angle to rotate them to true north/east
            try:
                lov, latin = refc["LoVInDegrees"], refc["Latin1InDegrees"]
            except Exception:
                lov, latin = 262.5, 38.5
            cone = math.sin(math.radians(latin))
            ang = np.radians(cone * (((lon.ravel() - lov + 180) % 360) - 180))
            rot = (np.cos(ang), np.sin(ang))
        nn, inside = lookup
        vals = np.ma.filled(refc.values, np.nan).ravel()
        dbz = np.where(inside, vals[nn], np.nan).reshape(DETAIL["H"], DETAIL["W"])
        ptype = np.zeros(dbz.shape, np.uint8)
        for name, code in (("CSNOW", 1), ("CFRZR", 2), ("CICEP", 2)):
            if name in fields:
                v = np.ma.filled(fields[name].values, 0).ravel()[nn].reshape(DETAIL["H"], DETAIL["W"])
                ptype[v >= 0.5] = code
        valid = run + dt.timedelta(hours=fxx)
        if all(k in fields for k in ("UGRD", "VGRD", "TMP")):
            rnn, rmask = reg
            ug, vg = (np.ma.filled(fields[k].values, np.nan).ravel() for k in ("UGRD", "VGRD"))
            c, s_ = rot
            ue, ve = c * ug + s_ * vg, -s_ * ug + c * vg
            pick = lambda a: a[rnn].reshape(REG["ny"], REG["nx"]).astype(np.float32)
            HRRR_WX[int(valid.timestamp())] = {
                "u": pick(ue), "v": pick(ve), "t": pick(np.ma.filled(fields["TMP"].values, np.nan).ravel() - 273.15),
                "apcp": pick(np.ma.filled(fields["APCP"].values, 0).ravel()) if "APCP" in fields else None, "mask": rmask}
        name = f"hrrr_{valid:%Y%m%d%H}.png"
        save_vals(dbz, ptype, os.path.join(outdir, name))
        frames.append({"t": int(valid.timestamp()), "src": "hrrr", "file": name})
        keep(int(valid.timestamp()), dbz, ptype, "hrrr")
        grbs.close()
    log("HRRR frames", len(hours))
    try:
        build_hrrr_subhourly(run, outdir, frames, lookup, tmp)
    except Exception as e:                                   # optional: gaps are filled by motion estimates instead
        log("HRRR 15-minute data skipped:", e)
    return run


def build_hrrr_subhourly(run, outdir, frames, lookup, tmp):
    """Real 15-minute HRRR reflectivity (the sub-hourly product, first 18 hours).
    Precipitation type is taken from the nearest hourly frame."""
    import re
    import pygrib
    nn, inside = lookup
    have = {f["t"] for f in frames}
    jobs = []
    for fxx in range(1, 19):
        url = hrrr_url(run, fxx).replace("wrfsfcf", "wrfsubhf")
        r = SESSION.get(url + ".idx", timeout=30)
        r.raise_for_status()
        lines = [l for l in r.text.strip().splitlines() if l.count(":") >= 2]
        starts = [int(l.split(":")[1]) for l in lines]
        for i, l in enumerate(lines):
            if ":REFC:entire atmosphere:" not in l:
                continue
            m = re.search(r":(\d+) min fcst", l)
            h = re.search(r":(\d+) hour fcst", l)
            mins = int(m.group(1)) if m else int(h.group(1)) * 60 if h else None
            if mins is None:
                continue
            t = int((run + dt.timedelta(minutes=mins)).timestamp())
            if t < (NOW - dt.timedelta(minutes=40)).timestamp():
                continue
            jobs.append((t, url, starts[i], starts[i + 1] - 1 if i + 1 < len(lines) else ""))
    def fetch(job):
        t, url, a, b = job
        r = SESSION.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=60)
        r.raise_for_status()
        path = os.path.join(tmp, f"subh_{t}.grib2")
        with open(path, "wb") as f:
            f.write(r.content)
        return t, path
    with cf.ThreadPoolExecutor(8) as ex:
        got = list(ex.map(fetch, jobs))
    hourly = sorted(k for k, v in SHARP.items() if v[2] == "hrrr")
    for t, path in got:
        g = next(iter(pygrib.open(path)))
        vals = np.ma.filled(g.values, np.nan).ravel()
        dbz = np.where(inside, vals[nn], np.nan).reshape(DETAIL["H"], DETAIL["W"])
        near = min(hourly, key=lambda k: abs(k - t)) if hourly else None
        ptype = SHARP[near][1] if near else np.zeros(dbz.shape, np.uint8)
        if t in have:
            # on the hour, use the sub-hourly reflectivity too (keeping the hourly precipitation type):
            # mixing the two products made the radar pulse once an hour in the first 18 hours
            entry = next(f for f in frames if f["t"] == t and "file" in f)
            save_vals(dbz, SHARP[t][1], os.path.join(outdir, entry["file"]))
            keep(t, dbz, SHARP[t][1], "hrrr")
            continue
        name = f"hrrr_{dt.datetime.fromtimestamp(t, UTC):%Y%m%d%H%M}.png"
        save_vals(dbz, ptype, os.path.join(outdir, name))
        frames.append({"t": t, "src": "hrrr", "file": name})
        keep(t, dbz, ptype, "hrrr")
    log("HRRR 15-minute frames", len(got))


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
        if j.get("param") in ("tp", "ptype", "10u", "10v", "2t") and j.get("levtype", "sfc") == "sfc":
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
    tp, pt, sfc, crop = {}, {}, {}, None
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
        st = int(g.endStep)
        if g.shortName == "tp":
            tp[st] = v
        elif g.shortName == "ptype":
            pt[st] = v
        elif g.shortName in ("10u", "10v", "2t"):
            sfc.setdefault(st, {})[g.shortName] = v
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
            # Interpolate "how snowy / how mixed" smoothly, rather than copying the nearest
            # ECMWF cell, so rain/snow/mix edges are smooth curves instead of 9 km stair-steps.
            snow = np.isin(code, [k for k, p in EC_PTYPE.items() if p == 1]).astype(np.float32)
            mix = np.isin(code, [k for k, p in EC_PTYPE.items() if p == 2]).astype(np.float32)
            sf, mf = bilinear(la_c, lo_c, snow, G), bilinear(la_c, lo_c, mix, G)
            ptype[(sf >= 0.5) & (sf >= mf)] = 1
            ptype[(mf >= 0.5) & (mf > sf)] = 2
        return dbz, ptype

    for st in sorted(tp):
        f = sfc.get(st, {})
        if all(k in f for k in ("10u", "10v", "2t")):
            EC_WX[int((run + dt.timedelta(hours=st)).timestamp())] = {
                "u": bilinear(la_c, lo_c, f["10u"], REG), "v": bilinear(la_c, lo_c, f["10v"], REG),
                "t": bilinear(la_c, lo_c, f["2t"] - 273.15, REG), "tp": bilinear(la_c, lo_c, tp[st] * 1000.0, REG)}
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
        save_vals(dbz, ptype, os.path.join(outdir, wname))
        wide.append({"t": int(valid.timestamp()), "file": wname})
        if sharp:
            dbz, ptype = render(DETAIL, rate, code)
            name = f"ecmwf_{valid:%Y%m%d%H}.png"
            save_vals(dbz, ptype, os.path.join(outdir, name), half=True)
            frames.append({"t": int(valid.timestamp()), "src": "ecmwf", "file": name, "span": b - a})
            keep(int(valid.timestamp()), dbz, ptype, "ecmwf")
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
    if old.get("fmt") != FMT:
        return None                       # maps in an older format can't be mixed with these
    names = [n for item in keep_f + keep_w for n in entry_files(item)]
    for n in names:
        r = SESSION.get(f"{site}/data/{n}", timeout=60)
        r.raise_for_status()
        with open(os.path.join(outdir, n), "wb") as f:
            f.write(r.content)
    frames += keep_f
    wide += keep_w
    log("carried over", len(keep_f), "ECMWF frames and", len(keep_w), "wide maps from the last publish")
    return old.get("runs", {}).get("ecmwf")


# ---------------------------------------------------------------- in-between frames
PT_STEP, PT_TILE = 4, 32
NOW_PTS = {}


def save_points(outdir, folder, series):
    """Precipitation at points every PT_STEP grid pixels (about 11 km) through time, so the app can colour
    the time slider for the chosen spot without downloading whole maps. Tiles of PT_TILE x PT_TILE points;
    each tile is a greyscale PNG with one row per time and one column per point (row by row within the
    tile). Value 0 = nothing (under 10 dBZ), else 1 + type*85 + (dBZ - 10), type 0 rain, 1 snow, 2 ice/mix.
    Each point holds the strongest echo within its 4x4-pixel block (at or near the spot)."""
    os.makedirs(os.path.join(outdir, folder), exist_ok=True)
    H, W = DETAIL["H"] // PT_STEP * PT_STEP, DETAIL["W"] // PT_STEP * PT_STEP
    ny, nx = H // PT_STEP, W // PT_STEP
    cube = np.zeros((len(series), ny, nx), np.uint8)
    blocks = lambda a: a[:H, :W].reshape(ny, PT_STEP, nx, PT_STEP).transpose(0, 2, 1, 3).reshape(ny, nx, -1)
    for k, (t, q, pt) in enumerate(series):
        qb, pb = blocks(q), blocks(np.asarray(pt))
        i = qb.argmax(-1)[..., None]
        qm = np.take_along_axis(qb, i, -1)[..., 0].astype(np.int16)
        tm = np.clip(np.take_along_axis(pb, i, -1)[..., 0].astype(np.int16), 0, 2)
        dbz = np.rint(qm / 2.0 - 10).astype(np.int16)
        cube[k] = np.where(qm >= 40, 1 + tm * 85 + np.clip(dbz - 10, 0, 84), 0).astype(np.uint8)
    for ty in range(0, ny, PT_TILE):
        for tx in range(0, nx, PT_TILE):
            tile = np.zeros((len(series), PT_TILE, PT_TILE), np.uint8)
            b = cube[:, ty:ty + PT_TILE, tx:tx + PT_TILE]
            tile[:, :b.shape[1], :b.shape[2]] = b
            Image.fromarray(tile.reshape(len(series), PT_TILE * PT_TILE), "L").save(
                os.path.join(outdir, folder, f"{ty // PT_TILE}_{tx // PT_TILE}.png"), optimize=True)
    log("spot series", folder, len(series), "times")
    return {"folder": folder, "step": PT_STEP, "tile": PT_TILE, "nx": nx, "ny": ny, "times": [t for t, _, _ in series]}


def build_tweens(outdir, frames):
    """In-between moments: every 15 minutes up to 48 h, hourly after that. Only the motion between
    each pair of real frames is stored (save_flow); the app draws the in-between frames itself.
    These are listed without a file and marked "interp": the app labels them as estimates."""
    ts = sorted(SHARP)
    real = {f["t"]: f for f in frames if "file" in f}
    made = 0
    for a, b in zip(ts, ts[1:]):
        gap = b - a
        step = 900 if b - NOW.timestamp() <= 48 * 3600 else 3600
        n = int(round(gap / step)) - 1
        if a not in real or gap > 6 * 3600:
            continue
        name = real[a]["file"][:-4] + "_flow.png"
        real[a]["flow"], real[a]["fs"] = name, save_flow(SHARP[a][0], SHARP[b][0], os.path.join(outdir, name))
        for k in range(1, n + 1):
            frames.append({"t": a + int(round(k / (n + 1) * gap)), "src": SHARP[b][2], "interp": True})
            made += 1
    log("in-between moments", made)


# ---------------------------------------------------------------- 6-hour view (every 5 minutes)
def build_nowcast(outdir):
    """Frames for the app's 6-hour view from the newest hourly HRRR run: its real 15-minute
    reflectivity, plus two motion-estimated frames between each pair, so there is a frame every
    5 minutes from now to 6 hours ahead. Runs every hour (see .github/workflows/nowcast.yml)."""
    base = NOW.replace(minute=0, second=0, microsecond=0)
    errs = []
    for k in range(0, 5):                 # newest run whose files are all published; else an older one
        run = base - dt.timedelta(hours=k)
        try:
            return nowcast_from(outdir, run)
        except Exception as e:
            errs.append(f"{run:%H}Z: {e}")
            log("nowcast", run.isoformat(), "skipped:", e)
    raise RuntimeError("no usable HRRR run: " + "; ".join(errs))


def nowcast_from(outdir, run):
    import re
    import pygrib
    from scipy.spatial import cKDTree
    end_h = int((NOW - run).total_seconds() // 3600) + 7
    for url in (hrrr_url(run, end_h), hrrr_url(run, end_h).replace("wrfsfcf", "wrfsubhf")):
        if SESSION.head(url + ".idx", timeout=20).status_code != 200:
            raise RuntimeError(f"f{end_h:02d} not published yet")
    log("nowcast HRRR run", run.isoformat())
    tmp = tempfile.mkdtemp()
    # precipitation type from the hourly files, and the HRRR grid
    want = {"REFC": WANT["REFC"], "CSNOW": WANT["CSNOW"], "CFRZR": WANT["CFRZR"], "CICEP": WANT["CICEP"]}
    with cf.ThreadPoolExecutor(8) as ex:
        hourly = dict(zip(range(0, end_h + 1), ex.map(lambda f: hrrr_fetch(run, f, tmp, want), range(0, end_h + 1))))
    ptypes, nn, inside = {}, None, None
    for fxx, (path, keys) in hourly.items():
        fields = dict(zip(keys, pygrib.open(path)))
        if nn is None:
            lat, lon = fields["REFC"].latlons()
            tree = cKDTree(unit_xyz(lat.ravel(), lon.ravel()))
            dist, nn = tree.query(unit_xyz(DETAIL["lat"].ravel(), DETAIL["lon"].ravel()), k=1, workers=-1)
            inside = dist < 4.0 / 6371.0
        pt = np.zeros((DETAIL["H"], DETAIL["W"]), np.uint8)
        for name, code in (("CSNOW", 1), ("CFRZR", 2), ("CICEP", 2)):
            if name in fields:
                pt[np.ma.filled(fields[name].values, 0).ravel()[nn].reshape(pt.shape) >= 0.5] = code
        ptypes[int((run + dt.timedelta(hours=fxx)).timestamp())] = pt
    # real 15-minute reflectivity
    t_lo, t_hi = NOW.timestamp() - 900, NOW.timestamp() + 6 * 3600 + 900
    jobs = []
    for fxx in range(1, end_h + 1):
        url = hrrr_url(run, fxx).replace("wrfsfcf", "wrfsubhf")
        r = SESSION.get(url + ".idx", timeout=30)
        r.raise_for_status()
        lines = [l for l in r.text.strip().splitlines() if l.count(":") >= 2]
        starts = [int(l.split(":")[1]) for l in lines]
        for i, l in enumerate(lines):
            if ":REFC:entire atmosphere:" not in l:
                continue
            m = re.search(r":(\d+) min fcst", l)
            h = re.search(r":(\d+) hour fcst", l)
            mins = int(m.group(1)) if m else int(h.group(1)) * 60 if h else None
            if mins is None:
                continue
            t = int((run + dt.timedelta(minutes=mins)).timestamp())
            if t_lo <= t <= t_hi:
                jobs.append((t, url, starts[i], starts[i + 1] - 1 if i + 1 < len(lines) else ""))

    def fetch(job):
        t, url, a, b = job
        r = SESSION.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=60)
        r.raise_for_status()
        path = os.path.join(tmp, f"n_{t}.grib2")
        with open(path, "wb") as f:
            f.write(r.content)
        g = next(iter(pygrib.open(path)))
        vals = np.ma.filled(g.values, np.nan).ravel()
        return t, np.where(inside, vals[nn], np.nan).reshape(DETAIL["H"], DETAIL["W"])
    with cf.ThreadPoolExecutor(8) as ex:
        real = dict(ex.map(fetch, jobs))
    if len(real) < 4:
        raise RuntimeError("too little sub-hourly data")
    near_pt = lambda t: ptypes[min(ptypes, key=lambda k: abs(k - t))]
    out, ts = [], sorted(real)
    q = {}
    for t in ts:
        dbz, pt = real[t], near_pt(t)
        name = f"now_{dt.datetime.fromtimestamp(t, UTC):%Y%m%d%H%M}.png"
        save_vals(dbz, pt, os.path.join(outdir, name))
        out.append({"t": t, "file": name})
        q[t] = (np.where(np.isfinite(dbz), np.clip(np.rint((dbz + 10) * 2), 1, 255), 0).astype(np.uint8), pt)
    try:
        NOW_PTS.clear(); NOW_PTS.update(save_points(outdir, "npts", [(t, q[t][0], q[t][1]) for t in ts]))
    except Exception as e:
        log("nowcast spot series:", e)
    real = {f["t"]: f for f in out}
    for a, b in zip(ts, ts[1:]):
        n = int(round((b - a) / 300)) - 1                       # a moment every 5 minutes, drawn by the app
        if b - a > 1800:
            continue
        name = real[a]["file"][:-4] + "_flow.png"
        real[a]["flow"], real[a]["fs"] = name, save_flow(q[a][0], q[b][0], os.path.join(outdir, name))
        for k in range(1, n + 1):
            out.append({"t": a + int(round(k / (n + 1) * (b - a))), "interp": True})
    out.sort(key=lambda f: f["t"])
    log("nowcast moments", len(out), "real", len(ts))
    return run, out


# ---------------------------------------------------------------- wind / temperature / totals grids
def ec_at(t):
    """ECMWF fields at time t, linearly interpolated between its 3- or 6-hourly steps."""
    ks = sorted(EC_WX)
    if not ks or t < ks[0] - 5400 or t > ks[-1] + 5400:
        return None
    if t <= ks[0]:
        return EC_WX[ks[0]]
    if t >= ks[-1]:
        return EC_WX[ks[-1]]
    i = int(np.searchsorted(ks, t))
    a, b = ks[i - 1], ks[i]
    w = (t - a) / (b - a)
    return {k: EC_WX[a][k] * (1 - w) + EC_WX[b][k] * w for k in ("u", "v", "t", "tp")}


def enc(x, lo, hi):
    return np.clip(np.rint((np.nan_to_num(x, nan=lo) - lo) / (hi - lo) * 254) + 1, 1, 255).astype(np.uint8)


def build_grids(outdir, times):
    """One wind+temperature PNG and one precipitation-total PNG per radar frame time.
    Wind/temp PNG: R = east wind, G = north wind (-50..50 m/s), B = temperature (-60..50 C); 0,0,0 = no data.
    Totals PNG: R = rain (all precipitation as water) sqrt(mm) * 8, so 255 is about 1 m;
    G = snowfall depth sqrt(mm) * 6 (255 is about 1.8 m). Totals count from the first frame (now).
    Snow: each hour's precipitation counts as snow by the 2 m temperature (all snow at -1 C or colder,
    none at +1.5 C), at 10:1 snow-to-water, rising to 15:1 in colder air."""
    if not times:
        return []
    t0 = times[0]
    h_times = sorted(HRRR_WX)
    h_end = h_times[-1] if h_times else None
    h_base = HRRR_WX.get(h_times[0], {}).get("apcp") if h_times else None
    e0 = ec_at(t0)
    out = []
    prev, snow = None, np.zeros((REG["ny"], REG["nx"]), np.float32)
    for t in sorted(times):
        e, h = ec_at(t), HRRR_WX.get(t)
        if e is None and h is None:
            continue
        shape = (REG["ny"], REG["nx"])
        u = e["u"].copy() if e else np.full(shape, np.nan, np.float32)
        v = e["v"].copy() if e else np.full(shape, np.nan, np.float32)
        tc = e["t"].copy() if e else np.full(shape, np.nan, np.float32)
        acc = (e["tp"] - e0["tp"]) if (e and e0) else np.zeros(shape, np.float32)
        if h is not None:
            m = h["mask"]
            u[m], v[m], tc[m] = h["u"][m], h["v"][m], h["t"][m]
            if h["apcp"] is not None and h_base is not None:
                acc[m] = (h["apcp"] - h_base)[m]
        elif h_end is not None and t > h_end and HRRR_WX[h_end]["apcp"] is not None and h_base is not None and e and ec_at(h_end):
            # past the end of HRRR: HRRR's total so far, then ECMWF's increase from there
            m = HRRR_WX[h_end]["mask"]
            acc[m] = ((HRRR_WX[h_end]["apcp"] - h_base) + (e["tp"] - ec_at(h_end)["tp"]))[m]
        acc = np.nan_to_num(acc)
        if prev is not None:
            tm = np.nan_to_num((tc + prev[1]) / 2, nan=10.0)
            frac = np.clip((1.5 - tm) / 2.5, 0, 1)
            slr = 10 + np.clip(-tm - 2, 0, 10) * 0.5
            snow = snow + np.clip(acc - prev[0], 0, None) * frac * slr
        prev = (acc, tc)
        nodata = ~np.isfinite(u) | ~np.isfinite(v) | ~np.isfinite(tc)
        rgb = np.stack([enc(u, -50, 50), enc(v, -50, 50), enc(tc, -60, 50)], -1)
        rgb[nodata] = 0
        stamp = dt.datetime.fromtimestamp(t, UTC).strftime("%Y%m%d%H")
        Image.fromarray(rgb, "RGB").save(os.path.join(outdir, f"wx_{stamp}.png"), optimize=True)
        a = np.clip(np.rint(np.sqrt(np.clip(acc, 0, None)) * 8), 0, 255).astype(np.uint8)
        sn = np.clip(np.rint(np.sqrt(np.clip(snow, 0, None)) * 6), 0, 255).astype(np.uint8)
        Image.fromarray(np.stack([a, sn, np.zeros_like(a)], -1), "RGB").save(os.path.join(outdir, f"acc_{stamp}.png"), optimize=True)
        out.append({"t": t, "wind": f"wx_{stamp}.png", "acc": f"acc_{stamp}.png"})
    log("grids", len(out))
    return out


# ---------------------------------------------------------------- main
def fetch_extras(outdir):
    """Small files the app can't fetch itself (no CORS on those servers):
    n0q_palette.json  IEM's radar colour table (index k = k*0.5 - 32.5 dBZ), so the app can turn live
                      radar tiles back into dBZ and draw them in Squall's own colours
    fronts_srp.txt    WPC's coded short-range front forecast, every 6-12 h out to ~2.5 days"""
    import struct
    for back in (15, 20, 30, 45, 60, 90):
        t = NOW - dt.timedelta(minutes=back)
        t = t.replace(minute=t.minute // 5 * 5, second=0, microsecond=0)
        url = f"https://mesonet.agron.iastate.edu/archive/data/{t:%Y/%m/%d}/GIS/uscomp/n0q_{t:%Y%m%d%H%M}.png"
        try:
            r = SESSION.get(url, headers={"Range": "bytes=0-65535"}, timeout=40)
            if r.status_code not in (200, 206):
                continue
            b, i = r.content, 8
            while i + 8 <= len(b):
                n, kind = struct.unpack(">I4s", b[i:i + 8])
                if kind == b"PLTE":
                    pal = b[i + 8:i + 8 + n]
                    rgb = [list(pal[k:k + 3]) for k in range(0, len(pal) - 2, 3)]
                    with open(os.path.join(outdir, "n0q_palette.json"), "w") as f:
                        json.dump({"source": url, "rgb": rgb}, f, separators=(",", ":"))
                    log("radar palette", len(rgb), "colours from", url)
                    break
                i += 12 + n
            else:
                continue
            break
        except Exception as e:
            log("palette:", e)
    try:
        r = SESSION.get("https://www.wpc.ncep.noaa.gov/basicwx/coded_srp.txt", timeout=30)
        r.raise_for_status()
        with open(os.path.join(outdir, "fronts_srp.txt"), "w") as f:
            f.write(r.text)
        log("fronts bulletin", len(r.text), "bytes")
    except Exception as e:
        log("fronts bulletin:", e)


def nowcast_only(outdir):
    try:
        fetch_extras(outdir)
    except Exception as e:
        log("extras:", e)
    path = os.path.join(outdir, "manifest.json")
    manifest = json.load(open(path))
    run, frames = build_nowcast(outdir)
    manifest["now"] = frames
    manifest.setdefault("runs", {})["now"] = run.isoformat()
    manifest["nowGenerated"] = int(NOW.timestamp())
    manifest["nowFmt"] = FMT
    stamp_hashes(frames, outdir)
    if NOW_PTS:
        manifest["nowPts"] = dict(NOW_PTS)
    with open(path, "w") as f:
        json.dump(manifest, f, separators=(",", ":"))


def main():
    if len(sys.argv) > 2 and sys.argv[2] == "--nowcast":
        return nowcast_only(sys.argv[1])
    outdir = sys.argv[1] if len(sys.argv) > 1 else "_site/data"
    os.makedirs(outdir, exist_ok=True)
    try:
        fetch_extras(outdir)
    except Exception as e:
        log("extras:", e)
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
    try:
        now_run, now_frames = build_nowcast(outdir)
        runs["now"] = now_run.isoformat()
    except Exception as e:
        now_frames = []
        errors.append(f"6-hour view: {e}")
        log("nowcast failed:", e)
    try:
        build_tweens(outdir, frames)
    except Exception as e:
        errors.append(f"in-between frames: {e}")
        log("in-between frames failed:", e)
    frames.sort(key=lambda f: f["t"])
    wide.sort(key=lambda f: f["t"])
    try:
        wx = build_grids(outdir, [f["t"] for f in frames if not f.get("interp") and f["t"] % 3600 == 0])
    except Exception as e:
        wx = []
        errors.append(f"grids: {e}")
        log("grids failed:", e)
    pts = None
    try:
        pts = save_points(outdir, "pts", [(t, SHARP[t][0], SHARP[t][1]) for t in sorted(SHARP)]) if SHARP else None
    except Exception as e:
        errors.append(f"spot series: {e}")
        log("spot series failed:", e)
    for group in (frames, wide, now_frames):
        try:
            stamp_hashes(group, outdir)
        except Exception as e:
            errors.append(f"fingerprints: {e}")
    manifest = {"generated": int(NOW.timestamp()), "bounds": DETAIL["bounds"], "size": [DETAIL["W"], DETAIL["H"]],
                "wideBounds": WIDE["bounds"], "wideSize": [WIDE["W"], WIDE["H"]],
                "runs": runs, "errors": errors, "frames": frames, "wide": wide,
                "grid": {k: REG[k] for k in ("west", "south", "dx", "nx", "ny")}, "wx": wx, "now": now_frames,
                "fmt": FMT, "nowFmt": FMT, "accSnow": True, "pts": pts, "nowPts": dict(NOW_PTS) or None}
    with open(os.path.join(outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, separators=(",", ":"))
    log("wrote", len(frames), "frames;", "errors:", errors or "none")
    if not frames:
        sys.exit(1)


if __name__ == "__main__":
    main()
