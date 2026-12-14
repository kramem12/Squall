#!/usr/bin/env python3
"""Recent lightning for Squall.

Flashes seen by the Geostationary Lightning Mappers on GOES-East (GOES-19) and GOES-West (GOES-18),
NOAA public-domain data on AWS (a new file every 20 seconds), over North America for the last hour.
Each run adds the files that arrived since the previous run and drops flashes older than an hour.

    usage: lightning.py OUT_DIR [PREVIOUS_strikes.json]

Writes OUT_DIR/strikes.json:
    {"v": 1, "t": <unix time of this file>, "lat0": .., "lon0": .., "q": 100,
     "f": [age_s, y, x,  age_s, y, x, ...],      newest first; lat = lat0 + y/q, lon = lon0 + x/q
     "last": {"G19": <start time of the newest file read>, ...}, "src": {...}}
"""
import concurrent.futures as cf
import datetime as dt
import io
import json
import os
import re
import sys
import time
from urllib.parse import quote

import h5py
import numpy as np
import requests

SATS = [("G19", "noaa-goes19"), ("G18", "noaa-goes18")]     # GOES-East, GOES-West
SPLIT = -106.0                                              # east of this from GOES-East, west of it from GOES-West
LAT0, LAT1, LON0, LON1 = 14.0, 60.0, -140.0, -50.0           # North America and nearby waters
KEEP = 3600                                                 # seconds of history kept
Q = 100                                                     # positions in 0.01-degree steps
CELL = 0.03                                                 # one flash per 0.03-degree cell per minute
MAX_FLASHES = 40000

S = requests.Session()


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc)


def start_of(key):
    """Start time (unix) from a name like OR_GLM-L2-LCFA_G19_s20263471000000_e..."""
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})\d", key)
    if not m:
        return None
    y, d, hh, mm, ss = map(int, m.groups())
    return (dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=d - 1, hours=hh, minutes=mm, seconds=ss)).timestamp()


def listing(bucket, prefix):
    keys, token = [], None
    while True:
        url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix={quote(prefix)}"
        if token:
            url += "&continuation-token=" + quote(token)
        r = S.get(url, timeout=20)
        r.raise_for_status()
        keys += re.findall(r"<Key>([^<]+)</Key>", r.text)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
        if not m:
            return keys
        token = m.group(1)


def values(f, name):
    """A NetCDF variable read with h5py, unpacked (scale/offset, unsigned, fill -> nan)."""
    v = f[name]
    raw = v[()]
    a1 = lambda k: (float(np.ravel(v.attrs[k])[0]) if k in v.attrs else None)
    uns = str(v.attrs.get("_Unsigned", b"")).lower().find("true") >= 0
    if uns and raw.dtype.kind == "i":
        raw = raw.view(raw.dtype.str.replace("i", "u"))
    out = raw.astype(np.float64)
    fill = a1("_FillValue")
    if fill is not None:
        out[raw == fill] = np.nan
    sf, ao = a1("scale_factor"), a1("add_offset")
    if sf is not None:
        out *= sf
    if ao is not None:
        out += ao
    return out


def read_file(bucket, key):
    r = S.get(f"https://{bucket}.s3.amazonaws.com/{key}", timeout=30)
    r.raise_for_status()
    with h5py.File(io.BytesIO(r.content), "r") as f:
        if "flash_lat" not in f:
            return np.zeros(0), np.zeros(0)
        return values(f, "flash_lat"), values(f, "flash_lon")


def main():
    out_dir = sys.argv[1]
    prev_path = sys.argv[2] if len(sys.argv) > 2 else None
    os.makedirs(out_dir, exist_ok=True)
    now = time.time()
    since = now - KEEP - 60

    # what the last run kept
    lat, lon, tt, last = [], [], [], {}
    if prev_path and os.path.exists(prev_path):
        try:
            p = json.load(open(prev_path))
            if p.get("v") == 1:
                f = np.asarray(p["f"], dtype=np.float64).reshape(-1, 3)
                t = p["t"] - f[:, 0]
                keep = t >= now - KEEP
                lat.append(p["lat0"] + f[keep, 1] / p["q"]); lon.append(p["lon0"] + f[keep, 2] / p["q"]); tt.append(t[keep])
                last = p.get("last", {})
                print(f"previous file: {len(f)} flashes, {int(keep.sum())} still within the hour")
        except Exception as e:                       # a broken file just means starting over
            print("previous file unreadable:", e)

    # the hour folders covering the window
    hours, t = set(), since
    while t <= now + 60:
        d = utc(t); hours.add(f"GLM-L2-LCFA/{d.year}/{d.timetuple().tm_yday:03d}/{d.hour:02d}/"); t += 600
    todo, up = {}, {}
    for sat, bucket in SATS:
        keys = []
        for h in sorted(hours):
            try:
                keys += listing(bucket, h)
            except Exception as e:
                print(f"{sat}: listing {h} failed: {e}")
        timed = [(start_of(k), k) for k in keys]
        timed = [(s, k) for s, k in timed if s is not None and s >= since]
        up[sat] = bool(timed)
        todo[sat] = sorted((s, k) for s, k in timed if s > last.get(sat, 0))
        print(f"{sat}: {len(timed)} files in the window, {len(todo[sat])} new"
              + (f" (newest {utc(max(timed)[0]):%H:%M:%S}Z)" if timed else ""))

    src = {}
    for sat, bucket in SATS:
        files = todo[sat]
        if not files:
            src[sat] = {"files": 0, "flashes": 0, "up": up[sat]}
            continue
        # each satellite covers its side of the split; if one is down, the other covers everything
        east = sat == "G19"
        other_up = up["G18" if east else "G19"]
        got, bad = 0, 0
        with cf.ThreadPoolExecutor(12) as ex:
            futs = {ex.submit(read_file, bucket, k): s for s, k in files}
            for fu in cf.as_completed(futs):
                s = futs[fu]
                try:
                    la, lo = fu.result()
                except Exception as e:
                    bad += 1
                    if bad <= 3:
                        print(f"{sat}: a file failed: {e}")
                    continue
                ok = np.isfinite(la) & np.isfinite(lo) & (la >= LAT0) & (la <= LAT1) & (lo >= LON0) & (lo <= LON1)
                if other_up:
                    ok &= (lo >= SPLIT) if east else (lo < SPLIT)
                lat.append(la[ok]); lon.append(lo[ok]); tt.append(np.full(int(ok.sum()), s + 10.0))   # mid-file time
                got += int(ok.sum())
        done = [s for s, k in files]
        last[sat] = max(done)
        src[sat] = {"files": len(files), "failed": bad, "flashes": got, "up": up[sat], "newest": int(last[sat])}
        print(f"{sat}: read {len(files) - bad} files, {got} flashes in the area")

    lat = np.concatenate(lat) if lat else np.zeros(0)
    lon = np.concatenate(lon) if lon else np.zeros(0)
    tt = np.concatenate(tt) if tt else np.zeros(0)
    keep = tt >= now - KEEP
    lat, lon, tt = lat[keep], lon[keep], tt[keep]
    # newest first; one flash per small cell per minute (the satellites' own resolution is ~8 km)
    order = np.argsort(-tt, kind="stable")
    lat, lon, tt = lat[order], lon[order], tt[order]
    key = np.stack([np.round(lat / CELL), np.round(lon / CELL), np.floor(tt / 60)], 1).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    first = np.sort(first)[:MAX_FLASHES]
    lat, lon, tt = lat[first], lon[first], tt[first]

    ref = int(now)
    f = np.stack([np.clip(np.round(ref - tt), 0, None), np.round((lat - LAT0) * Q), np.round((lon - LON0) * Q)], 1).astype(np.int64)
    out = {"v": 1, "t": ref, "made": utc(now).strftime("%Y-%m-%dT%H:%M:%SZ"), "lat0": LAT0, "lon0": LON0, "q": Q,
           "keep": KEEP, "last": {k: int(v) for k, v in last.items()}, "src": src, "n": int(len(f)),
           "credit": "NOAA GOES-East/West Geostationary Lightning Mapper", "f": f.ravel().tolist()}
    with open(os.path.join(out_dir, "strikes.json"), "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    with open(os.path.join(out_dir, "README.md"), "w") as fh:
        fh.write("# Lightning for Squall\n\nThe last hour of lightning flashes from the GOES-East and GOES-West Geostationary "
                 "Lightning Mappers (NOAA, public domain), refreshed about every 5 minutes by `.github/workflows/lightning.yml` "
                 "on the main branch (see the notes there about the `lightning-timer` wait timer). The app reads `strikes.json`; "
                 "this branch is replaced on every update.\n")
    print(f"wrote {len(f)} flashes ({os.path.getsize(os.path.join(out_dir, 'strikes.json')) // 1024} KB), "
          f"newest {int(f[0, 0]) if len(f) else '-'} s old")


if __name__ == "__main__":
    main()
