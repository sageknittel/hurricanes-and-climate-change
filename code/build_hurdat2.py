#!/usr/bin/env python3
"""
build_hurdat2.py -- parse the raw NOAA/NHC HURDAT2 best-track files into the two
derived CSVs the pipeline consumes:

    hurdat2_tracks.csv          one row per 6-hourly (and special) track fix
    hurdat2_storm_metrics.csv   one row per storm

RAW INPUTS (public, place in $HURR_DATA; see DATA.md):
    hurdat2-atlantic.txt        https://www.nhc.noaa.gov/data/hurdat/  (Atlantic)
    hurdat2-nepac.txt           https://www.nhc.noaa.gov/data/hurdat/  (NE/NC Pacific)

HURDAT2 FORMAT (fixed spec, documented by NHC):
  * Header line:  AL092021,                IDA,     40,
        field 0 = storm_id (basin[2] + number[2] + year[4], e.g. AL092021)
        field 1 = name (UNNAMED if none)
        field 2 = number of data lines that follow
  * Data line:  20210829, 1655, L, HU, 29.1N,  90.2W,  130,  931, ...
        f0 = YYYYMMDD   f1 = HHMM   f2 = record identifier (L=landfall, ''=none)
        f3 = status (HU/TS/TD/EX/SS/SD/LO/WV/DB...)
        f4 = lat "NN.NN"  N/S   f5 = lon "NNN.NN" E/W
        f6 = max sustained wind (kt, -99 = missing)
        f7 = min central pressure (mb, -999 = missing)
        f8..  = wind-radii quadrants (34/50/64 kt), -999 = missing

Downstream schema contract (do not drop these columns):
  tracks  : storm_id, storm_name, basin, year, dt, lat, lon, wind_kt, pres_mb
  metrics : storm_id, storm_name, basin, year, lmi_kt   (lmi = lifetime-max intensity)

The remnant matcher and the wind-field grid only require
(storm_id, storm_name, year) and (storm_id, dt, lat, lon, wind_kt); the extra
columns are carried for downstream figures and future work.
"""
import os, sys, glob
import pandas as pd, numpy as np

def _dir(v): return v if v.endswith(("/", "\\")) else v + "/"
U = _dir(os.environ.get("HURR_DATA", "/mnt/user-data/uploads/"))
O = _dir(os.environ.get("HURR_OUT",  "/mnt/user-data/outputs/"))

def _coord(tok):
    """'29.1N' -> 29.1 ; '90.2W' -> -90.2"""
    tok = tok.strip()
    if not tok:
        return np.nan
    val = float(tok[:-1]); hemi = tok[-1].upper()
    return -val if hemi in ("S", "W") else val

def parse_hurdat2_file(path):
    """Yield (header_dict, [data_rows]) parsing one HURDAT2 text file."""
    tracks, storms = [], []
    with open(path) as fh:
        lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
    i = 0
    while i < len(lines):
        h = [c.strip() for c in lines[i].split(",")]
        storm_id, name, ndata = h[0], h[1], int(h[2])
        basin, year = storm_id[:2], int(storm_id[4:8])
        lmi = np.nan
        for j in range(1, ndata + 1):
            d = [c.strip() for c in lines[i + j].split(",")]
            ymd, hhmm = d[0], d[1].zfill(4)
            dt = pd.to_datetime(ymd + hhmm, format="%Y%m%d%H%M", errors="coerce")
            wind = float(d[6]) if d[6] not in ("", "-99", "-999") else np.nan
            pres = float(d[7]) if d[7] not in ("", "-999") else np.nan
            if np.isfinite(wind):
                lmi = wind if not np.isfinite(lmi) else max(lmi, wind)
            tracks.append(dict(storm_id=storm_id, storm_name=name, basin=basin, year=year,
                               dt=dt, status=d[3], lat=_coord(d[4]), lon=_coord(d[5]),
                               wind_kt=wind, pres_mb=pres))
        storms.append(dict(storm_id=storm_id, storm_name=name, basin=basin, year=year, lmi_kt=lmi))
        i += ndata + 1
    return tracks, storms

def build(data_dir=U, out_dir=O):
    files = sorted(glob.glob(os.path.join(data_dir, "hurdat2*.txt")))
    if not files:
        raise FileNotFoundError(
            f"No hurdat2*.txt in {data_dir}. Download the Atlantic and NE-Pacific "
            "best-track files from https://www.nhc.noaa.gov/data/hurdat/ (see DATA.md).")
    all_tracks, all_storms = [], []
    for f in files:
        t, s = parse_hurdat2_file(f)
        all_tracks += t; all_storms += s
        print(f"  parsed {os.path.basename(f)}: {len(s)} storms, {len(t)} fixes")
    tr = pd.DataFrame(all_tracks); me = pd.DataFrame(all_storms)
    os.makedirs(out_dir, exist_ok=True)
    tr.to_csv(os.path.join(out_dir, "hurdat2_tracks.csv"), index=False)
    me.to_csv(os.path.join(out_dir, "hurdat2_storm_metrics.csv"), index=False)
    print(f"  wrote hurdat2_tracks.csv ({len(tr)} rows) and hurdat2_storm_metrics.csv ({len(me)} rows)")
    return tr, me

# ---------------------------------------------------------------- self-test
def _selftest():
    """Validate the parser on a documented-format sample (no raw download needed)."""
    sample = (
        "AL092021,                IDA,     3,\n"
        "20210829, 1200, , HU, 28.2N,  90.0W, 125,  935,\n"
        "20210829, 1655, L, HU, 29.1N,  90.2W, 130,  931,\n"
        "20210830, 0000, , TS, 30.8N,  90.7W,  55,  975,\n"
        "AL182012,            SANDY,     2,\n"
        "20121029, 1200, , HU, 38.0N,  74.2W,  80,  945,\n"
        "20121030, 0000, , EX, 39.9N,  75.4W,  65,  960,\n"
    )
    p = "/tmp/_hurdat2_sample.txt"; open(p, "w").write(sample)
    tr, st = parse_hurdat2_file(p)
    assert len(tr) == 5 and len(st) == 2, (len(tr), len(st))
    ida = [r for r in tr if r["storm_id"] == "AL092021"]
    assert ida[1]["lat"] == 29.1 and ida[1]["lon"] == -90.2, ida[1]      # W -> negative
    assert ida[1]["wind_kt"] == 130 and ida[1]["status"] == "HU"
    assert {s["storm_id"]: s["lmi_kt"] for s in st}["AL092021"] == 130    # lifetime max
    assert {s["storm_id"]: s["storm_name"] for s in st}["AL182012"] == "SANDY"
    print("  self-test OK: coords, wind, status, LMI, name all parse correctly")

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        build()
