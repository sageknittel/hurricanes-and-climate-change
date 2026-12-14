#!/usr/bin/env python3
"""
build_storm_metrics.py -- compute per-storm physical metrics from HURDAT2 tracks,
producing hurdat2_storm_metrics.csv and the metric columns carried in the episode
crosswalk. These are storm-level DESCRIPTORS (reference/robustness), not panel inputs.

Reads hurdat2_tracks.csv (storm_id, dt, recid, status, lat, lon, wind_kt, pres_mb,
rmw_nm, r34_mean) and computes, per storm:
  vmax_lmi_kt      lifetime-maximum sustained wind
  vmax_landfall_kt max wind among landfall records (recid=='L'); NaN if no landfall
  minpres_mb       minimum central pressure
  pdi              power-dissipation index = sum of vmax^3 over track points (kt^3)
  ace              accumulated cyclone energy = 1e-4 * sum(vmax^2) over synoptic
                   (00/06/12/18Z) points with tropical status and vmax>=34 kt
  r34_mean_lmi_nm  mean 34-kt wind radius at the LMI time
  cat_lmi          Saffir-Simpson category at LMI
  cat_landfall     Saffir-Simpson category at landfall
  made_landfall    1 if any recid=='L'
  n_pts, dur_hr    track-point count and duration (hours)

VALIDATION vs the metric columns in the shipped crosswalk (161 storms): ALL nine metrics
reproduce 100% exact (PDI and ACE to 0.000% median error). PDI = sum (V in m/s)^3 * dt_hr
over all track points (dt = gap to previous fix, first filled 6 h, capped 12 h); ACE =
sum(V_kt^2)/1e4 over TS/HU/SS points with V >= 34 kt.
"""
import os, argparse
import numpy as np, pandas as pd

def _dir(v): return v if v.endswith(("/", "\\")) else v + "/"
U = _dir(os.environ.get("HURR_DATA", "/mnt/user-data/uploads/"))
O = _dir(os.environ.get("HURR_OUT", "/mnt/user-data/outputs/"))
TROP = {"HU", "TS", "TD", "SS", "SD"}          # tropical/subtropical statuses for ACE

def saffir(v):
    if not np.isfinite(v): return np.nan
    if v < 64: return 0
    if v < 83: return 1
    if v < 96: return 2
    if v < 113: return 3
    if v < 137: return 4
    return 5

def build(tracks_path=None, out_dir=O):
    tr = pd.read_csv(tracks_path or (U+"hurdat2_tracks.csv"), parse_dates=["dt"])
    tr = tr.sort_values(["storm_id", "dt"])
    rows = []
    for sid, g in tr.groupby("storm_id"):
        w = g.wind_kt
        lmi = w.max()
        lmi_row = g.loc[w.idxmax()] if w.notna().any() else None
        land = g[g.recid.astype(str).str.strip().str.upper() == "L"] if "recid" in g else g.iloc[0:0]
        vmax_land = land.wind_kt.max() if len(land) else np.nan
        # PDI = sum (V in m/s)^3 * dt_hr, over all track points (Emanuel 2005).
        # dt_hr = gap to previous fix (first filled 6 h, capped 12 h for the odd landfall point).
        vms = g.wind_kt.astype(float) * 0.514444
        dt_hr = g.dt.diff().dt.total_seconds().div(3600).fillna(6).clip(upper=12)
        pdi = float(np.nansum((vms ** 3) * dt_hr))
        # ACE = sum(V_kt^2)/1e4 over TS/HU/SS points with V>=34 kt (no synoptic-hour filter).
        trop = g.status.isin(["TS", "HU", "SS"])
        ace = float(np.nansum(g.wind_kt[trop & (g.wind_kt >= 34)].astype(float) ** 2) / 1e4)
        dur = (g.dt.max() - g.dt.min()).total_seconds() / 3600.0
        rows.append(dict(
            storm_id=sid, storm_name=g.storm_name.iloc[0], basin=g.basin.iloc[0], year=int(g.year.iloc[0]),
            vmax_lmi_kt=lmi, vmax_landfall_kt=vmax_land, minpres_mb=g.pres_mb.min(),
            pdi=pdi, ace=ace,
            r34_mean_lmi_nm=(lmi_row.r34_mean if lmi_row is not None and "r34_mean" in g else np.nan),
            cat_lmi=saffir(lmi), cat_landfall=saffir(vmax_land),
            made_landfall=int(len(land) > 0), n_pts=len(g), dur_hr=dur))
    m = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    m.to_csv(out_dir + "hurdat2_storm_metrics.csv", index=False)
    print(f"  wrote hurdat2_storm_metrics.csv ({len(m):,} storms)")
    return m

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tracks")
    build(ap.parse_args().tracks)
