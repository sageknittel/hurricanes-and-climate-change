#!/usr/bin/env python3
"""
wind_densification_convergence.py -- decide the canonical track densification.

The baseline wind elasticity beta_V at (Rmax=50, alpha=0.6) depends slightly on HOW the
6-hourly best track is densified before nearest approach is located. Two schemes are in
the current package:
    * distance-uniform ("chordal"): a point every STEP_KM along track   -> Methods/Table 7 (3.37)
    * time-uniform ("temporal"):    a point every STEP_MIN minutes       -> heatmap/results.json (3.32)
Both approximate the same continuous nearest-approach distance. This script refines each
scheme and prints beta_V, so you can see whether the estimate is CONVERGED and pick one
construction to use everywhere (panel, windgrid/heatmap, Table 7, Methods).

Run with the raw tracks present:
    HURR_DATA=./data HURR_OUT=./data python code/wind_densification_convergence.py

Reads:  county_storm_panel__3_.csv (or county_storm_panel.csv), hurdat2_tracks.csv
Writes: nothing (prints a table). Purely diagnostic.
"""
import os, numpy as np, pandas as pd, pyfixest as pf, warnings; warnings.filterwarnings("ignore")

def _dir(v): return v if v.endswith(("/", "\\")) else v + "/"
U = _dir(os.environ.get("HURR_DATA", "/mnt/user-data/uploads/"))
O = _dir(os.environ.get("HURR_OUT",  "/mnt/user-data/uploads/"))
RMAX, ALPHA = 50.0, 0.6

def hav(lat1, lon1, lat2, lon2):
    R = 6371.0; p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1); dl = np.radians(lon2 - lon1)
    h = np.sin(dphi/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*R*np.arcsin(np.sqrt(h))

def densify_chordal(g, step_km):
    lat, lon, w = g.lat.values, g.lon.values, g.wind_kt.values; LAT, LON, W = [], [], []
    for i in range(len(g)-1):
        d = hav(lat[i], lon[i], lat[i+1], lon[i+1]); n = max(int(d//step_km), 1)
        t = np.linspace(0, 1, n, endpoint=False)
        LAT.append(lat[i]+t*(lat[i+1]-lat[i])); LON.append(lon[i]+t*(lon[i+1]-lon[i]))
        w0 = w[i] if not np.isnan(w[i]) else 0; w1 = w[i+1] if not np.isnan(w[i+1]) else w0
        W.append(w0 + t*(w1-w0))
    if LAT: return np.concatenate(LAT), np.concatenate(LON), np.concatenate(W)
    return lat, lon, np.nan_to_num(w)

def densify_temporal(g, step_min):
    h = (g.dt - g.dt.min()).dt.total_seconds().values/3600.0
    H = np.arange(0, h[-1] + 1e-9, step_min/60.0)
    return np.interp(H, h, g.lat.values), np.interp(H, h, g.lon.values), np.interp(H, h, g.wind_kt.values)

def load():
    for name in ("county_storm_panel__3_.csv", "county_storm_panel.csv"):
        p = U + name
        if os.path.exists(p): panel = pd.read_csv(p); break
    else:
        p = U + "county_storm_panel_v2.csv"; panel = pd.read_csv(p)
    cells = panel.dropna(subset=["clat", "clon", "vlocal", "peak_precip"]).copy().reset_index(drop=True)
    cells["lnr"] = np.log(cells.peak_precip)
    tr = pd.read_csv(U + "hurdat2_tracks.csv", parse_dates=["dt"]).sort_values(["storm_id", "dt"])
    tr = tr[tr.storm_id.isin(cells.storm_id.unique())]
    return cells, tr

def beta_for(cells, dense):
    n = len(cells); r = np.full(n, np.nan); vc = np.full(n, np.nan)
    cl, co, sd = cells.clat.values, cells.clon.values, cells.storm_id.values
    for i in range(n):
        if sd[i] not in dense: continue
        LAT, LON, W = dense[sd[i]]; d = hav(cl[i], co[i], LAT, LON); j = int(np.argmin(d))
        r[i] = d[j]; vc[i] = W[j]
    c = cells.assign(r_km=r, Vc=vc).dropna(subset=["r_km", "Vc"])
    v = np.where(c.r_km.values <= RMAX, c.Vc.values, c.Vc.values*(RMAX/np.maximum(c.r_km.values, 1e-6))**ALPHA)
    m = pf.fepois("prop ~ lnv + lnr | fips", data=c.assign(lnv=np.log(np.maximum(v, 0.1))),
                  vcov={"CRV1": "storm_id"})
    return float(m.coef()["lnv"]), float(m.se()["lnv"]), int(m._N)

def main():
    cells, tr = load()
    groups = {sid: g for sid, g in tr.groupby("storm_id")}
    print(f"{'scheme':<26}{'beta_V':>8}{'SE':>7}{'N':>7}")
    print("-"*48)
    for step in (40, 20, 10, 5, 2):
        dense = {sid: densify_chordal(g, step) for sid, g in groups.items()}
        b, se, N = beta_for(cells, dense); print(f"chordal {step:>2} km{'':<12}{b:>8.3f}{se:>7.2f}{N:>7}")
    for step in (360, 180, 60, 30, 15):
        dense = {sid: densify_temporal(g, step) for sid, g in groups.items()}
        b, se, N = beta_for(cells, dense); print(f"temporal {step:>3} min{'':<10}{b:>8.3f}{se:>7.2f}{N:>7}")
    print("\nRead the CHORDAL column top-to-bottom: if beta_V stabilizes as the step shrinks,")
    print("that limit is the converged baseline. Use that scheme + step everywhere.")

if __name__ == "__main__":
    main()
