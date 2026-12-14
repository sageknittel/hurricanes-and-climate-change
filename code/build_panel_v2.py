#!/usr/bin/env python3
"""
build_panel_v2.py -- county x storm estimation panel from event_county.csv (build_extract.py),
the HURDAT2 tracks, and the area-weighted ERA5 county-day weather.

Cells: one row per (storm_id, fips) with at least one TC-core record (Hurricane (Typhoon),
Tropical Storm, Tropical Depression, and Marine variants) in a matched episode
(episode_hurdat2_crosswalk.csv), conterminous U.S. + DC; territories/marine excluded upstream.

Outcomes (apportioned zone records are fractional):
  prop            wind-attributed property damage, 2025 USD  (TC-core records)
  sec_prop        surge/coastal-flood/flood/flash-flood/tornado damage in the SAME episode
  total_prop      prop + sec_prop
  deaths, injuries          direct deaths/injuries on TC-core records (sum over EVENTS, no day rows)
  deaths_water, injuries_water   direct deaths/injuries on the episode's surge/flood records
  deaths_all, injuries_all       both

Hazards:
  vlocal, lnv     best-track wind at nearest approach, modified-Rankine decay (Rmax=50 km, alpha=0.6),
                  10 km chordal densification, population-weighted county centroids (CenPop2010)
  peak_precip_ev, lnr_ev        max ERA5 daily precip over the union of the county's TC-core event
                                dates (the legacy "event window")
  peak_precip_tr{300,500,750}   max ERA5 daily precip over days the storm centre is within R km of
                                the county centroid, always including the nearest-approach day +-1,
                                plus one trailing day (the "track window"; defined for every cell)
  temp_tr500, temp_ev           mean ERA5 daily-mean temperature over the same windows
Default lnr = log(peak_precip_tr500).
"""
import os, numpy as np, pandas as pd

def _dir(v): return v if v.endswith(("/", "\\")) else v + "/"
U = _dir(os.environ.get("HURR_DATA", "./data/")); O = _dir(os.environ.get("HURR_OUT", "./data/"))
def _in(n):
    import os as __os
    return O + n if __os.path.exists(O + n) else U + n   # derived file: prefer the one this run built

RMAX, ALPHA, STEP = 50.0, 0.6, 10.0
TROP = {"Hurricane (Typhoon)", "Tropical Storm", "Tropical Depression", "Marine Hurricane/Typhoon", "Marine Tropical Storm", "Marine Tropical Depression"}
WATER = {"Storm Surge/Tide", "Coastal Flood", "Flood", "Flash Flood", "Tornado"}
TERR = {60, 66, 69, 72, 78, 96, 97, 98, 99}; PACIFIC = {2, 15}
RADII = (300, 500, 750)

def hav(a, b, c, d):
    R = 6371.0; p1, p2 = np.radians(a), np.radians(c); dp = np.radians(c - a); dl = np.radians(d - b)
    return 2 * R * np.arcsin(np.sqrt(np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))

def densify(g, step=STEP):
    la, lo, w = g.lat.values, g.lon.values, g.wind_kt.values; LA, LO, W = [], [], []
    for i in range(len(g) - 1):
        dd = hav(la[i], lo[i], la[i + 1], lo[i + 1]); n = max(int(dd // step), 1); t = np.linspace(0, 1, n, endpoint=False)
        LA.append(la[i] + t * (la[i + 1] - la[i])); LO.append(lo[i] + t * (lo[i + 1] - lo[i]))
        w0 = w[i] if not np.isnan(w[i]) else 0; w1 = w[i + 1] if not np.isnan(w[i + 1]) else w0; W.append(w0 + t * (w1 - w0))
    return (np.concatenate(LA), np.concatenate(LO), np.concatenate(W)) if LA else (la, lo, np.nan_to_num(w))

def build(era5_path=None, out_dir=O):
    era5_path = era5_path or _in("era5_county_daily_areaweighted_1996_2026.parquet")
    ec = pd.read_csv(_in("event_county.csv"), low_memory=False, parse_dates=["begin_date", "end_date"])
    xw = pd.read_csv(U + "episode_hurdat2_crosswalk.csv", usecols=["EPISODE_ID", "storm_id"]).dropna(subset=["storm_id"])
    ep2sid = dict(zip(xw.EPISODE_ID.astype(int), xw.storm_id))
    ec = ec[ec.episode_id.notna()].copy(); ec["storm_id"] = ec.episode_id.astype(int).map(ep2sid)
    ec = ec[ec.storm_id.notna() & ~ec.is_territory & ~(ec.fips // 1000).isin(TERR | PACIFIC)]
    ec = ec[ec.storm_id.str.startswith("AL")]                         # Atlantic basin
    core = ec[ec.event_type.isin(TROP)]; water = ec[ec.event_type.isin(WATER)]
    g = core.groupby(["storm_id", "fips"])
    panel = g.agg(prop=("damage_property_2025usd", "sum"), deaths=("deaths_direct", "sum"), injuries=("injuries_direct", "sum"),
                  ev_begin=("begin_date", "min"), ev_end=("end_date", "max"), n_events=("event_id", "nunique")).reset_index()
    # event-window day lists (union of the county's TC-core event date ranges)
    spans = core.groupby(["storm_id", "fips"]).apply(lambda d: sorted({x for b, e in zip(d.begin_date, d.end_date) for x in pd.date_range(b, e)})).rename("ev_days").reset_index()
    panel = panel.merge(spans, on=["storm_id", "fips"], how="left")
    w = water.groupby(["storm_id", "fips"]).agg(sec_prop=("damage_property_2025usd", "sum"), deaths_water=("deaths_direct", "sum"),
                                                injuries_water=("injuries_direct", "sum")).reset_index()
    panel = panel.merge(w, on=["storm_id", "fips"], how="outer")
    for c in ["prop", "deaths", "injuries", "sec_prop", "deaths_water", "injuries_water"]: panel[c] = panel[c].fillna(0.0)
    panel["has_wind_record"] = panel.n_events.fillna(0) > 0
    panel["total_prop"] = panel.prop + panel.sec_prop; panel["deaths_all"] = panel.deaths + panel.deaths_water; panel["injuries_all"] = panel.injuries + panel.injuries_water
    panel["fips"] = panel.fips.astype(int)
    # centroids
    cen = pd.read_csv(U + "CenPop2010_Mean_CO.txt", encoding="latin-1"); cen["fips"] = cen.STATEFP.astype(int) * 1000 + cen.COUNTYFP.astype(int)
    cen = cen.rename(columns={"LATITUDE": "clat", "LONGITUDE": "clon"})[["fips", "clat", "clon"]]
    panel = panel.merge(cen, on="fips", how="inner")
    # tracks
    tr = pd.read_csv(U + "hurdat2_tracks.csv", parse_dates=["dt"]).sort_values(["storm_id", "dt"]); tr = tr[tr.storm_id.isin(panel.storm_id.unique())]
    dens = {s: densify(gg.drop_duplicates("dt")) for s, gg in tr.groupby("storm_id")}
    fixes = {s: (gg.lat.values, gg.lon.values, gg.dt.dt.normalize().values) for s, gg in tr.groupby("storm_id")}
    cl, co, sd = panel.clat.values, panel.clon.values, panel.storm_id.values
    r = np.full(len(panel), np.nan); vc = np.full(len(panel), np.nan); win = {R: [None] * len(panel) for R in RADII}
    for i in range(len(panel)):
        if sd[i] not in dens: continue
        LA, LO, W = dens[sd[i]]; d = hav(cl[i], co[i], LA, LO); j = int(np.argmin(d)); r[i] = d[j]; vc[i] = W[j]
        fla, flo, fdt = fixes[sd[i]]; dd = hav(cl[i], co[i], fla, flo)
        near = fdt[int(np.argmin(dd))]                                  # day of nearest approach (always defined)
        core_days = np.array([near - np.timedelta64(1, "D"), near, near + np.timedelta64(1, "D")])
        for R in RADII:
            days = np.unique(np.concatenate([fdt[dd <= R], core_days]))
            days = np.concatenate([days, [days.max() + np.timedelta64(1, "D")]])   # one trailing day for rain lag
            win[R][i] = days
    v = np.where(r <= RMAX, vc, vc * (RMAX / np.maximum(r, 1e-6)) ** ALPHA); panel["vlocal"] = np.maximum(v, 0.1); panel["lnv"] = np.log(panel.vlocal)
    panel["r_km"] = r
    # ERA5 county-day lookups
    import pyarrow.parquet as pq
    e5 = pq.read_table(era5_path, columns=["day", "fips", "precip_mm", "temp_mean_c"], filters=[("fips", "in", sorted(panel.fips.unique().tolist()))]).to_pandas()
    e5["day"] = pd.to_datetime(e5.day.astype(str), format="%Y%m%d")
    P = {f: d.set_index("day") for f, d in e5.groupby("fips")}
    def stats(f, days):
        if days is None or isinstance(days, float) or len(days) == 0 or f not in P: return np.nan, np.nan, 0
        s = P[f].reindex(pd.DatetimeIndex(days)).dropna()
        return (s.precip_mm.max(), s.temp_mean_c.mean(), len(s)) if len(s) else (np.nan, np.nan, 0)
    ev_p, ev_t, ev_n = zip(*[stats(f, d) for f, d in zip(panel.fips, panel.ev_days)])
    panel["peak_precip_ev"] = ev_p; panel["temp_ev"] = ev_t; panel["n_days_ev"] = ev_n
    for R in RADII:
        p_, t_, n_ = zip(*[stats(f, d) for f, d in zip(panel.fips, win[R])])
        panel[f"peak_precip_tr{R}"] = p_; panel[f"temp_tr{R}"] = t_; panel[f"n_days_tr{R}"] = n_
    panel["peak_precip"] = panel.peak_precip_tr500; panel["temp"] = panel.temp_tr500
    panel["lnr"] = np.log(panel.peak_precip.where(panel.peak_precip > 0)); panel["lnr_ev"] = np.log(panel.peak_precip_ev.where(panel.peak_precip_ev > 0))
    for R in RADII: panel[f"lnr_tr{R}"] = np.log(panel[f"peak_precip_tr{R}"].where(panel[f"peak_precip_tr{R}"] > 0))
    panel["casualties"] = panel.deaths + panel.injuries
    panel = panel.drop(columns=["ev_days"])
    os.makedirs(out_dir, exist_ok=True); panel.to_csv(out_dir + "county_storm_panel_v2.csv", index=False)
    core_cells = panel[panel.has_wind_record]
    print(f"  panel v2: {len(panel):,} cells ({core_cells.shape[0]:,} with a wind record), {panel.storm_id.nunique()} storms, {panel.fips.nunique():,} counties")
    print(f"  wind-attributed prop ${core_cells.prop.sum()/1e9:.2f}bn; episode water ${panel.sec_prop.sum()/1e9:.2f}bn; total ${panel.total_prop.sum()/1e9:.2f}bn")
    print(f"  direct deaths: wind-record {core_cells.deaths.sum():.0f}, water-record {panel.deaths_water.sum():.0f}; rainfall coverage tr500 {core_cells.peak_precip_tr500.notna().mean():.1%}, ev {core_cells.peak_precip_ev.notna().mean():.1%}")
    return panel

if __name__ == "__main__":
    build()
