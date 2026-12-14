#!/usr/bin/env python3
"""
build_extract.py -- build the Storm Events event table and the event x county table from the
raw NOAA NCEI bulk files (StormEvents_details-ftp_v1.0_dYYYY_c*.csv.gz, 1996-2025).

Key properties of the extract:
  * one row per EVENT, so each event's damage, deaths and injuries enter once (no day-row
    expansion that would multiply sums by the number of days);
  * zone-coded records (CZ_TYPE == Z, i.e. every hurricane/tropical-storm record) are
    apportioned across ALL counties of the zone with population weights, the same rule the
    surge/flood side uses -- not assigned to one representative county;
  * territories are flagged from NOAA's own state codes, including Puerto Rico (99), and
    marine zones are flagged separately;
  * damages are parsed from NOAA's "12.50K"/"1.2M"/"3B" strings and deflated to 2025 USD
    with the BLS CPI-U annual series (2025 base);
  * weather is NOT merged here; hazards are built from the tracks and the ERA5 county-day
    file in build_panel_v2.py.

Outputs (HURR_OUT):
  storm_events_1996_2025.csv   one row per event (all event types, incl. narratives)
  event_county.csv             event x county rows: event_id, fips, weight, apportioned
                               damage_property_2025usd, deaths_direct, injuries_direct, ...
Inputs (HURR_DATA):
  raw/StormEvents_details-ftp_v1.0_d{1996..2025}_c*.csv.gz
  cpi_u_annual.xlsx (BLS SeriesReport, sheet 'BLS Data Series')  or  cpi_u_annual.csv (Year,Annual)
  zone_county_popweight_crosswalk.csv   (build_zone_county_weights.py)
  bp18mr25.csv                          (NWS county-zone correlation file; fallback equal weights)
  state_fips_xwalk.csv                  (State, Postal Abbr., FIPS Code)
"""
import os, re, glob, sys
import numpy as np, pandas as pd

def _dir(v): return v if v.endswith(("/", "\\")) else v + "/"
U = _dir(os.environ.get("HURR_DATA", "./data/")); O = _dir(os.environ.get("HURR_OUT", "./data/"))
def _in(n):
    import os as __os
    return O + n if __os.path.exists(O + n) else U + n   # derived file: prefer the one this run built

TERRITORY_FIPS = {60, 66, 69, 72, 78, 96, 97, 98, 99}          # AS GU MP PR VI + NOAA's codes for VI/AS/GU/PR
MARINE_FIPS = set(range(81, 96))                               # NOAA marine areas (Gulf, Atlantic, lakes, ...)
COLS = ["BEGIN_YEARMONTH", "BEGIN_DAY", "BEGIN_TIME", "END_YEARMONTH", "END_DAY", "END_TIME", "EPISODE_ID", "EVENT_ID",
        "STATE", "STATE_FIPS", "YEAR", "EVENT_TYPE", "CZ_TYPE", "CZ_FIPS", "CZ_NAME", "CZ_TIMEZONE", "BEGIN_DATE_TIME",
        "END_DATE_TIME", "INJURIES_DIRECT", "INJURIES_INDIRECT", "DEATHS_DIRECT", "DEATHS_INDIRECT", "DAMAGE_PROPERTY",
        "DAMAGE_CROPS", "FLOOD_CAUSE", "BEGIN_LAT", "BEGIN_LON", "EPISODE_NARRATIVE", "EVENT_NARRATIVE"]

_DMG = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([KMBH]?)\s*$", re.I)
def parse_damage(s):
    """'75.00K' -> 75000; 'M','B' likewise; 'H' (hundreds, legacy) -> x100; blank/unparseable -> NaN."""
    if not isinstance(s, str): return np.nan
    m = _DMG.match(s)
    if not m: return np.nan
    v = float(m.group(1)); suf = m.group(2).upper()
    return v * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9, "H": 1e2}[suf]


QUAL = {"COASTAL", "INLAND", "NORTHERN", "SOUTHERN", "EASTERN", "WESTERN", "CENTRAL", "NORTH", "SOUTH", "EAST", "WEST", "UPPER", "LOWER",
        "METRO", "INTERIOR", "MAINLAND", "NORTHWEST", "NORTHEAST", "SOUTHWEST", "SOUTHEAST", "NW", "NE", "SW", "SE", "MOUNTAINS", "MOUNTAIN",
        "VALLEY", "VALLEYS", "PLATEAU", "FOOTHILLS", "HIGHLANDS", "LOWLANDS", "COUNTY", "COUNTIES", "PARISH", "PARISHES", "ZONE", "AREA",
        "AREAS", "PLAINS", "HILLS", "CITY", "GREATER", "OF", "THE", "AND", "TIDAL", "BEACHES", "MAINLAND", "ISLAND", "ISLANDS", "PENINSULA",
        "BAY", "SHORE", "SHORELINE", "COAST", "LAKESHORE", "DESERT", "BASIN", "RIVER", "RIDGE", "PIEDMONT", "SANDHILLS", "TIDEWATER"}
def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", " ", str(s).upper().replace("ST.", "ST").replace("SAINT ", "ST "))).strip()
def _strip_qual(s):
    return " ".join(t for t in _norm(s).split() if t not in QUAL and not t.isdigit())
def _zone_names():
    import geopandas as gpd
    z = gpd.read_file(U + "nws_zones_18mr25.shp")[["STATE_ZONE", "NAME"]].drop_duplicates("STATE_ZONE")
    return dict(zip(z.STATE_ZONE, z.NAME))
def _county_names():
    import geopandas as gpd
    c = gpd.read_file(U + "cb_2018_us_county_500k.shp")[["GEOID", "STATEFP", "NAME"]]
    out = {}
    for r in c.itertuples():
        out.setdefault(int(r.STATEFP), {})[_norm(r.NAME).replace(" ", "")] = int(r.GEOID)
    return out
def _match_counties(cz_name, state_fips, cty):
    """County FIPS whose (normalised) name appears in the zone name, within the state. Splits on '/', '&', ','."""
    names = cty.get(state_fips, {})
    if not names: return set()
    hits = set()
    for part in re.split(r"[/&,]| AND ", str(cz_name).upper()):
        raw = _norm(part).replace(" ", "")
        if raw in names: hits.add(names[raw]); continue           # exact county name before stripping qualifiers
        key = _strip_qual(part).replace(" ", "")
        if key in names: hits.add(names[key]); continue
        # multi-word county names inside a longer phrase (e.g. "COASTAL PALM BEACH")
        for nm, fips in names.items():
            if len(nm) >= 5 and nm in key and (key.startswith(nm) or key.endswith(nm)): hits.add(fips)
    return hits

def load_cpi():
    for cand in (U + "cpi_u_annual.csv",):
        if os.path.exists(cand):
            c = pd.read_csv(cand); return dict(zip(c.Year.astype(int), c.Annual.astype(float)))
    xl = sorted(glob.glob(U + "SeriesReport*.xlsx")) + sorted(glob.glob(U + "cpi_u_annual.xlsx"))
    c = pd.read_excel(xl[0], sheet_name="BLS Data Series", skiprows=11)[["Year", "Annual"]].dropna()
    return dict(zip(c.Year.astype(int), c.Annual.astype(float)))

def build(raw_glob=None, out_dir=O):
    raw_glob = raw_glob or U + "raw/StormEvents_details-ftp_v1.0_d*_c*.csv.gz"
    files = sorted(glob.glob(raw_glob)); assert files, f"no raw files at {raw_glob}"
    parts = []
    for f in files:
        yr = int(re.search(r"_d(\d{4})_", f).group(1))
        if not 1996 <= yr <= 2025: continue
        parts.append(pd.read_csv(f, usecols=COLS, low_memory=False, compression="gzip"))
    ev = pd.concat(parts, ignore_index=True); del parts
    ev.columns = [c.lower() for c in ev.columns]
    for c in ["event_type", "state", "cz_type", "cz_timezone"]: ev[c] = ev[c].astype("category")
    ev = ev[(ev.year >= 1996) & (ev.year <= 2025)].copy()
    print(f"  raw events 1996-2025: {len(ev):,} ({ev.event_id.nunique():,} unique EVENT_ID)")
    assert ev.event_id.is_unique, "EVENT_ID not unique in raw details"

    # ---- damages, CPI ----
    cpi = load_cpi(); base = cpi[2025]
    ev["damage_property_int"] = ev.damage_property.map(parse_damage); ev["damage_crops_int"] = ev.damage_crops.map(parse_damage)
    unparsed = ev.damage_property.notna() & ev.damage_property_int.isna()
    if unparsed.any(): print(f"  unparsed DAMAGE_PROPERTY strings: {unparsed.sum()} e.g. {ev.loc[unparsed,'damage_property'].unique()[:5].tolist()}")
    ev["cpi"] = ev.year.map(cpi)
    ev["damage_property_2025usd"] = ev.damage_property_int * base / ev.cpi
    ev["damage_crops_2025usd"] = ev.damage_crops_int * base / ev.cpi
    for c in ["deaths_direct", "deaths_indirect", "injuries_direct", "injuries_indirect"]: ev[c] = ev[c].fillna(0).astype(int)

    # ---- dates (local time as recorded; CZ_TIMEZONE kept) ----
    ev["begin_dt"] = pd.to_datetime(ev.begin_date_time, format="%d-%b-%y %H:%M:%S", errors="coerce")
    ev["end_dt"] = pd.to_datetime(ev.end_date_time, format="%d-%b-%y %H:%M:%S", errors="coerce")
    ev["begin_date"] = ev.begin_dt.dt.normalize(); ev["end_date"] = ev.end_dt.dt.normalize()
    bad = ev.begin_dt.isna() | ev.end_dt.isna() | (ev.end_date < ev.begin_date)
    if bad.any(): print(f"  events with unparseable/inverted dates: {bad.sum()} (end set to begin)"); ev.loc[bad, "end_date"] = ev.loc[bad, "begin_date"]

    # ---- geography ----
    ev["state_fips"] = ev.state_fips.astype("Int64"); ev["cz_fips"] = ev.cz_fips.astype("Int64")
    ev["is_territory"] = ev.state_fips.isin(TERRITORY_FIPS)
    ev["is_marine"] = ev.state_fips.isin(MARINE_FIPS) | (ev.cz_type == "M")
    sx = pd.read_csv(U + "state_fips_xwalk.csv"); ab = dict(zip(sx["FIPS Code"].astype(int), sx["Postal Abbr."].str.strip()))
    ab.update({99: "PR", 96: "VI", 98: "GU", 97: "AS", 72: "PR", 78: "VI", 66: "GU", 60: "AS"})
    ev["state_zone"] = np.where(ev.cz_type == "Z", ev.state_fips.map(ab).fillna("??") + ev.cz_fips.astype("Int64").astype(str).str.zfill(3), None)
    ev["fips"] = np.where(ev.cz_type == "C", ev.state_fips * 1000 + ev.cz_fips, np.nan)
    ev["fips"] = ev.fips.astype("Int64")

    keep = ["episode_id", "event_id", "year", "begin_yearmonth", "begin_day", "end_yearmonth", "end_day", "begin_dt", "end_dt", "begin_date",
            "end_date", "cz_timezone", "event_type", "state", "state_fips", "cz_type", "cz_fips", "cz_name", "state_zone", "fips", "is_territory",
            "is_marine", "damage_property", "damage_property_int", "damage_property_2025usd", "damage_crops_int", "damage_crops_2025usd", "cpi",
            "deaths_direct", "deaths_indirect", "injuries_direct", "injuries_indirect", "flood_cause", "begin_lat", "begin_lon",
            "episode_narrative", "event_narrative"]
    ev = ev[keep]
    os.makedirs(out_dir, exist_ok=True)
    ev.to_csv(out_dir + "storm_events_1996_2025.csv", index=False)
    print(f"  wrote storm_events_1996_2025.csv ({len(ev):,} events; territory {ev.is_territory.sum():,}, marine {ev.is_marine.sum():,})")
    ev = ev.drop(columns=["episode_narrative", "event_narrative", "damage_property", "cz_name_" if False else "flood_cause"]); import gc; gc.collect()

    # ---- event x county with weights ----
    # Zone codes are NOT stable over time: NWS has renumbered zones (e.g. LA062 "Orleans" in 2005 no
    # longer exists), and a few codes have been reused. The March-2025 zone file therefore geocodes
    # a zone-coded record only when (a) the code exists in it AND (b) the record's CZ_NAME is
    # compatible with the current zone's name. Otherwise the zone NAME is matched to county names
    # within the state (legacy zones were mostly named after their county). Each event-county row
    # records which rule produced it (geo_source).
    pw = pd.read_csv(_in("zone_county_popweight_crosswalk.csv")); pw["fips"] = pw.GEOID.astype(int)
    zn = _zone_names(); cty = _county_names()
    land = ev[~ev.is_marine]
    C = land[land.cz_type == "C"][["event_id", "fips"]].copy(); C["weight"] = 1.0; C["geo_source"] = "county"
    Z = land[land.cz_type == "Z"][["event_id", "state_zone", "state_fips", "cz_name"]].copy()
    Z["cur_name"] = Z.state_zone.map(zn)
    zone_counties = pw.groupby("STATE_ZONE").fips.apply(set).to_dict()
    def compatible(r):
        if not isinstance(r.cur_name, str): return False
        a, b = _norm(r.cz_name), _norm(r.cur_name)
        if a == b or _strip_qual(a) == _strip_qual(b): return True
        # the record's name tokens name a county that lies in the current zone
        hits = _match_counties(r.cz_name, int(r.state_fips), cty)
        return bool(hits) and bool(hits & zone_counties.get(r.state_zone, set()))
    Z["ok_code"] = Z.apply(compatible, axis=1)
    Zp = Z[Z.ok_code].merge(pw[["STATE_ZONE", "fips", "pop_weight"]], left_on="state_zone", right_on="STATE_ZONE", how="inner").rename(columns={"pop_weight": "weight"})
    Zp["geo_source"] = "zone_popweight"
    rest = Z[~Z.event_id.isin(Zp.event_id)].copy()
    rest["hits"] = [sorted(_match_counties(n, int(s), cty)) for n, s in zip(rest.cz_name, rest.state_fips)]
    Zn = rest[rest.hits.map(len) > 0].explode("hits").rename(columns={"hits": "fips"})
    Zn["weight"] = 1.0 / Zn.groupby("event_id").fips.transform("size"); Zn["geo_source"] = "zone_name"
    rest2 = rest[~rest.event_id.isin(Zn.event_id)]
    Zc = rest2[rest2.cur_name.notna()].merge(pw[["STATE_ZONE", "fips", "pop_weight"]], left_on="state_zone", right_on="STATE_ZONE", how="inner").rename(columns={"pop_weight": "weight"})
    Zc["geo_source"] = "zone_code_unverified"                     # code exists, name unrecognised: keep, flagged
    ec = pd.concat([C, Zp[["event_id", "fips", "weight", "geo_source"]], Zn[["event_id", "fips", "weight", "geo_source"]],
                    Zc[["event_id", "fips", "weight", "geo_source"]]], ignore_index=True)
    ec["fips"] = ec.fips.astype(int)
    unmapped = land[(land.cz_type == "Z") & ~land.event_id.isin(ec.event_id)]
    print(f"  zone events unmapped to any county: {len(unmapped):,} (${unmapped.damage_property_2025usd.sum()/1e9:.2f}bn; territory share {unmapped.is_territory.mean():.0%})")
    if len(unmapped): print("   largest unmapped:", unmapped.sort_values("damage_property_2025usd", ascending=False).head(5)[["year", "state_zone", "cz_name", "damage_property_2025usd"]].values.tolist())
    ec = ec.merge(ev[["event_id", "episode_id", "year", "event_type", "state_fips", "cz_type", "state_zone", "is_territory", "begin_date", "end_date",
                      "damage_property_2025usd", "damage_property_int", "damage_crops_2025usd", "deaths_direct", "deaths_indirect", "injuries_direct", "injuries_indirect"]],
                  on="event_id", how="left")
    for c in ["damage_property_2025usd", "damage_property_int", "damage_crops_2025usd", "deaths_direct", "deaths_indirect", "injuries_direct", "injuries_indirect"]:
        ec[c] = ec[c] * ec.weight                                  # apportioned (fractional counts for zone events)
    ec.to_csv(out_dir + "event_county.csv", index=False)
    print(f"  wrote event_county.csv ({len(ec):,} event-county rows; sources {ec.geo_source.value_counts().to_dict()})")
    return ev, ec

if __name__ == "__main__":
    build()
