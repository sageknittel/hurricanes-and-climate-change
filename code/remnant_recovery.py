"""
Out-of-episode named-storm water recovery (cached pipeline stage).

NOAA's Storm Events groups records into "episodes." Our main panel keeps only
records inside episodes flagged as tropical cyclones (tc_episode==1). That filter
silently drops water damage coded to a SEPARATE episode -- most importantly the
post-tropical surge of Sandy across NJ/NY and the inland flooding of Irene in
Vermont. This module recovers those losses by reading the storm NAME out of each
out-of-episode water record's narrative and matching it to a HURDAT2 storm, which
-- unlike spatial proximity -- correctly REFUSES calendar-coincident non-cyclone
floods (e.g. the 2016 Louisiana flood name-matches to nothing).

Design:
  * extract_storm_name() / build_hurdat2_lookup() are the shared name-matching
    primitives (same regex the episode-level crosswalk uses).
  * recover_remnant_water() is the cached entry point: it re-runs the narrative
    parse only if the raw candidate file is present, otherwise it loads the
    committed remnant_matched.csv. It then deflates nominal damages to 2025 USD
    using the panel's own year factors and assigns each record to counties
    (county-coded records directly; zone-coded records apportioned by the
    population-weight crosswalk), returning recovered water per (storm_id, fips)
    in 2025 USD.

Nothing here enters the damage-function ESTIMATION: recovered cells carry no
wind/rain hazard and feed only the damage base, attribution, and maps.
"""
import os, re
import pandas as pd, numpy as np

FIPS2AB = {1:"AL",2:"AK",4:"AZ",5:"AR",6:"CA",8:"CO",9:"CT",10:"DE",11:"DC",12:"FL",
    13:"GA",15:"HI",16:"ID",17:"IL",18:"IN",19:"IA",20:"KS",21:"KY",22:"LA",23:"ME",
    24:"MD",25:"MA",26:"MI",27:"MN",28:"MS",29:"MO",30:"MT",31:"NE",32:"NV",33:"NH",
    34:"NJ",35:"NM",36:"NY",37:"NC",38:"ND",39:"OH",40:"OK",41:"OR",42:"PA",44:"RI",
    45:"SC",46:"SD",47:"TN",48:"TX",49:"UT",50:"VT",51:"VA",53:"WA",54:"WV",55:"WI",
    56:"WY",72:"PR"}

# Interior-West states outside the climatological reach of Atlantic tropical-cyclone
# remnants. A handful of out-of-episode records name an Atlantic storm as a remote
# moisture source for the North American Monsoon rather than as the storm's own
# tropical/post-tropical footprint (e.g. Dean 2007, Edouard 2008, Harold 2023). These
# are dropped: name-matching cannot distinguish "the storm flooded here" from "the
# storm's moisture later fed an unrelated feature here," and geography is the reliable
# discriminator. Removes ~$8M (0.013% of recovered water); affects no estimate.
EXCLUDE_STATES = {4, 8, 16, 30, 32, 35, 38, 46, 49, 56}  # AZ CO ID MT NV NM ND SD UT WY
TERRITORY_OR_PLACEHOLDER = {60, 66, 69, 72, 78, 96, 97, 98, 99}   # AS GU MP PR VI + NOAA placeholders
# A record must fall inside the storm's HURDAT2 lifetime, plus a short tail for river persistence.
# Narratives sometimes cite a PAST storm as context rather than cause (April-2005 Delaware-basin
# nor'easter floods naming Ivan 2004, ~200 days later): without a date screen the +-1-year name
# match attributed ~$1bn to Ivan.
LIFETIME_TAIL_DAYS = 14
LAST_RUN = {}   # diagnostics of the most recent recover_remnant_water() call, read by regenerate_results.py

# "remnants of" is an optional prefix before a required storm-type keyword; the captured token
# is the NAME that follows the keyword, so a bare type word (Tropical/Hurricane/...) is never
# returned as a storm name.
_PAT = re.compile(r"\b(?:remnants?\s+of\s+)?"
                  r"(?:Hurricane|Tropical\s+Storm|Tropical\s+Depression|"
                  r"Post-?Tropical\s+Cyclone|Superstorm|TS|TD)\s+([A-Z][a-z]{2,})")

def extract_storm_name(text):
    """Pull the first storm name out of a Storm Events narrative, or None.

    Captures the NAME after an optional 'remnants of' prefix and a required storm-type
    keyword; returns UPPERCASE name or None. Type words alone (Tropical/Hurricane/...) are
    never returned as names.
    """
    if not isinstance(text, str):
        return None
    m = _PAT.findall(text)
    return m[0].upper() if m else None

def build_hurdat2_lookup(tracks):
    """(year, UPPER NAME) -> storm_id, plus names-by-year for fuzzy fallback."""
    tr = tracks.dropna(subset=["storm_name"]).copy()
    tr["nm"] = tr.storm_name.str.upper().str.strip()
    tr = tr[~tr.nm.isin(["UNNAMED", ""])]
    first = tr.groupby(["year", "nm"]).storm_id.first()
    lookup = {(int(y), nm): sid for (y, nm), sid in first.items()}
    by_year = {}
    for (y, nm) in lookup:
        by_year.setdefault(y, []).append(nm)
    return lookup, by_year

def _match_one(nm, year, lookup, by_year):
    from difflib import get_close_matches
    if not isinstance(nm, str) or pd.isna(year):
        return None
    y = int(year)
    if (y, nm) in lookup:
        return lookup[(y, nm)]
    for yy in (y - 1, y + 1):                       # storms can straddle a year boundary
        if (yy, nm) in lookup:
            return lookup[(yy, nm)]
    g = get_close_matches(nm, by_year.get(y, []), n=1, cutoff=0.85)   # typo tolerance
    return lookup[(y, g[0])] if g else None

def run_matcher(cand_path, tracks_path):
    """Parse narratives in the candidate file and match to HURDAT2. Returns the
    matched records (one row per Storm Events record that names a real storm)."""
    cand = pd.read_csv(cand_path, low_memory=False)
    cand = cand[cand.damage_property_int.notna() & (cand.damage_property_int > 0)].copy()
    lookup, by_year = build_hurdat2_lookup(
        pd.read_csv(tracks_path, usecols=["storm_id", "storm_name", "year"]))
    cand["nm"] = cand.episode_narrative.apply(extract_storm_name)
    miss = cand.nm.isna()
    cand.loc[miss, "nm"] = cand.loc[miss, "event_narrative"].apply(extract_storm_name)
    cand["storm_id"] = [_match_one(nm, y, lookup, by_year)
                        for nm, y in zip(cand.nm, cand.year)]
    return cand[cand.storm_id.notna()].copy()

def recover_remnant_water(U, O, atlantic_only=True, verbose=True):
    """
    Cached entry point. Returns a DataFrame [storm_id, fips, rec_2025usd] of
    recovered out-of-episode named-storm water, assigned to counties in 2025 USD.

    Cache rule: if the raw candidate file exists, (re)run the matcher and refresh
    the committed remnant_matched.csv; otherwise load the committed file. The
    expensive 280k-narrative parse is therefore off the critical path for routine
    table regeneration.
    """
    cand_path   = os.path.join(O, "details_remnant_candidates.csv")
    if not os.path.exists(cand_path): cand_path = os.path.join(U, "details_remnant_candidates.csv")
    tracks_path = os.path.join(U, "hurdat2_tracks.csv")
    cache_out   = os.path.join(O, "remnant_matched.csv")          # refreshed cache is always written to outputs
    cache_in    = cache_out if os.path.exists(cache_out) else os.path.join(U, "remnant_matched.csv")  # shipped copy as fallback

    if os.path.exists(cand_path):
        matched = run_matcher(cand_path, tracks_path)
        matched.to_csv(cache_out, index=False)
        src = "raw narratives (re-matched, cache refreshed)"
    elif os.path.exists(cache_in):
        matched = pd.read_csv(cache_in, low_memory=False)
        src = "committed remnant_matched.csv (cache)"
    else:
        raise FileNotFoundError(
            "Need either details_remnant_candidates.csv (to match) or a committed "
            "remnant_matched.csv (cache).")

    if atlantic_only:
        matched = matched[matched.storm_id.str[:2] == "AL"].copy()

    # drop records in interior-West states outside Atlantic TC remnant reach
    n_before = len(matched)
    _iw = matched[matched.state_fips.isin(EXCLUDE_STATES)]
    _nm = pd.read_csv(tracks_path, usecols=["storm_id", "storm_name"]).drop_duplicates("storm_id").set_index("storm_id").storm_name
    LAST_RUN["interior_west_screen"] = dict(n_records=int(len(_iw)), storms=sorted({f"{_nm.get(s, s)} {s[4:8]}" for s in _iw.storm_id}),
                                            usd_nominal=float(_iw.damage_property_int.sum()))
    matched = matched[~matched.state_fips.isin(EXCLUDE_STATES)].copy()
    n_excluded = n_before - len(matched)
    matched = matched[~matched.state_fips.isin(TERRITORY_OR_PLACEHOLDER)].copy()

    # date screen: within HURDAT2 lifetime (+ tail buffer)
    tr_ = pd.read_csv(tracks_path, usecols=["storm_id", "dt"], parse_dates=["dt"])
    life = tr_.groupby("storm_id").dt.agg(["min", "max"])
    rec_date = pd.to_datetime(matched.begin_yearmonth.astype(str) + matched.begin_day.astype(int).astype(str).str.zfill(2),
                              format="%Y%m%d", errors="coerce")
    lo = matched.storm_id.map(life["min"]).dt.normalize()
    hi = matched.storm_id.map(life["max"]) + pd.Timedelta(days=LIFETIME_TAIL_DAYS)
    in_window = (rec_date >= lo) & (rec_date <= hi)
    n_date_dropped = int((~in_window).sum()); usd_date_dropped = float(matched.loc[~in_window, "damage_property_int"].sum())
    LAST_RUN["date_screen"] = dict(n_records=n_date_dropped, usd_nominal=usd_date_dropped, tail_days=LIFETIME_TAIL_DAYS)
    matched = matched[in_window].copy()

    # 2025 USD: the event table carries CPI-deflated damage (build_extract.py); fall back to the
    # median year-factor deflator for a candidate file that lacks that column.
    if "damage_property_2025usd" in matched.columns and matched.damage_property_2025usd.notna().any():
        matched["d2025"] = matched.damage_property_2025usd
    else:
        p = pd.read_csv(os.path.join(U, "tc_secondary_hazards.csv"), usecols=["year", "damage_property_int", "damage_property_2025usd"], low_memory=False)
        p = p[(p.damage_property_int > 0) & (p.damage_property_2025usd > 0)]
        fac = (p.damage_property_2025usd / p.damage_property_int).groupby(p.year).median()
        matched["d2025"] = matched.damage_property_int * matched.year.map(fac).fillna(fac.median())

    # geocoding: the event x county table from build_extract.py (county-coded records directly;
    # zone-coded records apportioned by population, with historical zone codes resolved by name)
    ec_path = os.path.join(O, "event_county.csv")
    if not os.path.exists(ec_path): ec_path = os.path.join(U, "event_county.csv")
    if "event_id" in matched.columns and os.path.exists(ec_path):
        ec = pd.read_csv(ec_path, usecols=["event_id", "fips", "weight"])
        hit = matched[["event_id", "storm_id", "d2025"]].merge(ec, on="event_id", how="inner")
        hit["rec"] = hit.d2025 * hit.weight
        dropped = matched[~matched.event_id.isin(ec.event_id)].d2025.sum()
        C = hit.iloc[0:0]; hit = hit[["storm_id", "fips", "rec"]]
    else:                                                     # legacy path: 2025 zone crosswalk only
        pw = pd.read_csv(os.path.join(U, "zone_county_popweight_crosswalk.csv"))
        C = matched[matched.cz_type == "C"].copy(); C["fips"] = (C.state_fips * 1000 + C.cz_fips).astype(int); C["rec"] = C.d2025
        Z = matched[matched.cz_type == "Z"].copy()
        Z["STATE_ZONE"] = Z.state_fips.map(FIPS2AB) + Z.cz_fips.astype(int).astype(str).str.zfill(3)
        Zm = Z.merge(pw, on="STATE_ZONE", how="left"); hit = Zm[Zm.pop_weight.notna()].copy()
        hit["fips"] = hit.GEOID.astype(int); hit["rec"] = hit.d2025 * hit.pop_weight
        dropped = Zm[Zm.pop_weight.isna()].d2025.sum()

    rec = (pd.concat([C[["storm_id", "fips", "rec"]], hit[["storm_id", "fips", "rec"]]])
             .groupby(["storm_id", "fips"]).rec.sum().reset_index()
             .rename(columns={"rec": "rec_2025usd"}))
    # validate against the Census county list (drops placeholder 99xxx etc.)
    cen = pd.read_csv(os.path.join(U, "CenPop2010_Mean_CO.txt"), encoding="latin-1")
    valid = set((cen.STATEFP * 1000 + cen.COUNTYFP).astype(int))
    rec = rec[rec.fips.isin(valid)].copy()

    if verbose:
        print(f"  remnant recovery: source = {src}")
        print(f"  excluded {n_excluded} interior-West records (outside Atlantic TC reach)")
        print(f"  date screen: dropped {n_date_dropped} records outside storm lifetime (+{LIFETIME_TAIL_DAYS}d), ${usd_date_dropped/1e9:.2f}bn nominal")
        print(f"  {matched.storm_id.nunique()} storms, "
              f"${matched.d2025.sum()/1e9:.1f}bn (2025USD) recovered; "
              f"${rec.rec_2025usd.sum()/1e9:.1f}bn landed on {rec.fips.nunique()} counties "
              f"(${dropped/1e9:.2f}bn unmapped zones dropped)")
    return rec
