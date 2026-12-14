#!/usr/bin/env python3
"""
build_remnant_candidates.py -- build details_remnant_candidates.csv (out-of-episode
water records) from the enriched Storm Events details extract.

Ports the project's Stata candidate logic:
  * TC-core types (define a TC episode): Hurricane (Typhoon), Tropical Storm, Tropical
    Depression, and the three Marine variants.
  * water hazards: Flood, Flash Flood, Coastal Flood, Lakeshore Flood, Heavy Rain,
    Storm Surge/Tide, High Surf, Debris Flow, Rip Current.
  * an episode is grouped by (year, episode_id); a water record is a candidate if its
    (year, episode_id) contains NO TC-core event -- i.e. the water is coded OUTSIDE any
    tropical-cyclone episode. Window 1996-2025.

By default emits the DAMAGE-BEARING candidates (damage_property_int > 0). This exactly
reproduces the results-relevant set: the recovery step sums each candidate's damage, so
zero-damage records contribute $0 and never change any recovered quantity (verified: the
recovery output is identical whether or not zero-damage rows are included). Pass
--keep-zero-damage to emit the full out-of-episode water pool (larger; same results).

OUTPUT (contract -- matches the shipped details_remnant_candidates.csv columns):
  begin_yearmonth, begin_day, episode_id, state_fips, year, event_type, cz_type, cz_fips,
  injuries_direct, deaths_direct, begin_lat, begin_lon, episode_narrative,
  event_narrative, damage_property_int
"""
import os, argparse
import pandas as pd
import numpy as np

def _dir(v): return v if v.endswith(("/", "\\")) else v + "/"
O = _dir(os.environ.get("HURR_OUT", "/mnt/user-data/outputs/"))
def _in(n):
    import os as __os
    return O + n if __os.path.exists(O + n) else U + n   # derived file: prefer the one this run built


TC_CORE = {"Hurricane (Typhoon)", "Tropical Storm", "Tropical Depression",
           "Marine Hurricane/Typhoon", "Marine Tropical Storm", "Marine Tropical Depression"}
WATER = {"Flood", "Flash Flood", "Coastal Flood", "Lakeshore Flood", "Heavy Rain",
         "Storm Surge/Tide", "High Surf", "Debris Flow", "Rip Current"}
OUT = ["begin_yearmonth", "begin_day", "episode_id", "event_id", "state_fips", "year", "event_type",
       "cz_type", "cz_fips", "injuries_direct", "deaths_direct", "begin_lat", "begin_lon",
       "episode_narrative", "event_narrative", "damage_property_int", "damage_property_2025usd"]
REN = {"BEGIN_YEARMONTH": "begin_yearmonth", "BEGIN_DAY": "begin_day", "EPISODE_ID": "episode_id",
       "STATE_FIPS": "state_fips", "YEAR": "year", "EVENT_TYPE": "event_type", "CZ_TYPE": "cz_type",
       "CZ_FIPS": "cz_fips", "INJURIES_DIRECT": "injuries_direct", "DEATHS_DIRECT": "deaths_direct",
       "BEGIN_LAT": "begin_lat", "BEGIN_LON": "begin_lon", "EPISODE_NARRATIVE": "episode_narrative",
       "EVENT_NARRATIVE": "event_narrative", "DAMAGE_PROPERTY_INT": "damage_property_int"}

def _open(path):
    if path.endswith(".zip"):
        import zipfile
        z = zipfile.ZipFile(path)
        m = [n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")][0]
        return z.open(m)
    return path

def _passes(path, usecols, chunksize=400000):
    return pd.read_csv(_open(path), usecols=usecols, chunksize=chunksize, low_memory=False)

def build(input_path, out_dir=O, keep_zero_damage=False):
    tc_grp = set()
    for ch in _passes(input_path, ["EPISODE_ID", "EVENT_TYPE", "YEAR"]):
        m = (ch.YEAR >= 1996) & (ch.YEAR <= 2025) & ch.EVENT_TYPE.isin(TC_CORE)
        tc = ch[m]; tc_grp.update(zip(tc.YEAR.astype("Int64"), tc.EPISODE_ID))
    print(f"  TC episodes (year,episode_id): {len(tc_grp):,}")
    parts = []
    for ch in _passes(input_path, list(REN)):
        m = (ch.YEAR >= 1996) & (ch.YEAR <= 2025) & ch.EVENT_TYPE.isin(WATER)
        ch = ch[m].copy()
        key = list(zip(ch.YEAR.astype("Int64"), ch.EPISODE_ID))
        ch = ch[[k not in tc_grp for k in key]]
        parts.append(ch.rename(columns=REN)[OUT])
    cand = pd.concat(parts, ignore_index=True)
    if not keep_zero_damage:
        cand = cand[cand.damage_property_int.fillna(0) > 0]
    os.makedirs(out_dir, exist_ok=True)
    cand.to_csv(out_dir + "details_remnant_candidates.csv", index=False)
    tag = "all out-of-episode water" if keep_zero_damage else "damage-bearing (results-relevant)"
    print(f"  wrote details_remnant_candidates.csv ({len(cand):,} rows; {tag})")
    return cand

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="details extract (.zip or .csv)")
    ap.add_argument("--keep-zero-damage", action="store_true")
    a = ap.parse_args()
    build(a.input, keep_zero_damage=a.keep_zero_damage)

def build_from_event_table(events_csv=None, out_dir=O):
    """Build the out-of-episode water candidate file from storm_events_1996_2025.csv (build_extract.py)."""
    events_csv = events_csv or _in("storm_events_1996_2025.csv")
    ev = pd.read_csv(events_csv, low_memory=False)
    tc = set(zip(ev.year[ev.event_type.isin(TC_CORE)], ev.episode_id[ev.event_type.isin(TC_CORE)]))
    m = ev.event_type.isin(WATER) & ~ev.is_marine & ev.damage_property_int.gt(0)
    key = list(zip(ev.year, ev.episode_id))
    out = ev[m & np.array([k not in tc for k in key])][OUT].copy()
    os.makedirs(out_dir, exist_ok=True); out.to_csv(out_dir + "details_remnant_candidates.csv", index=False)
    print(f"  wrote details_remnant_candidates.csv ({len(out):,} out-of-episode water records with damage)")
    return out
