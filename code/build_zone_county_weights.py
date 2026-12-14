#!/usr/bin/env python3
"""
build_zone_county_weights.py -- rebuild zone_county_popweight_crosswalk.csv from source.

NWS public forecast zones (nws_zones_18mr25.shp) are intersected with Census county
polygons (cb_2018_us_county_500k.shp) in an equal-area projection. The weight of county c
in zone z is the share of the zone's population that lives in c, assuming population is
uniform within a county:

    w(c|z) = pop_c * area(c ∩ z) / area(c)   /  sum over counties of the same

with 2019 county population (co-est2019-alldata.csv). Weights sum to one within each zone.
Slivers below 0.1% of a county's area are dropped before normalising.

Output contract (unchanged): STATE_ZONE, GEOID, pop_weight
"""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd

def _dir(v): return v if v.endswith(("/", "\\")) else v + "/"
U = _dir(os.environ.get("HURR_DATA", "./data/")); O = _dir(os.environ.get("HURR_OUT", "./data/"))
EA = "+proj=aea +lat_1=29.5 +lat_2=45.5 +lat_0=37.5 +lon_0=-96 +datum=NAD83 +units=m"

def build(zone_shp=None, county_shp=None, pop_csv=None, out_dir=O):
    zone_shp = zone_shp or U + "nws_zones_18mr25.shp"; county_shp = county_shp or U + "cb_2018_us_county_500k.shp"
    pop_csv = pop_csv or U + "co-est2019-alldata.csv"
    z = gpd.read_file(zone_shp)[["STATE_ZONE", "geometry"]].dissolve(by="STATE_ZONE").reset_index().to_crs(EA)
    c = gpd.read_file(county_shp)[["GEOID", "geometry"]].to_crs(EA); c["area_c"] = c.geometry.area
    pop = pd.read_csv(pop_csv, encoding="latin-1", low_memory=False); pop = pop[pop.SUMLEV == 50]
    pop["GEOID"] = pop.STATE.astype(int).map("{:02d}".format) + pop.COUNTY.astype(int).map("{:03d}".format)
    c = c.merge(pop[["GEOID", "POPESTIMATE2019"]], on="GEOID", how="left")
    inter = gpd.overlay(c, z, how="intersection", keep_geom_type=False)
    inter["a"] = inter.geometry.area
    w = inter.groupby(["STATE_ZONE", "GEOID"]).a.sum().reset_index().merge(c[["GEOID", "area_c", "POPESTIMATE2019"]], on="GEOID")
    w["frac"] = w.a / w.area_c
    w = w[w.frac >= 0.001].copy()                                   # drop slivers
    w["popshare"] = w.POPESTIMATE2019.fillna(0) * w.frac
    tot = w.groupby("STATE_ZONE").popshare.transform("sum")
    w["pop_weight"] = np.where(tot > 0, w.popshare / tot.replace(0, np.nan), np.nan)
    # zones with zero population (uninhabited): fall back to area shares
    w.loc[w.pop_weight.isna(), "pop_weight"] = (w.frac / w.groupby("STATE_ZONE").frac.transform("sum"))[w.pop_weight.isna()]
    out = w[["STATE_ZONE", "GEOID", "pop_weight"]].sort_values(["STATE_ZONE", "GEOID"])
    os.makedirs(out_dir, exist_ok=True); out.to_csv(out_dir + "zone_county_popweight_crosswalk.csv", index=False)
    print(f"  wrote zone_county_popweight_crosswalk.csv ({len(out):,} rows, {out.STATE_ZONE.nunique():,} zones, {out.GEOID.nunique():,} counties)")
    return out

if __name__ == "__main__":
    build()
