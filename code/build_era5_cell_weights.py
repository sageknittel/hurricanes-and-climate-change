#!/usr/bin/env python3
"""
build_era5_cell_weights.py -- area weights mapping ERA5 0.25-degree grid cells to counties.

For each county (cb_2018_us_county_500k.shp) the weight of grid cell (j, i) is the share of the
county's area that lies inside that cell's 0.25 x 0.25-degree box; weights sum to one within a
county. Cells are indexed on the full ERA5 grid used by era5_county_daily.py:

    lat_j = 71 - 0.25 j   (j = 0..237),   lon_i = -180 + 0.25 i   (i = 0..580)

and the box of cell (j, i) is [lat_j - 0.125, lat_j + 0.125] x [lon_i - 0.125, lon_i + 0.125].
Areas are computed in an equal-area projection. Output: era5_county_cell_weights.csv (fips, j, i, w).

    python code/build_era5_cell_weights.py --counties data/cb_2018_us_county_500k.shp --out data/era5_county_cell_weights.csv
"""
import argparse, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box

EA = "+proj=aea +lat_1=29.5 +lat_2=45.5 +lat_0=37.5 +lon_0=-96 +datum=NAD83 +units=m"
NI, NJ = 581, 238
LAT = 71 - 0.25 * np.arange(NJ); LON = -180 + 0.25 * np.arange(NI)
JJ = np.where((LAT <= 50.5) & (LAT >= 17))[0]; II = np.where((LON >= -125) & (LON <= -64))[0]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--counties", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = gpd.read_file(a.counties)[["GEOID", "geometry"]]; c["fips"] = c.GEOID.astype(int)
    cells = gpd.GeoDataFrame({"j": np.repeat(JJ, len(II)), "i": np.tile(II, len(JJ))},
                             geometry=[box(LON[i] - 0.125, LAT[j] - 0.125, LON[i] + 0.125, LAT[j] + 0.125) for j in JJ for i in II], crs=c.crs)
    ce, ge = c.to_crs(EA), cells.to_crs(EA); ce["area_c"] = ce.geometry.area
    inter = gpd.overlay(ce, ge, how="intersection", keep_geom_type=False); inter["a"] = inter.geometry.area
    w = inter.groupby(["fips", "j", "i"]).a.sum().reset_index().merge(ce[["fips", "area_c"]], on="fips")
    w["w"] = w.a / w.groupby("fips").a.transform("sum")
    out = w[w.w > 1e-6][["fips", "j", "i", "w"]].sort_values(["fips", "j", "i"])
    out.to_csv(a.out, index=False); print(f"  wrote {a.out}: {len(out):,} rows, {out.fips.nunique():,} counties")

if __name__ == "__main__":
    main()
