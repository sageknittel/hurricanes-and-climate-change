# Data: provenance and how to obtain each file

`HURR_DATA` (default `./data`) must contain everything below. Files marked **bundled** ship with the
package; the two marked **supply** are large and are obtained as described.

## Raw public inputs

| File | Status | Source |
|---|---|---|
| `raw/StormEvents_details-ftp_v1.0_d{1996..2025}_c*.csv.gz` (30 files, ~300 MB) | **supply** | NOAA NCEI Storm Events bulk "details" files, https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/ . One file per year; the `c` date is NOAA's compilation date (the manuscript used `c20260323`). Read directly by `build_extract.py`. |
| `hurdat2_tracks.csv` | bundled | NOAA NHC HURDAT2 best track (Atlantic + East Pacific), parsed by `build_hurdat2.py` from `hurdat2-atlantic.txt` / `hurdat2-nepac.txt` (https://www.nhc.noaa.gov/data/#hurdat). Columns: storm_id, dt, lat, lon, wind_kt, pressure. |
| `cb_2018_us_county_500k.*` | bundled | Census cartographic boundary counties, 1:500k (https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html). |
| `nws_zones_18mr25.*` | bundled | NWS public forecast zones, edition 18 March 2025 (https://www.weather.gov/gis/PublicZones). |
| `bp18mr25.csv` | bundled | NWS zone-county correlation file of the same edition (zone codes, names, counties); used by `build_extract.py` to check zone-name compatibility and as the zone-name lookup. |
| `co-est2019-alldata.csv` | bundled | Census Population Estimates, 2019 vintage (county and state). |
| `CenPop2010_Mean_CO.txt` | bundled | Census 2010 population-weighted county centroids (LATITUDE/LONGITUDE; fips = STATEFP*1000+COUNTYFP). Geometric centroids are not equivalent. |
| `state_fips_xwalk.csv` | bundled | State FIPS ↔ postal abbreviation ↔ name. |
| `SeriesReport-*.xlsx` | bundled | BLS CPI-U annual averages (series CUUR0000SA0, sheet "BLS Data Series"); `build_extract.py` deflates nominal damage to 2025 dollars with it. A `cpi_u_annual.csv` (Year, Annual) is accepted instead. |
| `acs_county_housing.csv` | bundled | County exposure for the wind × exposure interaction: `fips`, `median_home_value` (ACS 2015–2019 5-year B25077_001E), `housing_units` (B25001_001E), from the Census Data API (`https://api.census.gov/data/2019/acs/acs5?get=NAME,B25077_001E,B25001_001E&for=county:*`); suppressed medians (negative sentinels) set to missing. |
| `dT_by_year.csv` | bundled | Global mean surface temperature anomaly by year relative to 1850–1900 (GISTEMP / NOAAGlobalTemp), used in Eq. 4. |
| `igcc_2024/` | bundled | Human-induced warming, 1850–2024, from the Indicators of Global Climate Change 2024 data release (Forster et al. 2025, ESSD 17, 2641–2680; `github.com/ClimateIndicator/data`, tag v2025.06.25; CC BY 4.0, licence file included): the three methods' annual time series (`Walsh_`, `Gillett_`, `Ribes_GMST_timeseries.csv`, column `anthropogenic_p50`) and the 2025 extrapolation (`Assessment-Extrapolation-2025_GMST_headlines.csv`). `attribution_extras.py` uses the three methods' mean for Table 2's human-induced warming row. |

## ERA5 county-day weather

| File | Status | Source |
|---|---|---|
| `era5_county_daily_areaweighted_1996_2026.parquet` (~350 MB) | **supply** | Built by the package from the ERA5 hourly single-level reanalysis (Copernicus CDS, `reanalysis-era5-single-levels`, variables total precipitation, 2 m temperature, 10 m wind components; one yearly zip containing `data.grib`, 0.25°). `code/era5_county_daily.py` streams each yearly zip and writes `era5_county_daily_YYYY.csv.gz` (area-weighted county-day precipitation in mm, mean and max temperature in °C, mean and max wind in m/s, UTC days; the 00 UTC precipitation accumulation is assigned to the previous day); `code/assemble_era5.py` merges the yearly files, combining the 31 December rows that the assignment splits across two files. Columns: day (int YYYYMMDD), fips, precip_mm, temp_mean_c, temp_max_c, wind_mean_ms, wind_max_ms. |
| `era5_county_cell_weights.csv` | bundled | Area weights of 0.25° grid cells within each county (`build_era5_cell_weights.py`; `fips, j, i, w`, weights sum to one per county; cells indexed as lat = 71 − 0.25 j, lon = −180 + 0.25 i). The bundled file was built on the same county geometry and reproduces to 1e-4; it omits the three U.S. Virgin Islands counties, which the panel excludes anyway. |

For the authors' own copies: the yearly ERA5 zips are in `Project_SCC/Data/ERA5/`, the per-year
county-day files in `Project_SCC/CodeCK/_claude_era5/out/`, and the raw Storm Events files in
`Project_SCC/Data/noaa_storm_events_data/`.

## Derived files the pipeline builds (all written to `HURR_OUT`)

| File | Built by | Notes |
|---|---|---|
| `zone_county_popweight_crosswalk.csv` | `build_zone_county_weights.py` | STATE_ZONE, GEOID, pop_weight (5,254 rows, 3,985 zones); slivers below 0.1% of a county's area dropped; uninhabited zones fall back to area shares. |
| `storm_events_1996_2025.csv` | `build_extract.py` | one row per event (1.78 M): parsed damage, 2025 USD, dates, `is_territory`, `is_marine`, narratives. |
| `event_county.csv` | `build_extract.py` | one row per event × county (1.92 M): `weight`, `geo_source`, apportioned damage / deaths / injuries. |
| `details_remnant_candidates.csv` | `build_remnant_candidates.build_from_event_table()` | surge/coastal-flood/flood records with damage outside tropical-cyclone episodes, with narratives, for the recovery matcher. |
| `remnant_matched.csv` | `remnant_recovery.py` | cache of the narrative match (storm name → HURDAT2); regenerated whenever the candidate file is newer. |
| `county_storm_panel_v2.csv` | `build_panel_v2.py` | 8,355 cells: prop, sec_prop, total_prop, deaths/injuries (wind-record, water-record, all), vlocal, lnv, r_km, peak_precip_{ev,tr300,tr500,tr750}, temp_{ev,tr300,tr500,tr750}; `peak_precip`/`lnr`/`temp` default to the 500 km track window. |
| `hurdat2_storm_metrics.csv` | `build_storm_metrics.py` | per-storm name, year, peak wind. |
| `results.json` | `regenerate_results.py`, then blocks appended by `attribution_extras.py`, `wind_robustness.py` and `fitted_robustness.py` | every reported estimate; `unrounded` holds the regression-table estimates to six decimals. |
| `county_percapita.csv`, `county_percapita_fitted.csv`, `storm_totals.csv`, `total_damage_cells.csv` | `regenerate_results.py`, `fitted_robustness.py` | map and figure inputs. |

`episode_hurdat2_crosswalk.csv` (Storm Events EPISODE_ID → HURDAT2 storm_id, built by the
episode-level narrative matcher that shares `remnant_recovery.extract_storm_name`) is bundled in
`data/`; it matches 96% of tropical-cyclone episodes and 99% of event records (>99.9% of their damage).

`reference/` holds the copies of the derived files that the manuscript was built from.
