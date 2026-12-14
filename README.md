# Replication package — *Historical warming already accounts for about one-sixth of U.S. hurricane damage*

Knittel & Wolfram. This package regenerates every number, table, and figure in the manuscript
from public raw inputs through a single source-of-truth pipeline: raw NOAA Storm Events bulk
files → event and event-by-county tables → county-by-storm panel (with hazards from HURDAT2
tracks and area-weighted ERA5) → `results.json` → tables, figures, and a consistency gate that
fails if the manuscript disagrees with `results.json`.

Version: 2026-12-13.

## What's here

```
code/                          all build, analysis and figure scripts (path-portable)
  build_zone_county_weights.py NWS zone shapefile ∩ Census counties × 2019 pop -> zone_county_popweight_crosswalk.csv
  build_extract.py             raw Storm Events -> storm_events_1996_2025.csv (events) + event_county.csv (geocoded, apportioned)
  build_remnant_candidates.py  out-of-episode surge/flood records -> details_remnant_candidates.csv (for the recovery matcher)
  build_panel_v2.py            county x storm panel: outcomes, track wind, ERA5 rainfall/temperature windows
  build_storm_metrics.py       HURDAT2 per-storm metrics (names, peak wind) for figures
  build_hurdat2.py             NHC HURDAT2 text -> hurdat2_tracks.csv (parsed file is bundled; script is for provenance)
  era5_county_daily.py         ERA5 hourly GRIB (yearly zips) -> area-weighted county-day CSV.gz, one year at a time, resumable
  build_era5_cell_weights.py   0.25-degree ERA5 cells ∩ counties -> era5_county_cell_weights.csv (bundled)
  assemble_era5.py             per-year county-day files -> era5_county_daily_areaweighted_1996_2026.parquet
  regenerate_results.py        SINGLE SOURCE OF TRUTH -> results.json, county_percapita.csv, storm_totals.csv, total_damage_cells.csv
  remnant_recovery.py          out-of-episode named-storm water recovery (Sandy, Irene, ...), called by regenerate_results.py
  attribution_extras.py        storm-cluster bootstrap interval for the attributable share (fixed seed), the share without
                               Hurricane Harvey (elasticities fixed and re-estimated), six-decimal elasticities, estimation-sample
                               counts, zero-damage share, the regression in logs, the share under alternative climate
                               inputs (rainfall scaling, human-induced warming) and its split by physical driver, and
                               leave-one-storm-out predictions -> appended to results.json; heldout_storm_predictions.csv
  wind_robustness.py           intensity-rule and sample robustness of the wind elasticity (Table S1) and the six-decimal
                               wind-field grid -> appended to results.json
  fitted_robustness.py         two-channel fitted-value allocation (Fig. S5) -> county_percapita_fitted.csv, results.json
  track_panels9.py             two-channel attributable damage along nine storm tracks (Fig. S6)
  fig_heldout_storms.py        held-out storm-level prediction, wind-only vs two-channel (new main-text figure)
  makefigs.py, heatmap.py, fig_humanharm.py, fig_county_map*.py     the remaining figures (all read results.json)
  pf_compat.py                 county fixed effects from a pyfixest model, for old and new pyfixest releases
  check_consistency.py         gate: every table cell and headline number in the .tex vs results.json
  wind_densification_convergence.py             optional exhibit (track densification step)
data/                          bundled inputs (see DATA.md); two large inputs are supplied separately
reference/                     the outputs the manuscript was built from (results.json, panel, crosswalk, figures)
manuscript/                    LaTeX source (main text, Methods and Supplementary Information in one file) + bibliography
requirements.txt               Python dependencies
run_all.sh                     one-command driver (build layer -> estimation -> figures -> consistency gate)
DATA.md                        provenance of every data file and how to obtain the two large inputs
```

## How paths work

Every script resolves two locations from environment variables:

* `HURR_DATA` — where the inputs live (default `./data`)
* `HURR_OUT`  — where every generated file is written (default `./out`)

Derived files are looked up output-first: a script prefers the copy the current run built in
`HURR_OUT` and falls back to `HURR_DATA` (this is how the bundled `reference/` files can be used
without rebuilding — copy them into `data/`).

## Running

```bash
pip install -r requirements.txt            # Python 3.11+, pyfixest, geopandas, pyarrow, matplotlib
# supply the two large inputs (DATA.md): raw Storm Events bulk files and the ERA5 county-day parquet
bash run_all.sh                            # roughly an hour: the build layer dominates (1.8M raw events, 1.9M event-county rows)
```

The steps after `regenerate_results.py` take about three minutes, one of them for the bootstrap
(400 storm resamples, seed 20261213, both channel functions re-estimated on each).

`run_all.sh` ends with `check_consistency.py`, which exits non-zero if any regression-table cell, attribution cell, state row, or
headline number in the manuscript differs from the freshly written `results.json`. The bundled
`reference/results.json` is the file the current manuscript was checked against.

To rebuild the ERA5 input from the hourly reanalysis (only if you do not have the parquet):

```bash
python code/build_era5_cell_weights.py --counties data/cb_2018_us_county_500k.shp --out data/era5_county_cell_weights.csv
for y in $(seq 1996 2026); do   # each yearly zip is streamed GRIB-message by message; resumable via --work/--budget
  python code/era5_county_daily.py --zip era5_single_levels_$y.zip --year $y --weights data/era5_county_cell_weights.csv --out era5_years --work era5_work --budget 100000
done
python code/assemble_era5.py --src era5_years --out data/era5_county_daily_areaweighted_1996_2026.parquet
```

## The data layer

**Geocoding.** Every hurricane / tropical-storm record in Storm Events is coded to an NWS forecast
`zone`, and zone codes are not stable over time. A crosswalk keyed to current zone codes cannot place
records filed under a historical code; in this record that is $99 bn of tropical-cyclone damage,
including the core of Katrina (Orleans, St. Bernard, St. Tammany; Hancock, Harrison), Ivan's Escambia,
Laura's Calcasieu and Charley's Charlotte. `build_extract.py` places every zone record by one of three
rules and records the rule in `geo_source`:

| `geo_source` | rule | share of TC episode damage |
|---|---|---|
| `county` | county-coded record | 19% |
| `zone_popweight` | current zone code with a compatible zone name → apportioned to the zone's counties by population (`build_zone_county_weights.py`) | 51% |
| `zone_name` | historical/renumbered zone → the zone's name matched to county names in the state (exact, qualifier-stripped, containment), split equally | 30% |
| `zone_code_unverified` | code exists but name could not be reconciled; placed by code, flagged | 0.1% |

Deaths and injuries on zone records are apportioned with the same weights, so county casualties are
**expected** (fractional) counts; PPML handles them exactly. Territories (PR, VI, AS, GU, MP) and
marine zones are excluded by NOAA's own state codes; Pacific storms and Hawaii/Alaska are excluded.

**Events, not day rows.** The build works from NOAA's per-event bulk files, so each event's damage
figure enters once, so multi-day floods and death counts are not inflated by summing repeated day rows.

**Hazards.** Wind: HURDAT2 best track, densified to 10 km, nearest approach to the population-weighted
county centroid, modified-Rankine decay (R_max 50 km, α 0.6). Rainfall and temperature: area-weighted
ERA5 county-day fields (every grid cell a county intersects, weighted by intersected area) over the
*track window* — days the storm centre is within 500 km of the county, always including the
nearest-approach day ±1, plus one trailing day. 300/750 km and the legacy event window are carried as
robustness columns (`lnr_tr300`, `lnr_tr750`, `lnr_ev`).

**Total damage.** Surge/flood/tornado records sharing a NOAA episode with a matched cyclone record are
attributed to that storm (`sec_prop`). Cells with only such records still receive track wind and
window rainfall and enter estimation (the water channel with their water damage, the wind channel with
zero wind-coded damage); `results.json['table2_total_windrecord_only']` gives the pooled regression without them.

**Out-of-episode recovery.** `remnant_recovery.py` recovers named-storm water NOAA filed under a
separate episode (Sandy's NJ/NY surge, Irene's Vermont flooding) by reading the storm name from
narratives, with a 14-day post-lifetime date screen and an interior-West geographic screen. These
cells enter the damage base, attribution and maps only, never estimation.

## What each output is

| File (in `HURR_OUT`) | Produced by | Used by |
|---|---|---|
| `zone_county_popweight_crosswalk.csv` | build_zone_county_weights | build_extract |
| `storm_events_1996_2025.csv` (1.5 GB), `event_county.csv` (230 MB) | build_extract | build_panel_v2, build_remnant_candidates, remnant_recovery, regenerate_results |
| `details_remnant_candidates.csv` | build_remnant_candidates | remnant_recovery (writes `remnant_matched.csv` cache) |
| `county_storm_panel_v2.csv` | build_panel_v2 | everything downstream |
| `results.json`, `county_percapita.csv`, `storm_totals.csv`, `total_damage_cells.csv` | regenerate_results | figures, check_consistency, manuscript |
| `results.json` blocks `attribution_bootstrap`, `harvey_excluded`, `elasticities_unrounded`, `estimation_samples`, `channel_decomposition`, `zero_damage`, `log_regression`, `episode_crosswalk`, `counterfactual_sensitivity`, `heldout_storms`; `heldout_storm_predictions.csv` | attribution_extras | Table 2, text, figures, check_consistency |
| `results.json` blocks `wind_intensity_rules`, `windgrid_unrounded` | wind_robustness | Table S1, Fig. S1, check_consistency |
| `results.json` block `robustness_fitted`, `county_percapita_fitted.csv` | fitted_robustness | Methods, Fig. S5 |
| `fig_*.pdf` | figure scripts | manuscript |

## Notes

* `results.json` is the single source of truth: figure scripts read estimates from it, so a figure
  can never silently disagree with a table; `check_consistency.py` extends the same guarantee to the .tex.
* Rounding. `results.json` carries each coefficient to three decimals, and rounding those again to two can
  land on the wrong side (the wind elasticity is 3.3646: 3.365 at three decimals, 3.36 at two, not 3.37).
  `regenerate_results.py` therefore also writes every regression-table estimate to six decimals (`unrounded`),
  as do `attribution_extras.py` (channel elasticities) and `wind_robustness.py` (Table S1 rows, wind-field grid).
  Figure labels and the consistency gate round once, from those.
* The attributable shares themselves are computed, as before, from the three-decimal elasticities.
* Negative-binomial with county fixed effects does not converge (incidental parameters); not reported.
* The ERA5 reanalysis underestimates the most extreme convective rainfall (Harvey, Harris County:
  421 mm vs ~1,000 mm observed); a gauge-based gridded product (PRISM) is the planned robustness check.
* Tested on Python 3.11 (Linux) with pandas 3.0, pyfixest 0.60, pyarrow 25, geopandas 1.1, and on Python 3.13
  with pandas 3.0.5, pyfixest 0.70.1, statsmodels 0.15.0 and geopandas 1.2.1; both give the same `results.json`
  (pyfixest 0.70 changed the format of `fixef()`; `pf_compat.py` reads both).

## Status of this build (2026-12-13)

* Run on 2026-12-13 from the raw NCEI Storm Events files (compilation `c20260323`): `build_zone_county_weights.py`,
  `build_extract.py` (1,780,611 events; 1,924,525 event-county rows), the recovery-candidate build,
  `regenerate_results.py`, and every later step of `run_all.sh`, ending with `check_consistency.py`, which passes
  against `manuscript/`. `reference/` holds the outputs of that run.
* `regenerate_results.py` reproduces every block of the previous `results.json` exactly. This build adds two blocks
  to it (`unrounded`, `water_channel_composition`); the three downstream scripts append the rest.
* Not re-run: `build_panel_v2.py`, which needs the ERA5 county-day parquet. The shipped
  `reference/county_storm_panel_v2.csv`, byte-identical to the panel built on 2026-11-06, stood in for its output.
