#!/usr/bin/env bash
# One-command replication driver. Reads inputs from $HURR_DATA, writes everything to $HURR_OUT.
#
# Before the first run, place the two large inputs that are not bundled (see DATA.md):
#   $HURR_DATA/raw/StormEvents_details-ftp_v1.0_d{1996..2025}_c*.csv.gz    (NOAA NCEI bulk files)
#   $HURR_DATA/era5_county_daily_areaweighted_1996_2026.parquet            (python code/assemble_era5.py ...)
set -euo pipefail
export HURR_DATA="${HURR_DATA:-./data}"
export HURR_OUT="${HURR_OUT:-./out}"
mkdir -p "$HURR_OUT"
echo ">> build layer 1/4: NWS zone -> county population weights"
python code/build_zone_county_weights.py
echo ">> build layer 2/4: raw Storm Events -> event table + event x county (geocoded, apportioned, 2025 USD)"
python code/build_extract.py
echo ">> build layer 3/4: out-of-episode water candidates for the recovery matcher"
python -c "import sys; sys.path.insert(0,'code'); import build_remnant_candidates as b; b.build_from_event_table()"
echo ">> build layer 4/4: county x storm estimation panel (tracks + area-weighted ERA5)"
python code/build_panel_v2.py
echo ">> storm metrics (needed by makefigs.py and wind_robustness.py)"
python code/build_storm_metrics.py
echo ">> estimation: every table -> results.json (single source of truth), county_percapita.csv, storm_totals.csv"
python code/regenerate_results.py
echo ">> bootstrap interval (fixed seed), Harvey-excluded shares, counterfactual sensitivities, held-out storm predictions, unrounded elasticities and remaining text quantities (appends to results.json)"
python code/attribution_extras.py
echo ">> wind intensity-rule robustness table and the unrounded wind-field grid (appends to results.json)"
python code/wind_robustness.py
echo ">> figures"
python code/makefigs.py
python code/heatmap.py
python code/fig_humanharm.py
python code/fig_county_map.py
python code/fig_county_map_internal.py
python code/fig_county_map_absolute.py
python code/fig_heldout_storms.py
echo ">> fitted-value robustness, two channels (appends results.json['robustness_fitted'])"
python code/fitted_robustness.py
echo ">> nine-storm track panels, two channels (Supplementary figure)"
python code/track_panels9.py
echo ">> consistency gate: manuscript vs results.json (fails if any table cell or headline number disagrees)"
python code/check_consistency.py "$HURR_OUT/results.json" manuscript/hurricane_attribution_manuscript.tex
echo ">> done. to build the manuscript: copy $HURR_OUT/fig_*.pdf into manuscript/ then"
echo "   cd manuscript && pdflatex hurricane_attribution_manuscript && bibtex hurricane_attribution_manuscript && pdflatex hurricane_attribution_manuscript && pdflatex hurricane_attribution_manuscript"
