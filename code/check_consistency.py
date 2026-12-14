#!/usr/bin/env python3
"""
check_consistency.py -- guard against the manuscript drifting from results.json.

results.json is the single source of truth. This script pulls the canonical numbers out of it and
checks the manuscript .tex for (a) whether each headline value appears verbatim, and (b) whether
every cell of the regression, attribution and state tables (tab:main, tab:harm, tab:compound,
tab:robust, tab:windrobust, tab:attrib, tab:state) matches what results.json implies.

Two-decimal values are rounded once, from the six-decimal estimates that attribution_extras.py and
wind_robustness.py write (elasticities_unrounded, wind_intensity_rules), where those exist. The
table entries written by regenerate_results.py carry three decimals; rounding those again can land
on the wrong side (3.3646 -> 3.365 -> 3.37).

Exit code is non-zero if any table cell or headline number disagrees, so it can gate a build
(run_all.sh calls it last).

Usage:  python code/check_consistency.py [path/to/results.json] [path/to/manuscript.tex]
"""
import json, re, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES  = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("HURR_OUT", os.path.join(ROOT, "data")), "results.json")
TEX  = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "manuscript", "hurricane_attribution_manuscript.tex")

r   = json.load(open(RES))
tex = open(TEX, encoding="utf-8").read()
problems, notes = [], []

def has(num, where=None):
    """True if `num` (a string) appears as a standalone number (in `where`, default whole tex)."""
    return re.search(r"(?<![\d.])" + re.escape(num) + r"(?![\d])", where if where is not None else tex) is not None

def block(label):
    m = re.search(r"\\label\{" + re.escape(label) + r"\}(.*?)\\end\{tabular\}", tex, re.S)
    return m.group(1) if m else None

def f2(x): return f"{x:.2f}"
def n_(x): return f"{x:,}".replace(",", "{,}")
def pct1(x): return f"{x*100:.1f}\\%"

# six-decimal estimates: regenerate_results.py writes them for every regression table ('unrounded');
# attribution_extras.py writes the channel elasticities ('elasticities_unrounded') for older results files
RAWR = r.get("unrounded", {})
UNR = r.get("elasticities_unrounded", {})
_CHANNEL = {"table2_wind": "wind", "table1_prop": "wind", "table2_water": "water", "table2_total": "pooled"}
def pair(key, k):
    if key in RAWR and k in RAWR[key]:
        return RAWR[key][k]
    ch = _CHANNEL.get(key)
    if ch in UNR and k in UNR[ch]:
        return UNR[ch][k]
    return r[key][k]

# ---------------------------------------------------------------- headline elasticities in prose
wind, wse = pair("table2_wind", "lnv"); rain = pair("table2_wind", "lnr")[0]
tot_b, tot_g = pair("table2_total", "lnv")[0], pair("table2_total", "lnr")[0]
for label, val in [("wind elasticity", f2(wind)), ("wind-channel gamma", f2(rain)),
                   ("pooled beta", f2(tot_b)), ("pooled gamma", f2(tot_g))]:
    if not has(val):
        problems.append(f"[elasticity] {label} {val} from results.json not found verbatim in tex")

# ---------------------------------------------------------------- warming dT
dt_true = r["state_percapita"]["damage_weighted_dT"]
if not has(f"{dt_true:.2f}"):
    problems.append(f"[dT] damage-weighted mean warming {dt_true:.2f} not found in tex")

# ---------------------------------------------------------------- regression tables: every cell
def check_cells(label, cells):
    b = block(label)
    if b is None:
        problems.append(f"[{label}] table block not found"); return
    for name, val in cells:
        if isinstance(val, tuple):            # (coefficient, s.e.): must appear together, as "coef (se)" with optional stars
            c, s = val
            pat = r"(?<![\d.])" + re.escape(c) + r"\$?(?:\\textsuperscript\{\*+\})?\s*\(" + re.escape(s) + r"\)"
            if not re.search(pat, b):
                problems.append(f"[{label}] expected cell {name} = {c} ({s}) not found")
            continue
        ok = has(val, b) if re.fullmatch(r"-?[\d.,{}]+", val) else (val in b)
        if not ok:
            problems.append(f"[{label}] expected cell {name} = {val} not found")

def coef_cells(key, prefix, regs=("lnv", "lnr")):
    out = []
    for k in regs:
        if k in r[key]:
            b, s = pair(key, k); out += [(f"{prefix} {k}", (f2(b), f2(s)))]
    out.append((f"{prefix} N", n_(r[key]["N"])))
    return out

check_cells("tab:main", coef_cells("table2_wind", "wind") + coef_cells("table2_water", "water", ("lnr",)) + coef_cells("table2_total", "pooled"))
check_cells("tab:harm", coef_cells("table1_prop", "prop") + coef_cells("table1_deaths", "deaths") + coef_cells("table1_injuries", "injuries"))
# the compound specification is tabulated for deaths and injuries only (property is discussed in Methods prose)
_cmp = []
for key in ["table4_deaths", "table4_injuries"]:
    if key in r: _cmp += coef_cells(key, key, ("lnv_c", "lnr_c", "temp_c", "wxr", "wxh"))
check_cells("tab:compound", _cmp)
t3 = r["table3"]; rob = []
for o in ["deaths", "injuries"]:
    for est in ["ppml", "poisson"]:
        for k in ["lnv", "lnr"]:
            b, s = RAWR.get("table3", {}).get(o, {}).get(est, {}).get(k) or t3[o][est][k]
            rob += [(f"{o} {est} {k}", (f2(b), f2(s)))]
check_cells("tab:robust", rob)

# intensity-reading rules and sample (wind_robustness.py)
if "wind_intensity_rules" in r:
    wr = []
    for row, v in r["wind_intensity_rules"].items():
        if isinstance(v, dict) and "lnv" in v:
            b, s = v["lnv"]; g, gs = v["lnr"]
            wr += [(f"{row} lnv", (f2(b), f2(s))), (f"{row} CI", f"[{b-1.96*s:.2f}, {b+1.96*s:.2f}]"),
                   (f"{row} lnr", (f2(g), f2(gs))), (f"{row} N", n_(v["N"]))]
    check_cells("tab:windrobust", wr)
else:
    notes.append("[tab:windrobust] not checked: results.json has no 'wind_intensity_rules' (run wind_robustness.py)")

# ---------------------------------------------------------------- tab:attrib (Table 2)
t5 = r["table5"]; ib = r["internal_base"]["lower_bound_bn_per_yr"]; att = []
for sv, c in t5.items():
    att += [(f"share s_V={sv}", pct1(c["share"])), (f"bn/yr s_V={sv}", f'{c["bn_per_yr"]:.1f}'),
            (f"per resident s_V={sv}", str(c["per_resident"])), (f"internal lower bound s_V={sv}", f'{ib[sv]:.1f}')]
if "attribution_bootstrap" in r:
    for sv, (lo, hi) in r["attribution_bootstrap"]["ci95"].items():
        att.append((f"bootstrap 95% interval s_V={sv}", f"[{round(100*lo)},\\,{round(100*hi)}]"))
    if not has(str(r["attribution_bootstrap"]["replications"])):
        notes.append(f'[prose] bootstrap replications {r["attribution_bootstrap"]["replications"]} not found in tex')
else:
    notes.append("[tab:attrib] bootstrap interval not checked: results.json has no 'attribution_bootstrap' (run attribution_extras.py)")
if "harvey_excluded" in r:
    for kind in ["elasticities_fixed", "elasticities_reestimated"]:
        for sv, x in r["harvey_excluded"][kind].items():
            att.append((f"excluding Harvey, {kind}, s_V={sv}", pct1(x)))
else:
    notes.append("[tab:attrib] Harvey-excluded rows not checked: results.json has no 'harvey_excluded' (run attribution_extras.py)")
if "counterfactual_sensitivity" in r:
    cs = r["counterfactual_sensitivity"]
    for sR in ["0.050", "0.100"]:
        for sv in t5:
            att.append((f"rainfall scaling {sR}, s_V={sv}", pct1(cs["observed"][sR][sv])))
    for sv in t5:
        att.append((f"human-induced warming, s_V={sv}", pct1(cs["human_induced"]["0.070"][sv])))
else:
    notes.append("[tab:attrib] climate-input rows not checked: results.json has no 'counterfactual_sensitivity' (run attribution_extras.py)")
check_cells("tab:attrib", att)

# ---------------------------------------------------------------- tab:state: re-derive and diff
st_block = block("tab:state")
if st_block is None:
    problems.append("[tab:state] table block not found")
else:
    rows = {m.group(1).strip(): (float(m.group(2).replace(",", "")), float(m.group(3)))
            for m in re.finditer(r"^([A-Za-z .]+?)\s*&\s*([\d.,]+)\s*&\s*([\d.]+)\s*\\\\", st_block, re.M)}
    for s in r["state_percapita"]["states"]:
        want_m, want_pc = round(s["attr_usd_per_yr"] / 1e6, 1), s["usd_per_capita"]
        if want_pc >= 1.0:
            if s["state"] not in rows:
                problems.append(f"[tab:state] {s['state']} (${want_pc:.2f}/res) missing from table")
            else:
                got_m, got_pc = rows[s["state"]]
                if abs(got_m - want_m) > 0.05 or abs(got_pc - want_pc) > 0.005:
                    problems.append(f"[tab:state] {s['state']}: tex {got_m}/{got_pc} vs results {want_m}/{want_pc}")
        elif s["state"] in rows:
            notes.append(f"[tab:state] {s['state']} shown although below $1/resident")
    with_dmg = [s["state"] for s in r["state_percapita"]["states"] if s["attr_usd_per_yr"] > 0]
    n_states = len(with_dmg) - ("District of Columbia" in with_dmg)
    want = f"{n_states} states" + (" and the District of Columbia" if "District of Columbia" in with_dmg else "")
    if want not in tex.replace("\n", " "):
        notes.append(f"[tab:state] caption should say attributable damage is recorded in {want}")

# ---------------------------------------------------------------- headline prose quantities
pr = r["panel"]; prose = [
    ("panel storms", str(pr["storms"])), ("panel counties", n_(pr["counties"])),
    ("wind-channel N", n_(r["table1_prop"]["N"])),
    ("central per-resident", str(t5["0.025"]["per_resident"])),
    ("recovered water bn", f'{r["recovery"]["recovered_bn"]:.1f}'),
    ("Saffir storms down", str(r["saffir_counterfactual"]["0.025"]["n_storms_down"])),
    ("human harm $M/yr", f'{r["human_harm_monetized"]["wind_rain"]["usd_m_per_yr"]:.0f}'),
    ("exposure interaction", f2(r["exposure_interaction"]["vxe"][0]))]
if "zero_damage" in r:
    prose.append(("zero-damage share, all cells", f'{round(100*r["zero_damage"]["all_cells"])}\\%'))
if "log_regression" in r:
    prose.append(("log-regression wind elasticity", f2(r["log_regression"]["lnv"][0])))
if "estimation_samples" in r:
    prose += [("wind-sample counties", str(r["estimation_samples"]["wind"]["counties"])),
              ("water-sample counties", str(r["estimation_samples"]["water"]["counties"])),
              ("water-channel N", n_(r["estimation_samples"]["water"]["N"]))]
if "attribution_bootstrap" in r:
    lo, hi = r["attribution_bootstrap"]["ci95"]["0.025"]
    prose.append(("bootstrap interval in prose", f"[{round(100*lo)}\\%,{round(100*hi)}\\%]"))
if "harvey_excluded" in r:
    prose += [("share excluding Harvey (fixed) in prose", pct1(r["harvey_excluded"]["elasticities_fixed"]["0.025"])),
              ("share excluding Harvey (re-estimated) in prose", pct1(r["harvey_excluded"]["elasticities_reestimated"]["0.025"])),
              ("water elasticity without Harvey", f2(r["harvey_excluded"]["reestimated"]["water_lnr"][0]))]
if "robustness_fitted" in r and "delta" in r["robustness_fitted"]:
    prose += [("fitted allocation: actual-weighted share", pct1(r["robustness_fitted"]["national_share_actual"])),
              ("fitted allocation: fitted-weighted share", pct1(r["robustness_fitted"]["national_share_fitted"]))]
if "episode_crosswalk" in r:
    prose.append(("Atlantic episodes matched", f'{round(100*r["episode_crosswalk"]["atlantic_matched_share"])}\\%'))
if "water_channel_composition" in r:
    wc = r["water_channel_composition"]
    prose += [("water channel: freshwater-flood share", f'{round(100*wc["freshwater_flood_share"])}\\%'),
              ("water channel: surge share", f'{round(100*wc["surge_share"])}\\%'),
              ("water channel: tornado share", f'{round(100*wc["tornado_share"])}\\%')]
if "counterfactual_sensitivity" in r:
    cs = r["counterfactual_sensitivity"]; dd = cs["driver_decomposition"]
    prose += [("rainfall alone (s_V = 0)", pct1(cs["observed"]["0.070"]["0.000"])),
              ("rainfall scaling 5% at central s_V", pct1(cs["observed"]["0.050"]["0.025"])),
              ("rainfall scaling 10% at central s_V", pct1(cs["observed"]["0.100"]["0.025"])),
              ("human-induced warming at central s_V", pct1(cs["human_induced"]["0.070"]["0.025"]))]
    if not (0.6 <= dd["rainfall_share"] <= 0.72 and 0.28 <= dd["wind_speed_share"] <= 0.38):
        notes.append(f'[prose] driver split is rainfall {dd["rainfall_share"]:.0%} / wind speed {dd["wind_speed_share"]:.0%}: check "two-thirds" and "one-third"')
if "surge_excluded" in r:
    se = r["surge_excluded"]
    prose += [(f"surge unattributed, s_V={sv}", f'{100*se["share"][sv]:.1f}') for sv in se["share"]]   # bare number: the range is written 10.4--17.6\\%
    prose += [("surge losses ($bn)", f'{se["surge_bn"]:.0f}'), ("damage base ($bn)", f'{se["base_bn"]:.0f}'),
              ("rainfall elasticity of freshwater losses", f2(se["water_on_rain_freshwater_only"][0])),
              ("rainfall elasticity of surge losses", f2(se["surge_on_rain"][0]))]
if "heldout_storms" in r:
    ho = r["heldout_storms"]
    prose += [("held-out median error, wind-only", f'{ho["wind_only"]["median_error_factor"]:.1f}'),
              ("held-out median error, two-channel", f'{ho["two_channel"]["median_error_factor"]:.1f}'),
              ("held-out within a factor of two, wind-only", f'{round(100*ho["wind_only"]["within_factor_2"])}\\%'),
              ("held-out within a factor of two, two-channel", f'{round(100*ho["two_channel"]["within_factor_2"])}\\%'),
              ("held-out storms over $1 billion", str(ho["storms_over_1bn"]))]
for label, val in prose:
    ok = has(val) if re.fullmatch(r"-?[\d.,{}]+", val) else (val in tex)
    if not ok:
        notes.append(f"[prose] {label} {val} not found in tex")

# ---------------------------------------------------------------- report
print("=" * 70); print("CONSISTENCY CHECK  (results.json  vs  manuscript.tex)"); print("=" * 70)
if problems:
    print(f"\n{len(problems)} BLOCKING issue(s):")
    for p in problems: print("  x", p)
else:
    print("\nNo blocking issues.")
if notes:
    print(f"\n{len(notes)} note(s) to review:")
    for n in notes: print("  -", n)
print()
sys.exit(1 if problems else 0)
