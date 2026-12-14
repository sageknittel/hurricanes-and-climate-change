#!/usr/bin/env python3
"""
attribution_extras.py -- uncertainty and sensitivity of the attributable share, and the reported
quantities that regenerate_results.py does not write. Run it after regenerate_results.py; it
appends these blocks to results.json:

  attribution_bootstrap   storm-cluster bootstrap interval for the two-channel attributable
                          share (Table 2). Storms are resampled with replacement, both channel
                          functions are re-estimated on each resample, and the share is
                          recomputed on the observed damage record. The seed is fixed.
  harvey_excluded         the share without Hurricane Harvey, (a) holding the elasticities at
                          their full-sample values and (b) re-estimating them without Harvey.
  estimation_samples      cells and counties in the wind- and water-channel regressions.
  channel_decomposition   wind-channel share of the attributable total, by intensity sensitivity.
  zero_damage             share of cells with zero wind-coded damage.
  log_regression          the wind-channel regression in logs, on cells with positive damage.
  elasticities_unrounded  the channel and pooled elasticities to six decimals. The table entries
                          written by regenerate_results.py are rounded to three; rounding those
                          again to two can land on the wrong side (3.3646 -> 3.365 -> 3.37), so
                          text, figures and the consistency gate round once, from these.
  episode_crosswalk       share of tropical-cyclone episodes matched to a HURDAT2 storm.
  counterfactual_sensitivity  the share across rainfall scalings and intensity sensitivities, with
                          observed-year and with human-induced warming, and the split of the central
                          share between the wind-speed and rainfall changes (Table 2, text).
  surge_excluded          the share with surge losses kept in the base but given no attributable share,
                          and the water channel's rainfall elasticity on freshwater and on surge losses (footnote).
  heldout_storms          leave-one-storm-out predictions of each storm's losses by a wind-only and the
                          two-channel loss function (new figure); also writes heldout_storm_predictions.csv.

Inputs, all produced by the pipeline: county_storm_panel_v2.csv, storm_totals.csv and
results.json (HURR_OUT); dT_by_year.csv, CenPop2010_Mean_CO.txt, episode_hurdat2_crosswalk.csv and the
igcc_2024/ human-induced warming files (HURR_DATA).

The attribution base is the one regenerate_results.py uses: every panel cell's wind-coded and
water damage, plus the out-of-episode water recovered for each storm. storm_totals.csv holds
that base by storm, so recovered water by storm is the storm's base total minus its panel total.
Recovered water is repriced through the water channel, whose attributable fraction depends only
on the storm's year, so storm-level recovery is all the share needs.
"""
import os as _os, sys as _sys, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pyfixest as pf
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from pf_compat import county_effects

def _dir(v): return v if v.endswith(("/", "\\")) else v + "/"
U = _dir(_os.environ.get("HURR_DATA", "/mnt/user-data/uploads/"))
O = _dir(_os.environ.get("HURR_OUT", "/mnt/user-data/outputs/"))
def _in(n): return O + n if _os.path.exists(O + n) else U + n   # derived file: prefer the one this run built

SEED, N_BOOT = 20261213, 400          # bootstrap seed and number of storm resamples
S_R = 0.07                            # rainfall sensitivity per degree C (Clausius-Clapeyron)
S_V = [0.01, 0.025, 0.05]             # intensity sensitivities reported in Table 2
HARVEY = "AL092017"

# ---------------------------------------------------------------- load (mirrors regenerate_results.py)
RES = json.load(open(O + "results.json"))
panel = pd.read_csv(_in("county_storm_panel_v2.csv"))
_cen = pd.read_csv(U + "CenPop2010_Mean_CO.txt", encoding="latin-1")
panel = panel[panel.fips.isin(set((_cen.STATEFP * 1000 + _cen.COUNTYFP).astype(int)))].copy()
panel["lnr"] = panel.lnr_tr500
dT = pd.read_csv(U + "dT_by_year.csv"); dTmap = dict(zip(dT.Year, dT.dT))
panel["dTs"] = panel.storm_id.str[4:8].astype(int).map(dTmap)

cells = panel[["storm_id", "dTs"]].copy()
cells["wind"] = panel.prop.fillna(0).values; cells["water"] = panel.sec_prop.fillna(0).values

st = pd.read_csv(O + "storm_totals.csv")
rec = st.merge(cells.assign(panel_total=cells.wind + cells.water).groupby("storm_id").panel_total.sum().reset_index(), on="storm_id", how="left").fillna({"panel_total": 0.0})
rec["water"] = (rec.base_total_2025usd - rec.panel_total).clip(lower=0.0)
rec["dTs"] = rec.storm_id.str[4:8].astype(int).map(dTmap)
rec = rec.dropna(subset=["dTs"])[["storm_id", "dTs", "water"]]
assert abs(rec.water.sum() / 1e9 - RES["recovery"]["recovered_bn"]) < 0.06, "recovered water does not match results.json"

def fractions(bV, gR, dW, sV, dTs):
    """Attributable fractions of the wind channel and the water channel at warming dTs."""
    return 1 - (1 + sV * dTs) ** (-bV) * (1 + S_R * dTs) ** (-gR), 1 - (1 + S_R * dTs) ** (-dW)

def share(bV, gR, dW, sV, c=cells, r=rec, parts=False):
    fw, fx = fractions(bV, gR, dW, sV, c.dTs); _, fr = fractions(bV, gR, dW, sV, r.dTs)
    a_wind = float((c.wind * fw).sum()); a_water = float((c.water * fx).sum() + (r.water * fr).sum())
    base = float(c.wind.sum() + c.water.sum() + r.water.sum())
    return (a_wind / base, a_water / base) if parts else (a_wind + a_water) / base

def fit_channels(df, vcov):
    mw = pf.fepois("prop ~ lnv + lnr | fips", data=df, vcov=vcov)
    mx = pf.fepois("sec_prop ~ lnr | fips", data=df, vcov=vcov)
    return mw, mx

CL = {"CRV1": "storm_id"}
key = lambda sV: f"{sV:.3f}"

# ---------------------------------------------------------------- full-sample fits: must reproduce results.json
mw, mx = fit_channels(panel, CL)
bV, gR, dW = (round(float(mw.coef()["lnv"]), 3), round(float(mw.coef()["lnr"]), 3), round(float(mx.coef()["lnr"]), 3))
assert [bV, gR] == [RES["table2_wind"]["lnv"][0], RES["table2_wind"]["lnr"][0]] and dW == RES["table2_water"]["lnr"][0], \
    "channel elasticities differ from results.json"
for sV in S_V:
    assert round(share(bV, gR, dW, sV), 3) == RES["table5"][key(sV)]["share"], "attributable share differs from results.json"
print(f"full sample: beta {bV:.3f}, gamma {gR:.3f}, delta {dW:.3f}; shares " + ", ".join(f"{share(bV, gR, dW, s):.4f}" for s in S_V))

mt = pf.fepois("total_prop ~ lnv + lnr | fips", data=panel, vcov=CL)      # pooled regression (the misspecified column of Table 1)
assert [round(float(mt.coef()[k]), 3) for k in ("lnv", "lnr")] == [RES["table2_total"]["lnv"][0], RES["table2_total"]["lnr"][0]], \
    "pooled elasticities differ from results.json"
_pair = lambda m, k: [round(float(m.coef()[k]), 6), round(float(m.se()[k]), 6)]
RES["elasticities_unrounded"] = dict(
    note="[estimate, storm-clustered s.e.] to six decimals; use these, not the three-decimal table entries, when rounding to two decimals",
    wind=dict(lnv=_pair(mw, "lnv"), lnr=_pair(mw, "lnr")), water=dict(lnr=_pair(mx, "lnr")),
    pooled=dict(lnv=_pair(mt, "lnv"), lnr=_pair(mt, "lnr")))
_xw = pd.read_csv(U + "episode_hurdat2_crosswalk.csv", usecols=["EPISODE_ID", "basin_guess", "storm_id"])
_al = _xw[_xw.basin_guess == "AL"]
RES["episode_crosswalk"] = dict(
    note="tropical-cyclone episodes in Storm Events matched by name to a HURDAT2 storm",
    episodes=int(len(_xw)), matched_share=round(float(_xw.storm_id.notna().mean()), 3),
    atlantic_episodes=int(len(_al)), atlantic_matched_share=round(float(_al.storm_id.notna().mean()), 3))

RES["estimation_samples"] = dict(
    wind=dict(N=int(mw._N), counties=len(county_effects(mw))),
    water=dict(N=int(mx._N), counties=len(county_effects(mx))))
RES["channel_decomposition"] = {key(sV): dict(zip(("wind_share_of_attributable", "water_share_of_attributable"),
    [round(x / sum(share(bV, gR, dW, sV, parts=True)), 3) for x in share(bV, gR, dW, sV, parts=True)])) for sV in S_V}
RES["zero_damage"] = dict(
    note="share of county-by-storm cells with zero wind-coded property damage",
    all_cells=round(float((panel.prop == 0).mean()), 3), n_all_cells=int(len(panel)),
    wind_record_cells=round(float((panel.prop[panel.has_wind_record.astype(bool)] == 0).mean()), 3),
    n_wind_record_cells=int(panel.has_wind_record.astype(bool).sum()),
    zero_total_damage_all_cells=round(float((panel.total_prop == 0).mean()), 3))

# ---------------------------------------------------------------- the same regression in logs
pos = panel[panel.prop > 0].copy(); pos["ln_prop"] = np.log(pos.prop)
ml = pf.feols("ln_prop ~ lnv + lnr | fips", data=pos, vcov=CL)
RES["log_regression"] = dict(
    note="OLS of log wind-coded damage on log wind and log rainfall, county fixed effects, cells with positive damage; storm-clustered s.e.",
    lnv=[round(float(ml.coef()["lnv"]), 3), round(float(ml.se()["lnv"]), 3)],
    lnr=[round(float(ml.coef()["lnr"]), 3), round(float(ml.se()["lnr"]), 3)], N=int(ml._N), n_positive_cells=int(len(pos)))
print(f"log regression: wind {RES['log_regression']['lnv']}, rain {RES['log_regression']['lnr']}, N {RES['log_regression']['N']}")

# ---------------------------------------------------------------- Hurricane Harvey excluded
cx, rx, px = cells[cells.storm_id != HARVEY], rec[rec.storm_id != HARVEY], panel[panel.storm_id != HARVEY]
mwx, mxx = fit_channels(px, CL)
bVx, gRx, dWx = (round(float(mwx.coef()["lnv"]), 3), round(float(mwx.coef()["lnr"]), 3), round(float(mxx.coef()["lnr"]), 3))
RES["harvey_excluded"] = dict(
    note="two-channel attributable share with Hurricane Harvey's cells and recovered water removed from the damage record",
    elasticities_fixed={key(sV): round(share(bV, gR, dW, sV, cx, rx), 3) for sV in S_V},
    elasticities_reestimated={key(sV): round(share(bVx, gRx, dWx, sV, cx, rx), 3) for sV in S_V},
    reestimated=dict(wind_lnv=[bVx, round(float(mwx.se()["lnv"]), 3)], wind_lnr=[gRx, round(float(mwx.se()["lnr"]), 3)],
                     water_lnr=[dWx, round(float(mxx.se()["lnr"]), 3)], N_wind=int(mwx._N), N_water=int(mxx._N)))
print("excluding Harvey: fixed", RES["harvey_excluded"]["elasticities_fixed"], "| re-estimated", RES["harvey_excluded"]["elasticities_reestimated"],
      f"(beta {bVx}, gamma {gRx}, delta {dWx})")

# ---------------------------------------------------------------- storm-cluster bootstrap
storms = np.array(sorted(panel.storm_id.unique()))
groups = {s: g for s, g in panel.groupby("storm_id")}
rng = np.random.default_rng(SEED)
draws, failed, t0 = [], 0, time.time()
for b in range(N_BOOT):
    pick = rng.choice(storms, size=len(storms), replace=True)
    bs = pd.concat([groups[s].assign(boot_cluster=j) for j, s in enumerate(pick)], ignore_index=True)
    try:
        m1, m2 = fit_channels(bs, "iid")           # point estimates only; the interval comes from the resampling
        est = (float(m1.coef()["lnv"]), float(m1.coef()["lnr"]), float(m2.coef()["lnr"]))
    except Exception:
        failed += 1; continue
    draws.append(est + tuple(share(*est, sV) for sV in S_V))
draws = np.array(draws)
ci = {key(sV): [round(float(np.percentile(draws[:, 3 + i], 2.5)), 3), round(float(np.percentile(draws[:, 3 + i], 97.5)), 3)] for i, sV in enumerate(S_V)}
RES["attribution_bootstrap"] = dict(
    note="storm-cluster bootstrap: storms resampled with replacement, both channel functions re-estimated, share recomputed on the observed damage record; percentile interval",
    seed=SEED, replications=N_BOOT, replications_used=int(len(draws)), storms=int(len(storms)), ci95=ci,
    elasticity_ci95=dict(wind_lnv=[round(float(np.percentile(draws[:, 0], q)), 2) for q in (2.5, 97.5)],
                         wind_lnr=[round(float(np.percentile(draws[:, 1], q)), 2) for q in (2.5, 97.5)],
                         water_lnr=[round(float(np.percentile(draws[:, 2], q)), 2) for q in (2.5, 97.5)]))
print(f"bootstrap: {len(draws)} of {N_BOOT} resamples used ({failed} failed), {time.time() - t0:.0f} s; 95% interval of the share:",
      {k: [f"{100 * a:.1f}%", f"{100 * b:.1f}%"] for k, (a, b) in ci.items()})

# ---------------------------------------------------------------- the counterfactual's climate inputs
# Table 2's added rows: the rainfall scaling s_R varied with s_V, no change in wind speed (s_V = 0), and
# human-induced rather than observed warming. Human-induced warming is the mean of the three central
# (p50) estimates of the Indicators of Global Climate Change 2024 (Forster et al. 2025; Walsh, Gillett
# and Ribes methods), 1850-1900 baseline, with the assessment's 2025 extrapolation (1.41 C) for 2025.
_ig = U + "igcc_2024/"
_hum = pd.concat([pd.read_csv(_ig + f"{m}_GMST_timeseries.csv").assign(year=lambda t: t.time.astype(int)).set_index("year").anthropogenic_p50
                  for m in ("Walsh", "Gillett", "Ribes")], axis=1).mean(axis=1)
dThum = _hum.to_dict()
_ext = pd.read_csv(_ig + "Assessment-Extrapolation-2025_GMST_headlines.csv")
dThum[2025] = float(_ext.loc[_ext.time == 2025.5, "anthropogenic_p50"].iloc[0])

def share_cf(bV, gR, dW, sV, sR, dTmap):
    """Attributable share with rainfall scaling sR and warming dTmap[year]; same base and channels as share()."""
    dc = cells.storm_id.str[4:8].astype(int).map(dTmap); dr = rec.storm_id.str[4:8].astype(int).map(dTmap)
    fw = 1 - (1 + sV * dc) ** (-bV) * (1 + sR * dc) ** (-gR)
    fx = 1 - (1 + sR * dc) ** (-dW); fr = 1 - (1 + sR * dr) ** (-dW)
    a = float((cells.wind * fw).sum() + (cells.water * fx).sum() + (rec.water * fr).sum())
    return a / float(cells.wind.sum() + cells.water.sum() + rec.water.sum())

assert all(abs(share_cf(bV, gR, dW, sV, S_R, dTmap) - share(bV, gR, dW, sV)) < 1e-12 for sV in S_V), "share_cf does not reproduce share()"
_SR, _SV = (0.0, 0.05, 0.07, 0.10), (0.0, 0.01, 0.025, 0.05)
_c = share(bV, gR, dW, 0.025); _w = share_cf(bV, gR, dW, 0.025, 0.0, dTmap); _r = share_cf(bV, gR, dW, 0.0, S_R, dTmap)
RES["counterfactual_sensitivity"] = dict(
    note="attributable share (six decimals, so that a percentage rounds once) by rainfall scaling s_R (rows) and intensity sensitivity s_V (columns), with observed-year warming "
         "and with human-induced warming (IGCC 2024 multi-method mean); s_R = 0 is wind speed alone, s_V = 0 rainfall alone",
    observed={f"{sR:.3f}": {f"{sV:.3f}": round(share_cf(bV, gR, dW, sV, sR, dTmap), 6) for sV in _SV} for sR in _SR},
    human_induced={f"{sR:.3f}": {f"{sV:.3f}": round(share_cf(bV, gR, dW, sV, sR, dThum), 6) for sV in _SV} for sR in _SR},
    human_induced_warming_2024=round(float(dThum[2024]), 3),
    driver_decomposition=dict(note="central inputs; each driver switched on alone", total=round(_c, 6),
        wind_speed_alone=round(_w, 6), rainfall_alone=round(_r, 6), interaction=round(_c - _w - _r, 6),
        wind_speed_share=round(_w / _c, 3), rainfall_share=round(_r / _c, 3)))
print("rainfall alone {:.1%}, wind speed alone {:.1%} of the central share; human-induced warming: {}".format(
    _r / _c, _w / _c, {k: round(v, 4) for k, v in RES["counterfactual_sensitivity"]["human_induced"][f"{S_R:.3f}"].items()}))

# ---------------------------------------------------------------- held-out, storm by storm
# Each storm is dropped in turn, the loss functions are re-estimated on the other storms, and the dropped
# storm's losses (wind-coded plus same-episode water, the estimation panel's total) are predicted from the
# re-estimated coefficients and county effects. Wind-only: total loss on log wind alone. Two-channel: the
# wind channel (log wind and log rainfall) plus the water channel (log rainfall). A county with no
# estimated effect because all its training losses are zero is predicted at zero; cells in counties that
# only the dropped storm struck cannot be predicted and are left out of both sides.
hp = panel.copy(); hp["wnd"] = hp.prop.fillna(0); hp["wat"] = hp.sec_prop.fillna(0); hp["tot"] = hp.wnd + hp.wat
def _pred(train, test, dep, rhs):
    m = pf.fepois(f"{dep} ~ {rhs} | fips", data=train, vcov="iid"); c = m.coef(); fe = test.fips.map(county_effects(m))
    return float(np.where(fe.notna(), np.exp(sum(c[k] * test[k] for k in c.index) + fe.fillna(0)), 0.0).sum())
_rows, t0 = [], time.time()
for s in sorted(hp.loc[hp.tot > 0, "storm_id"].unique()):
    tr = hp[hp.storm_id != s]; seen = set(tr.fips); te = hp[(hp.storm_id == s) & hp.fips.isin(seen)]
    _rows.append(dict(storm_id=s, recorded=float(te.tot.sum()), unseen_county_loss=float(hp[(hp.storm_id == s) & ~hp.fips.isin(seen)].tot.sum()),
                      wind_only=_pred(tr, te, "tot", "lnv") if len(te) else 0.0,
                      two_channel=(_pred(tr, te, "wnd", "lnv + lnr") + _pred(tr[tr.sec_prop.notna()], te, "wat", "lnr")) if len(te) else 0.0))
ho = pd.DataFrame(_rows); ho.to_csv(O + "heldout_storm_predictions.csv", index=False)
_big = ho[ho.recorded >= 1e9]
def _acc(k):
    e = np.abs(np.log(_big[k].clip(lower=1) / _big.recorded))
    return dict(median_error_factor=round(float(np.exp(np.median(e))), 2), within_factor_2=round(float((e < np.log(2)).mean()), 3),
                log_correlation=round(float(np.corrcoef(np.log(_big.recorded), np.log(_big[k].clip(lower=1)))[0, 1]), 3))
RES["heldout_storms"] = dict(
    note="leave-one-storm-out prediction of each storm's panel losses; accuracy over storms with at least $1 billion recorded",
    storms=int(len(ho)), storms_over_1bn=int(len(_big)), unseen_county_loss_bn=round(float(ho.unseen_county_loss.sum()) / 1e9, 2),
    wind_only=_acc("wind_only"), two_channel=_acc("two_channel"),
    named_bn={n: dict(recorded=round(float(r.recorded) / 1e9, 1), wind_only=round(float(r.wind_only) / 1e9, 1), two_channel=round(float(r.two_channel) / 1e9, 1))
              for n, sid in [("Harvey", "AL092017"), ("Katrina", "AL122005"), ("Ike", "AL092008"), ("Michael", "AL142018")]
              for r in ho[ho.storm_id == sid].itertuples()})
print(f"held out {len(ho)} storms in {time.time() - t0:.0f} s:", {k: RES["heldout_storms"][k] for k in ("wind_only", "two_channel")})

# ---------------------------------------------------------------- surge left unattributed (footnote)
# The alternative to repricing surge through rainfall: surge dollars stay in the base, none attributed.
# In-episode water is split by NOAA event type exactly as regenerate_results.py builds it (the split
# reproduces every cell's sec_prop); recovered out-of-episode water is split by each storm's matched
# records (remnant_matched.csv). Surge = Storm Surge/Tide, Coastal Flood (and High Surf among recovered).
SURGE = ["Storm Surge/Tide", "Coastal Flood", "High Surf"]
_ec = pd.read_csv(_in("event_county.csv"), low_memory=False, usecols=["episode_id", "event_type", "fips", "is_territory", "damage_property_2025usd"])
_xs = pd.read_csv(U + "episode_hurdat2_crosswalk.csv", usecols=["EPISODE_ID", "storm_id"]).rename(columns={"EPISODE_ID": "episode_id"}).dropna(subset=["storm_id"])
_wt = _ec[_ec.event_type.isin(["Storm Surge/Tide", "Coastal Flood", "Flood", "Flash Flood", "Tornado"]) & ~_ec.is_territory].merge(_xs, on="episode_id") \
         .merge(panel[["storm_id", "fips"]], on=["storm_id", "fips"])
_wt["surge"] = np.where(_wt.event_type.isin(SURGE), _wt.damage_property_2025usd, 0.0)
_wt["fresh"] = np.where(_wt.event_type.isin(["Flood", "Flash Flood"]), _wt.damage_property_2025usd, 0.0)
_cs = panel[["storm_id", "fips", "sec_prop"]].merge(_wt.groupby(["storm_id", "fips"]).agg(w=("damage_property_2025usd", "sum"), surge=("surge", "sum"), fresh=("fresh", "sum")).reset_index(),
                                                     on=["storm_id", "fips"], how="left").fillna({"w": 0.0, "surge": 0.0, "fresh": 0.0})
assert np.allclose(_cs.w, _cs.sec_prop.fillna(0), atol=1.0), "event-type split does not reproduce sec_prop"
cells_s = cells.assign(surge=_cs.surge.values, nonsurge=cells.water.values - _cs.surge.values)
_rm = pd.read_csv(_in("remnant_matched.csv"), low_memory=False, usecols=["storm_id", "event_type", "damage_property_2025usd"])
_rf = _rm.assign(s=np.where(_rm.event_type.isin(SURGE), _rm.damage_property_2025usd, 0.0)).groupby("storm_id").agg(s=("s", "sum"), t=("damage_property_2025usd", "sum"))
rec_s = rec.assign(surge=rec.water * rec.storm_id.map(_rf.s / _rf.t).fillna(0.0)); rec_s["nonsurge"] = rec_s.water - rec_s.surge
def share_nosurge(bV, gR, dW, sV):
    fw, fx = fractions(bV, gR, dW, sV, cells_s.dTs); _, fr = fractions(bV, gR, dW, sV, rec_s.dTs)
    a = float((cells_s.wind * fw).sum() + (cells_s.nonsurge * fx).sum() + (rec_s.nonsurge * fr).sum())
    return a / float(cells_s.wind.sum() + cells_s.water.sum() + rec_s.water.sum())
_m = panel.sec_prop.notna().values
_pw = panel[_m].assign(surge=_cs.surge.values[_m], fresh=_cs.fresh.values[_m])   # freshwater = Flood and Flash Flood records
_mf = pf.fepois("fresh ~ lnr | fips", data=_pw, vcov=CL); _ms = pf.fepois("surge ~ lnr | fips", data=_pw, vcov=CL)
_base = float(cells.wind.sum() + cells.water.sum() + rec.water.sum())
RES["surge_excluded"] = dict(
    note="surge losses kept in the damage base but given no attributable share; water channel otherwise as in Table 2",
    share={key(sV): round(share_nosurge(bV, gR, dW, sV), 6) for sV in S_V},
    surge_bn=round((float(cells_s.surge.sum()) + float(rec_s.surge.sum())) / 1e9, 1), base_bn=round(_base / 1e9, 1),
    surge_share_of_base=round((float(cells_s.surge.sum()) + float(rec_s.surge.sum())) / _base, 3),
    surge_in_episode_bn=round(float(cells_s.surge.sum()) / 1e9, 1), surge_recovered_bn=round(float(rec_s.surge.sum()) / 1e9, 1),
    sandy_recovered_surge_bn=round(float(rec_s.loc[rec_s.storm_id == "AL182012", "surge"].sum()) / 1e9, 1),
    water_on_rain_freshwater_only=[round(float(_mf.coef()["lnr"]), 6), round(float(_mf.se()["lnr"]), 6)],
    surge_on_rain=[round(float(_ms.coef()["lnr"]), 6), round(float(_ms.se()["lnr"]), 6)])
print("surge unattributed:", RES["surge_excluded"])

json.dump(RES, open(O + "results.json", "w"), indent=2)
print("appended to results.json: surge_excluded, elasticities_unrounded, episode_crosswalk, estimation_samples, channel_decomposition, zero_damage, log_regression, harvey_excluded, attribution_bootstrap, counterfactual_sensitivity, heldout_storms")
