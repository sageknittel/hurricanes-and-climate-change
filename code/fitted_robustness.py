"""
Fitted-value allocation (robustness exhibit), two channels.

The baseline weights each cell's attributable fractions by its reconstructed ACTUAL damage:
wind-coded damage times the wind-channel fraction plus water damage times the water-channel
fraction (Eq. 4). The alternative here weights by the damage the two estimated functions PREDICT:

    D_hat_wind  = exp(alpha_c^wind  + beta ln V + gamma ln R)
    D_hat_water = exp(alpha_c^water + delta ln R)

each with its own channel's county fixed effects. Under PPML each channel's fitted values sum to
its actual total within every county, so the reweighting leaves a county's damage unchanged and
only redistributes it among the storms that struck the county: away from the storms the functions
under-predict and toward those they over-predict. A county's attributable dollars change only
because those storms occurred in years with different warming and different wind-water mixes.

The comparison is made on the estimation samples. Out-of-episode recovered water (Sandy, Irene)
lies outside them and has no fitted value, so it is absent from the fitted allocation and its map.

Writes county_percapita_fitted.csv, fig_county_map_fitted.pdf and results.json['robustness_fitted'].
"""
import os as _os, sys as _sys
def _dir(v): return v if v.endswith(("/","\\")) else v+"/"
U=_dir(_os.environ.get("HURR_DATA","/mnt/user-data/uploads/"))
O=_dir(_os.environ.get("HURR_OUT","/mnt/user-data/outputs/"))
def _in(n): return O + n if _os.path.exists(O + n) else U + n   # derived file: prefer the one this run built

import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
import pyfixest as pf
_sys.path.insert(0,_os.path.dirname(_os.path.abspath(__file__)))
from pf_compat import county_effects

sV_c, sR_c, D0 = 0.025, 0.07, 35e9
R=json.load(open(O+"results.json"))

# ---------- panel and the two channel functions (same specifications as regenerate_results.py) ----------
panel=pd.read_csv(_in("county_storm_panel_v2.csv"))
tot=panel.dropna(subset=["lnv","lnr"]).copy()
tot["prop"]=tot.prop.fillna(0); tot["sec_prop"]=tot.sec_prop.fillna(0)
tot["year"]=tot.storm_id.str[4:8].astype(int)
dT=pd.read_csv(U+"dT_by_year.csv"); dTmap=dict(zip(dT.Year,dT.dT)); tot["dTs"]=tot.year.map(dTmap)

mw=pf.fepois("prop ~ lnv + lnr | fips", data=tot, vcov={"CRV1":"storm_id"})
mx=pf.fepois("sec_prop ~ lnr | fips",   data=tot, vcov={"CRV1":"storm_id"})
beta,gamma,delta=float(mw.coef()["lnv"]),float(mw.coef()["lnr"]),float(mx.coef()["lnr"])
assert [round(beta,3),round(gamma,3)]==[R["table2_wind"]["lnv"][0],R["table2_wind"]["lnr"][0]] and round(delta,3)==R["table2_water"]["lnr"][0], \
    "channel elasticities differ from results.json"
tot["a_wind"]=tot.fips.map(county_effects(mw)); tot["a_water"]=tot.fips.map(county_effects(mx))
in_w=tot.a_wind.notna(); in_x=tot.a_water.notna()               # cells in each channel's estimation sample

tot["f_wind"]=1-(1+sV_c*tot.dTs)**(-beta)*(1+sR_c*tot.dTs)**(-gamma)
tot["f_water"]=1-(1+sR_c*tot.dTs)**(-delta)
tot["act_wind"]=np.where(in_w,tot.prop,0.0);      tot["act_water"]=np.where(in_x,tot.sec_prop,0.0)
tot["fit_wind"]=np.where(in_w,np.exp(tot.a_wind+beta*tot.lnv+gamma*tot.lnr),0.0)
tot["fit_water"]=np.where(in_x,np.exp(tot.a_water+delta*tot.lnr),0.0)
tot["actual"]=tot.act_wind+tot.act_water;          tot["fitted"]=tot.fit_wind+tot.fit_water
tot["attr_actual"]=tot.act_wind*tot.f_wind+tot.act_water*tot.f_water
tot["attr_fitted"]=tot.fit_wind*tot.f_wind+tot.fit_water*tot.f_water
df=tot[in_w|in_x].copy()

# ---------- national share; PPML adding-up; storm-level fitted/actual ----------
sh_a=df.attr_actual.sum()/df.actual.sum(); sh_f=df.attr_fitted.sum()/df.fitted.sum()
print(f"beta={beta:.3f} gamma={gamma:.3f} delta={delta:.3f}  (wind sample {int(in_w.sum())} cells, water sample {int(in_x.sum())} cells)")
print(f"national attributable share:  ACTUAL-weighted {sh_a:.1%}   FITTED-weighted {sh_f:.1%}")
print(f"30-yr base in sample ($bn):   wind actual {df.act_wind.sum()/1e9:.1f} / fitted {df.fit_wind.sum()/1e9:.1f};  water actual {df.act_water.sum()/1e9:.1f} / fitted {df.fit_water.sum()/1e9:.1f}")
_cty=df.groupby("fips")[["act_wind","fit_wind","act_water","fit_water"]].sum()
_gap=float(max((_cty.act_wind-_cty.fit_wind).abs().max(),(_cty.act_water-_cty.fit_water).abs().max()))
print(f"largest county-level |actual - fitted| within a channel: ${_gap:,.0f}  (PPML: zero up to convergence tolerance)")

# Harvey: the cell-level fraction is a damage-weighted blend of the two channel fractions
hv=df[(df.storm_id=="AL092017")&(df.actual>0)]; hv_frac=(hv.attr_actual/hv.actual)

# ---------- county per-capita, fitted-weighted (parallel to the Fig. 1 anchoring) ----------
pop=pd.read_csv(U+"co-est2019-alldata.csv",encoding="latin-1",low_memory=False)
ctypop=pop[pop.SUMLEV==50].copy()
ctypop["fips"]=(ctypop.STATE.astype(str).str.zfill(2)+ctypop.COUNTY.astype(str).str.zfill(3)).astype(int)
cf=df.groupby("fips").agg(attr_fitted=("attr_fitted","sum"),attr_actual=("attr_actual","sum")).reset_index()
cf["per_yr_fitted"]=cf.attr_fitted/df.fitted.sum()*D0
cf["per_yr_actual"]=cf.attr_actual/df.actual.sum()*D0
cf=cf.merge(ctypop[["fips","STNAME","CTYNAME","POPESTIMATE2019"]],on="fips",how="left")
cf["per_capita"]=cf.per_yr_fitted/cf.POPESTIMATE2019          # FITTED per-capita (mapped)
cf["per_capita_actual"]=cf.per_yr_actual/cf.POPESTIMATE2019
cf.sort_values("per_capita",ascending=False).to_csv(O+"county_percapita_fitted.csv",index=False)

# ---------- state comparison (states with at least $1 per resident under the actual weighting) ----------
st=pop[pop.SUMLEV==40][["STATE","STNAME","POPESTIMATE2019"]].copy(); st["state"]=st.STATE.astype(int)
cf["state"]=cf.fips//1000
g=cf.groupby("state").agg(fit=("per_yr_fitted","sum"),act=("per_yr_actual","sum")).reset_index().merge(st,on="state",how="left").dropna(subset=["STNAME"])
g["pc_fit"]=g.fit/g.POPESTIMATE2019; g["pc_act"]=g.act/g.POPESTIMATE2019; g["pct"]=100*(g.pc_fit/g.pc_act-1)
g=g.sort_values("pc_act",ascending=False)
print("\ntop states $/resident -- ACTUAL vs FITTED allocation:")
for r in g.head(8).itertuples():
    print(f"  {r.STNAME:16s} actual ${r.pc_act:6.2f}   fitted ${r.pc_fit:6.2f}   ({r.pct:+.1f}%)")
big=g[g.pc_act>=1.0]; worst=big.loc[(big.pc_fit-big.pc_act).abs().idxmax()]      # largest change in dollars per resident
corr=float(np.corrcoef(g.act,g.fit)[0,1])

# ---------- storm-level fitted/actual ----------
gs=df.groupby("storm_id").agg(actual=("actual","sum"),fitted=("fitted","sum")).sort_values("actual",ascending=False).head(12)
gs["ratio"]=gs.fitted/gs.actual

# ---------- write the robustness block into results.json ----------
R["robustness_fitted"]=dict(
    note="Two-channel fitted-value allocation on the estimation samples: each cell's wind- and water-channel attributable fractions weighted by the channel functions' fitted values instead of reconstructed actual damage. Excludes out-of-episode recovered water (outside the estimation panel, so no fitted value).",
    beta=round(beta,3), gamma=round(gamma,3), delta=round(delta,3), N_wind=int(in_w.sum()), N_water=int(in_x.sum()),
    national_share_actual=round(float(sh_a),3), national_share_fitted=round(float(sh_f),3),
    base_actual_bn=dict(wind=round(df.act_wind.sum()/1e9,1), water=round(df.act_water.sum()/1e9,1)),
    base_fitted_bn=dict(wind=round(df.fit_wind.sum()/1e9,1), water=round(df.fit_water.sum()/1e9,1)),
    harvey_cell_fraction_range=[round(float(hv_frac.min()),3), round(float(hv_frac.max()),3)],
    state_share_correlation=round(corr,3),
    largest_state_change=dict(state=str(worst.STNAME), pct_change_per_resident=round(float(worst.pct),1),
                              actual_per_resident=round(float(worst.pc_act),2), fitted_per_resident=round(float(worst.pc_fit),2)),
    state_per_resident={str(r.STNAME):[round(float(r.pc_act),2),round(float(r.pc_fit),2)] for r in g.head(8).itertuples()},
    storm_fitted_over_actual={k: round(float(v),2) for k,v in gs.ratio.items()})
json.dump(R, open(O+"results.json","w"), indent=2)
print("\nwrote county_percapita_fitted.csv and results.json['robustness_fitted']")

# ---------- render the fitted-value map (Fig. 1 styling) ----------
import geopandas as gpd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'pdf.fonttype':42,'ps.fonttype':42})
m2=cf[["fips","per_capita"]]
gdf=gpd.read_file(U+"cb_2018_us_county_500k.shp")[["GEOID","STATEFP","geometry"]]
gdf["fips"]=gdf.GEOID.astype(int)
gdf=gdf[~gdf.STATEFP.isin(["02","15","60","66","69","72","78"])].to_crs(5070).merge(m2,on="fips",how="left")
gdf.loc[gdf.per_capita<=0,"per_capita"]=np.nan
cmap=LinearSegmentedColormap.from_list("burden",["#fff7ec","#fdd49e","#fc8d59","#d7301f","#7f0000"])
norm=LogNorm(vmin=1,vmax=4000); states=gdf.dissolve(by="STATEFP")
fig,ax=plt.subplots(figsize=(11,6.8))
gdf.plot(ax=ax,column="per_capita",cmap=cmap,norm=norm,linewidth=0.05,edgecolor="#ffffff",
         missing_kwds={"color":"#e8e8e6","edgecolor":"#ffffff","linewidth":0.05})
states.boundary.plot(ax=ax,color="#5f5f5f",linewidth=0.45); ax.set_axis_off(); ax.set_aspect("equal")
sm=ScalarMappable(cmap=cmap,norm=norm); sm.set_array([])
cb=fig.colorbar(sm,ax=ax,orientation="horizontal",fraction=0.035,pad=0.02,aspect=42,ticks=[1,10,100,1000,4000])
cb.ax.set_xticklabels(["$1","$10","$100","$1,000","$4,000"])
cb.set_label("Attributable damage per resident, fitted-value allocation ($/yr, log scale)",fontsize=10.5)
cb.ax.tick_params(labelsize=9,length=3)
ax.add_patch(plt.Rectangle((0.012,0.07),0.022,0.035,transform=ax.transAxes,facecolor="#e8e8e6",edgecolor="#999",lw=0.5))
ax.text(0.04,0.088,"No fitted tropical-cyclone damage",transform=ax.transAxes,fontsize=8.6,va="center",color="#444")
plt.tight_layout()
plt.savefig(O+"fig_county_map_fitted.pdf",bbox_inches="tight"); plt.close()
print("saved fig_county_map_fitted.pdf; counties mapped:",int(gdf.per_capita.notna().sum()))
