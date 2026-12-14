# Regenerate every numerical result in the paper from the data files.
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
import pyfixest as pf
from scipy.stats import norm
from remnant_recovery import recover_remnant_water
import os as _os
def _dir(v): return v if v.endswith(("/","\\")) else v+"/"
U=_dir(_os.environ.get("HURR_DATA","/mnt/user-data/uploads/"))
O=_dir(_os.environ.get("HURR_OUT","/mnt/user-data/outputs/"))
def _in(n):
    import os as __os
    return O + n if __os.path.exists(O + n) else U + n   # derived file: prefer the one this run built


# Single source of truth: every estimate is recorded in RES and written to
# results.json, which the figure scripts READ -- so a figure can never
# silently disagree with a table.
RES={}
# The same coefficient estimates to six decimals. The table entries above are rounded to three, and rounding
# those again to two can land on the wrong side (3.3646 -> 3.365 -> 3.37), so anything printed at two
# decimals (manuscript tables, figure labels, check_consistency.py) rounds once, from these.
RAW={}

def star(b,se):
    z=abs(b)/se; p=2*(1-norm.cdf(z))
    return "***" if p<0.01 else "**" if p<0.05 else "*" if p<0.1 else ""

# ---------- load ----------
# Estimation panel from build_panel_v2.py (raw NOAA details -> build_extract.py -> event x county with
# population-weighted zone apportionment and historical-zone name matching; hazards from HURDAT2 tracks
# and the area-weighted ERA5 county-day file). One row per (storm, county) with a TC-core or same-episode
# surge/flood record; Atlantic basin, conterminous U.S. + DC (territories, Pacific, marine excluded upstream).
panel_all=pd.read_csv(_in("county_storm_panel_v2.csv"))
TERR={60,66,69,72,78,96,97,98,99}
_cen=pd.read_csv(U+"CenPop2010_Mean_CO.txt",encoding="latin-1"); VALID_FIPS=set((_cen.STATEFP*1000+_cen.COUNTYFP).astype(int))
panel_all=panel_all[panel_all.fips.isin(VALID_FIPS)].copy()
n_pacific=0
# Rainfall hazard: track window, 500 km (nearest-approach day +-1 always included, one trailing day);
# event-window (lnr_ev) and 300/750 km variants are carried for the robustness table.
panel_all["peak_precip"]=panel_all.peak_precip_tr500; panel_all["lnr"]=panel_all.lnr_tr500; panel_all["temp"]=panel_all.temp_tr500
# Human-harm outcomes: expected direct deaths/injuries (zone-coded records apportioned to counties by
# population, so counts are fractional), INCLUDING the same episode's surge/flood records.
panel_all["deaths_wind"]=panel_all.deaths; panel_all["injuries_wind"]=panel_all.injuries
panel_all["deaths"]=panel_all.deaths_all; panel_all["injuries"]=panel_all.injuries_all
panel=panel_all.copy()
ec=pd.read_csv(_in("event_county.csv"),low_memory=False,usecols=["event_id","episode_id","year","event_type","fips","weight","geo_source","is_territory","begin_date","damage_property_2025usd","deaths_direct"])
xw=pd.read_csv(U+"episode_hurdat2_crosswalk.csv",usecols=["EPISODE_ID","storm_id"]).rename(columns={"EPISODE_ID":"episode_id"})

def ppml(df,dep,rhs,fe,lab,key=None):
    m=pf.fepois(f"{dep} ~ {rhs} | {fe}",data=df,vcov={"CRV1":"storm_id"})
    c,s=m.coef(),m.se()
    print(f"  {lab:26s} N={int(m._N)}")
    global LAST_N; LAST_N=int(m._N)
    for k in c.index:
        print(f"      {k:9s} {c[k]:7.3f} ({s[k]:.3f}) {star(c[k],s[k])}")
    if key is not None:                       # [coef, se] per regressor, plus N
        RES[key]={k:[round(float(c[k]),3),round(float(s[k]),3)] for k in c.index}
        RES[key]["N"]=int(m._N)
        RAW[key]={k:[round(float(c[k]),6),round(float(s[k]),6)] for k in c.index}
    return c,s

print("="*64); print("TABLE 1  (property, deaths, injuries)"); print("="*64)
for dep in ["prop","deaths","injuries"]:
    ppml(panel,dep,"lnv + lnr","fips",dep,key=f"table1_{dep}")
# wind-record-only human harm (robustness: deaths/injuries NOAA files on the cyclone record itself)
for dep in ["deaths_wind","injuries_wind"]:
    ppml(panel,dep,"lnv + lnr","fips",dep,key=f"table1_{dep}")

# ---------- total-damage panel ----------
tot=panel.copy()
RES["secondary_water"]=dict(matched_bn=round(tot.sec_prop.sum()/1e9,2), on_wind_cells_bn=round(tot[tot.has_wind_record].sec_prop.sum()/1e9,2),
    no_wind_row_bn=round(tot[~tot.has_wind_record].sec_prop.sum()/1e9,2), n_cells_no_wind_row=int((~tot.has_wind_record).sum()))
tot[["storm_id","fips","prop","sec_prop","total_prop"]].to_csv(O+"total_damage_cells.csv",index=False)
RES["geocoding"]={k:round(v/1e9,2) for k,v in ec[ec.episode_id.isin(xw.episode_id)&~ec.is_territory].groupby("geo_source").damage_property_2025usd.sum().items()}
# what the water channel's dollars are, by NOAA event type (Table 1 caption): the same-episode records behind sec_prop
_wt=ec[ec.event_type.isin(["Storm Surge/Tide","Coastal Flood","Flood","Flash Flood","Tornado"])&~ec.is_territory].merge(xw.dropna(subset=["storm_id"]),on="episode_id").merge(tot[["storm_id","fips"]],on=["storm_id","fips"])
_wc=_wt.groupby("event_type").damage_property_2025usd.sum()
RES["water_channel_composition"]=dict(total_bn=round(float(_wc.sum())/1e9,1), share_by_event_type={k:round(float(v/_wc.sum()),3) for k,v in _wc.sort_values(ascending=False).items()},
    freshwater_flood_share=round(float((_wc.get("Flash Flood",0)+_wc.get("Flood",0))/_wc.sum()),3),
    surge_share=round(float((_wc.get("Storm Surge/Tide",0)+_wc.get("Coastal Flood",0))/_wc.sum()),3), tornado_share=round(float(_wc.get("Tornado",0)/_wc.sum()),3))

print("\n"+"="*64); print("TABLE 2  (wind-attributed vs total damage)"); print("="*64)
cw_,sw_=ppml(tot,"prop","lnv + lnr","fips","wind-attributed",key="table2_wind")
ct_,st_=ppml(tot,"total_prop","lnv + lnr","fips","TOTAL",key="table2_total")
# water channel: surge/flood (sec_prop) on rainfall only (no significant wind response) -- used for two-channel attribution
ppml(tot[tot.sec_prop.notna()],"sec_prop","lnr","fips","WATER (rain only)",key="table2_water")
# rainfall-window robustness (Extended Data): event window and 300/750 km track windows
RES["rain_window"]={}
for lab,col in [("event",  "lnr_ev"),("tr300","lnr_tr300"),("tr500","lnr_tr500"),("tr750","lnr_tr750")]:
    v=tot.assign(lnr=tot[col]); cw,sw=ppml(v,"prop","lnv + lnr","fips",f"wind, rain={lab}"); Nw=LAST_N; ct,stt=ppml(v,"total_prop","lnv + lnr","fips",f"total, rain={lab}"); Nt=LAST_N
    RES["rain_window"][lab]=dict(wind={"lnv":[round(float(cw["lnv"]),3),round(float(sw["lnv"]),3)],"lnr":[round(float(cw["lnr"]),3),round(float(sw["lnr"]),3)]},
                                 total={"lnv":[round(float(ct["lnv"]),3),round(float(stt["lnv"]),3)],"lnr":[round(float(ct["lnr"]),3),round(float(stt["lnr"]),3)]},
                                 N_wind=Nw, N_total=Nt)
# total-damage function on cells with a wind-attributed (cyclone) record only, i.e. excluding the 328 cells that
# carry only same-episode surge/flood records (Harvey's Houston-area flooding); the attributable share under
# these elasticities is reported alongside (Methods, "Total-damage reconstruction").
_wr=tot[tot.has_wind_record]; cwr,swr=ppml(_wr,"total_prop","lnv + lnr","fips","total, wind-record cells only",key="table2_total_windrecord_only")
# Hurricane Harvey alone accounts for the fall in the total-damage wind elasticity: its Houston-area flood
# records ($58bn) sit in cells 130-200 km from a weak tropical-storm track. Re-estimate both functions without it.
_xh=tot[tot.storm_id!="AL092017"]
ppml(_xh,"prop","lnv + lnr","fips","wind-attributed, excl. Harvey",key="table2_wind_exharvey")
ppml(_xh,"total_prop","lnv + lnr","fips","total, excl. Harvey",key="table2_total_exharvey")

# ---------- compound panel (temp = area-weighted ERA5 daily-mean temperature over the track window) ----------
mo=ec[ec.episode_id.isin(xw.episode_id)].merge(xw,on="episode_id").groupby("storm_id").begin_date.min().reset_index()
mo["month"]=pd.to_datetime(mo.begin_date).dt.month
d=panel.merge(mo[["storm_id","month"]],on="storm_id",how="left").dropna(subset=["lnv","lnr","temp"]).copy()
for c in ["lnv","lnr","temp"]: d[c+"_c"]=d[c]-d[c].mean()
d["wxr"]=d.lnv_c*d.lnr_c; d["wxh"]=d.lnv_c*d.temp_c
dcomp=d.copy()   # keep: `d` is reused as a scratch name below
print("\n"+"="*64); print("TABLE 4  (compound; standardized construction)"); print("="*64)
cd_,sd_=ppml(d,"deaths","lnv_c + lnr_c + temp_c + wxr + wxh","fips + month","deaths",key="table4_deaths")
ci_,si_=ppml(d,"injuries","lnv_c + lnr_c + temp_c + wxr + wxh","fips + month","injuries",key="table4_injuries")
# the same compound specification on property damage, with and without Hurricane Harvey (Table 3, main text)
for dep,lab in [("prop","prop"),("total_prop","total")]:
    ppml(d,dep,"lnv_c + lnr_c + temp_c + wxr + wxh","fips + month",f"{lab} (compound)",key=f"table4_{lab}")
    ppml(d[d.storm_id!="AL092017"],dep,"lnv_c + lnr_c + temp_c + wxr + wxh","fips + month",f"{lab} (compound, excl. Harvey)",key=f"table4_{lab}_exharvey")

# ---------- damage-weighted warming + allocation universe (shared by Table 5 AND the maps) ----------
# Built ONCE here so the attribution table and the state/county maps use a single,
# pipeline-derived warming number instead of a hardcoded constant.
beta,gamma=ct_["lnv"],ct_["lnr"]; D0=35e9; POP=63e6
sV_c,sR_c=0.025,0.07
dTtab=pd.read_csv(U+"dT_by_year.csv"); dTmap=dict(zip(dTtab.Year,dTtab.dT))
# allocation universe = wind+secondary cells UNION recovered out-of-episode water
# (Sandy NJ surge, Irene VT flooding). Enters allocation/attribution/maps ONLY --
# never the damage-function estimation above.
rec=recover_remnant_water(U,O,atlantic_only=True)            # [storm_id, fips, rec_2025usd]
# two-channel allocation universe: carry wind-coded (prop) and water (sec_prop) damage
# SEPARATELY so each is repriced through its own channel (see Table 1). Recovered
# out-of-episode water (Sandy/Irene) is all water.
_wc_a=tot[["storm_id","fips"]].copy(); _wc_a["dmg_wind"]=tot["prop"].fillna(0).values; _wc_a["dmg_water"]=tot["sec_prop"].fillna(0).values
_rc_a=rec.rename(columns={"rec_2025usd":"dmg_water"}).copy(); _rc_a["dmg_wind"]=0.0
alloc=pd.concat([_wc_a[["storm_id","fips","dmg_wind","dmg_water"]],
                 _rc_a[["storm_id","fips","dmg_wind","dmg_water"]]],ignore_index=True)
import remnant_recovery as _rr
RES["recovery"]=dict(recovered_bn=round(rec.rec_2025usd.sum()/1e9,1), **_rr.LAST_RUN,
    by_storm_bn={k:round(v/1e9,1) for k,v in rec.groupby("storm_id").rec_2025usd.sum().sort_values(ascending=False).head(6).items()})
alloc=alloc.groupby(["storm_id","fips"])[["dmg_wind","dmg_water"]].sum().reset_index()
alloc["dmg"]=alloc.dmg_wind+alloc.dmg_water
alloc["year"]=alloc.storm_id.str[4:8].astype(int); alloc["dTs"]=alloc.year.map(dTmap)
alloc=alloc.dropna(subset=["dTs"])
# per-channel elasticities: wind cube (beta_V, gamma_R) on wind-coded $, water rainfall (gamma_wat) on water $
bWv,bWr = RES["table2_wind"]["lnv"][0], RES["table2_wind"]["lnr"][0]
gWat    = RES["table2_water"]["lnr"][0]
def _attr2ch(sV, dTs, dw, dwat):
    fw = 1-(1+sV*dTs)**(-bWv)*(1+sR_c*dTs)**(-bWr)
    fr = 1-(1+sR_c*dTs)**(-gWat)
    return dw*fw + dwat*fr
alloc["attr_dmg"]=_attr2ch(sV_c, alloc.dTs, alloc.dmg_wind, alloc.dmg_water)
alloc["state"]=(alloc.fips//1000).astype(int)
nat_share=alloc.attr_dmg.sum()/alloc.dmg.sum()
dT=dT_dw=float((alloc.dmg*alloc.dTs).sum()/alloc.dmg.sum())   # damage-weighted mean warming (was hardcoded 1.05)
# ---- headline diagnostics reported in the text (all from the pipeline, none typed by hand) ----
hv=alloc[alloc.storm_id=="AL092017"]
RES["harvey"]=dict(wind_attributed_bn=round(panel[panel.storm_id=="AL092017"].prop.sum()/1e9,1),
    episode_water_bn=round(panel[panel.storm_id=="AL092017"].sec_prop.sum()/1e9,1),
    reconstructed_total_bn=round(hv.dmg.sum()/1e9,1), curated_total_bn=158.8,
    wind_share_of_curated=round(panel[panel.storm_id=="AL092017"].prop.sum()/158.8e9,3))
_wc=panel[panel.has_wind_record]
RES["panel"]=dict(cells=int(len(panel)), cells_with_wind_record=int(len(_wc)), storms=int(panel.storm_id.nunique()), counties=int(panel.fips.nunique()),
    zero_damage_share=round(float((_wc.prop==0).mean()),3), pacific_cells_dropped=n_pacific,
    direct_deaths_total=round(float(panel.deaths.sum()),1), direct_deaths_per_yr=round(float(panel.deaths.sum())/30,1),
    direct_deaths_wind_record=round(float(panel.deaths_wind.sum()),1), direct_deaths_water_record=round(float(panel.deaths_water.sum()),1),
    n_counties_with_deaths=int((panel.groupby("fips").deaths.sum()>0).sum()), n_counties_with_injuries=int((panel.groupby("fips").injuries.sum()>0).sum()),
    wind_attributed_base_bn=round(panel.prop.sum()/1e9,1), episode_water_bn=round(panel.sec_prop.sum()/1e9,1),
    base_total_bn=round(alloc.dmg.sum()/1e9,1), base_per_yr_bn=round(alloc.dmg.sum()/30/1e9,1))
_trk=pd.read_csv(U+"hurdat2_tracks.csv"); _vmax=_trk.groupby("storm_id").wind_kt.max()
_agg=panel.groupby("storm_id").prop.sum().reset_index(); _agg["lnvmax"]=np.log(_agg.storm_id.map(_vmax)); _agg=_agg.dropna()
_ma=pf.fepois("prop ~ lnvmax",data=_agg,vcov="hetero")
RES["storm_aggregate"]=dict(lnvmax=[round(float(_ma.coef()["lnvmax"]),3),round(float(_ma.se()["lnvmax"]),3)],N=int(len(_agg)))

# ---------- Table 5 attribution (single scalar evaluated at the damage-weighted mean warming) ----------
print("\n"+"="*64); print(f"TABLE 5  attribution  (beta={beta:.2f}, gamma={gamma:.2f}, dT={dT:.3f})"); print("="*64)
print(f"  {'s_V':>5} {'share':>7} {'$bn/yr':>8} {'$/res':>7}")
for sV in [0.01,0.025,0.05]:
    share=float(_attr2ch(sV, alloc.dTs, alloc.dmg_wind, alloc.dmg_water).sum()/alloc.dmg.sum())  # per-cell two-channel
    print(f"  {sV:5.1%} {share:7.1%} {share*D0/1e9:8.1f} {share*D0/POP:7.0f}")
    RES.setdefault("table5",{})[f"{sV:.3f}"]=dict(share=round(share,3), bn_per_yr=round(share*D0/1e9,1), per_resident=round(share*D0/POP))
_bw,_gw=RES["table2_total_windrecord_only"]["lnv"][0],RES["table2_total_windrecord_only"]["lnr"][0]
RES["table2_total_windrecord_only"]["share_central"]=round(float(1-1/((1+sV_c*dT)**_bw*(1+0.07*dT)**_gw)),3)
_bx,_gx=RES["table2_total_exharvey"]["lnv"][0],RES["table2_total_exharvey"]["lnr"][0]
RES["table2_total_exharvey"]["share_central"]=round(float(1-1/((1+sV_c*dT)**_bx*(1+0.07*dT)**_gx)),3)
print(f"  excl.-Harvey total elasticities ({_bx:.2f}, {_gx:.2f}) -> central share {RES['table2_total_exharvey']['share_central']:.1%}")
print(f"  wind-record-only total elasticities ({_bw:.2f}, {_gw:.2f}) -> central share {RES['table2_total_windrecord_only']['share_central']:.1%}")

# ===================== TABLE 3: estimator robustness (simple spec) =====================
print("\n"+"="*64); print("TABLE 3  (estimator robustness)"); print("="*64)
RES["table3"]={}
for dep in ["deaths","injuries"]:
    sub=panel.dropna(subset=[dep,"lnv","lnr"]).copy()
    mp=pf.fepois(f"{dep} ~ lnv + lnr | fips", data=sub, vcov={"CRV1":"storm_id"})   # PPML, storm-clustered SE
    mi=pf.fepois(f"{dep} ~ lnv + lnr | fips", data=sub, vcov="iid")                 # Poisson MLE, conventional SE
    RES["table3"][dep]=dict(
        ppml   ={"lnv":[round(float(mp.coef()['lnv']),3),round(float(mp.se()['lnv']),3)],
                 "lnr":[round(float(mp.coef()['lnr']),3),round(float(mp.se()['lnr']),3)]},
        poisson={"lnv":[round(float(mi.coef()['lnv']),3),round(float(mi.se()['lnv']),3)],
                 "lnr":[round(float(mi.coef()['lnr']),3),round(float(mi.se()['lnr']),3)]})
    RAW.setdefault("table3",{})[dep]=dict(
        ppml   ={k:[round(float(mp.coef()[k]),6),round(float(mp.se()[k]),6)] for k in ("lnv","lnr")},
        poisson={k:[round(float(mi.coef()[k]),6),round(float(mi.se()[k]),6)] for k in ("lnv","lnr")})
    print(f"  {dep:8s} PPML {mp.coef()['lnv']:.2f}({mp.se()['lnv']:.2f}) | "
          f"Poisson-MLE {mi.coef()['lnv']:.2f}({mi.se()['lnv']:.2f})")
# Negative binomial with county fixed effects does NOT converge here (incidental-parameters /
# singular Hessian). It is NOT reported: the previous constants were never estimates.
RES["table3"]["negbin"]="not reported: FE negative binomial does not converge on these data"
# Poisson Pearson dispersion (chi2/df) on the FE-kept sample, for the overdispersion statement in Methods
import statsmodels.api as sm, statsmodels.formula.api as smf
RES["dispersion"]={}
for dep in ["deaths","injuries"]:
    sub=panel.dropna(subset=[dep,"lnv","lnr"]); sub=sub[sub.groupby("fips")[dep].transform("sum")>0].copy()
    sub["fips_cat"]=sub.fips.astype(str)
    g_=smf.glm(f"{dep} ~ lnv + lnr + fips_cat",data=sub,family=sm.families.Poisson()).fit()
    RES["dispersion"][dep]=round(float(g_.pearson_chi2/g_.df_resid),1)
print("  negbin: not reported (does not converge); Pearson dispersion", RES["dispersion"])

# ===================== STATE-LEVEL per-capita attribution =====================
# Reuses the shared `alloc` universe and `dT_dw` built above (wind+secondary cells
# UNION recovered out-of-episode water). We allocate the curated national attributable
# $/yr across states in proportion to attributable damage, then divide by 2019 pop.
print("\n"+"="*64); print("STATE per-capita attribution (central s_V=2.5%)"); print("="*64)
pop=pd.read_csv(U+"co-est2019-alldata.csv",encoding="latin-1",low_memory=False)
stpop=pop[pop.SUMLEV==40][["STATE","STNAME","POPESTIMATE2019"]].copy(); stpop["state"]=stpop.STATE.astype(int)
g=alloc.groupby("state").agg(attr=("attr_dmg","sum")).reset_index()
g["attr_per_yr"]=g.attr/alloc.dmg.sum()*D0                   # allocate curated $35bn/yr by state share
g=g.merge(stpop,on="state",how="left").dropna(subset=["STNAME"])
g["per_capita"]=g.attr_per_yr/g.POPESTIMATE2019
g=g.sort_values("per_capita",ascending=False)
RES["state_percapita"]=dict(central_sV=sV_c, national_share=round(float(nat_share),3),
    damage_weighted_dT=round(dT_dw,3), includes_remnant_recovery=True,
    states=[dict(state=r.STNAME, attr_usd_per_yr=round(r.attr_per_yr),
                 pop2019=int(r.POPESTIMATE2019), usd_per_capita=round(r.per_capita,2))
            for r in g.itertuples()])
print(f"  national share {nat_share:.1%}; damage-weighted dT {dT_dw:.3f}; "
      f"allocated ${g.attr_per_yr.sum()/1e9:.2f} bn/yr across {len(g)} states")
for r in g.head(8).itertuples():
    print(f"    {r.STNAME:16s} ${r.per_capita:6.2f}/resident  (${r.attr_per_yr/1e6:.0f}M/yr)")

# ===================== COUNTY-LEVEL per-capita (Figure 1 data) =====================
# Same construction as the state table, at county resolution; written to a CSV the
# choropleth (fig_county_map.py) reads.
ctypop=pop[pop.SUMLEV==50].copy()
ctypop["fips"]=(ctypop.STATE.astype(str).str.zfill(2)+ctypop.COUNTY.astype(str).str.zfill(3)).astype(int)
cmap_=alloc.groupby("fips").attr_dmg.sum().reset_index()
cmap_["attr_per_yr"]=cmap_.attr_dmg/alloc.dmg.sum()*D0
cmap_=cmap_.merge(ctypop[["fips","STNAME","CTYNAME","POPESTIMATE2019"]],on="fips",how="left")
cmap_["per_capita"]=cmap_.attr_per_yr/cmap_.POPESTIMATE2019
cmap_.sort_values("per_capita",ascending=False).to_csv(O+"county_percapita.csv",index=False)
nz=cmap_[cmap_.per_capita>0]
RES["county_percapita"]=dict(n_counties=int((cmap_.attr_dmg>0).sum()),
    top=[dict(county=r.CTYNAME,state=r.STNAME,usd_per_capita=round(r.per_capita,1))
         for r in cmap_.sort_values("per_capita",ascending=False).head(8).itertuples()])
print("\n"+"="*64); print("COUNTY per-capita (Figure 1 data) -> county_percapita.csv"); print("="*64)
print(f"  {(cmap_.attr_dmg>0).sum()} counties with attributable damage; "
      f"max ${nz.per_capita.max():.0f}/resident ({nz.sort_values('per_capita').iloc[-1].CTYNAME})")

# ===================== WIND-FIELD robustness grid =====================
# beta on property as the radial wind profile (Rmax, alpha) is swept. Nearest-approach
# r_km and Vc are computed once; the modified-Rankine decay is reapplied per grid cell.
print("\n"+"="*64); print("WIND-FIELD grid (beta across Rmax x alpha)"); print("="*64)
cells=panel.dropna(subset=["clat","clon","vlocal","peak_precip"]).copy().reset_index(drop=True)
trg=pd.read_csv(U+"hurdat2_tracks.csv",parse_dates=["dt"])
trg=trg[trg.storm_id.isin(cells.storm_id.unique())].dropna(subset=["lat","lon","wind_kt"]).sort_values(["storm_id","dt"])
def _hav(a,b,c,d):
    Re=6371.0;p1=np.radians(a);p2=np.radians(c);dp=np.radians(c-a);dl=np.radians(d-b)
    return 2*Re*np.arcsin(np.sqrt(np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2))
dens={}
# Distance-uniform (chordal) densification at the CANONICAL 10 km step -- the same
# construction as the estimation panel and Table 7 -- so the heatmap's baseline (50,0.6)
# cell reproduces the headline elasticity. (Time-uniform/hourly interpolation under-
# resolves fast storms and put the baseline ~0.05 low; see the
# densification convergence exhibit.)
STEP_KM=10.0
for sid,gg in trg.groupby("storm_id"):
    gg=gg.drop_duplicates("dt")
    if len(gg)<2: dens[sid]=(gg.lat.values,gg.lon.values,gg.wind_kt.values); continue
    la,lo,wd=gg.lat.values,gg.lon.values,gg.wind_kt.values; LAT,LON,WK=[],[],[]
    for i in range(len(gg)-1):
        d=_hav(la[i],lo[i],la[i+1],lo[i+1]); n=max(int(d//STEP_KM),1); t=np.linspace(0,1,n,endpoint=False)
        LAT.append(la[i]+t*(la[i+1]-la[i])); LON.append(lo[i]+t*(lo[i+1]-lo[i]))
        w0=wd[i] if not np.isnan(wd[i]) else 0; w1=wd[i+1] if not np.isnan(wd[i+1]) else w0; WK.append(w0+t*(w1-w0))
    dens[sid]=(np.concatenate(LAT),np.concatenate(LON),np.concatenate(WK)) if LAT else (la,lo,np.nan_to_num(wd))
nN=len(cells); R=np.full(nN,np.nan); VC=np.full(nN,np.nan)
cl=cells.clat.values; co=cells.clon.values; sdv=cells.storm_id.values
for i in range(nN):
    la,lo,wd=dens.get(sdv[i],(None,None,None))
    if la is None: continue
    dd=_hav(cl[i],co[i],la,lo); j=int(np.argmin(dd)); R[i]=dd[j]; VC[i]=wd[j]
cells["r_km"]=R; cells["Vc"]=VC; cells=cells.dropna(subset=["r_km","Vc"]).copy(); cells["lnr"]=np.log(cells.peak_precip)
Rmaxs=[20,30,40,50,60,75,90]; alphas=[0.3,0.4,0.5,0.6,0.7,0.8,0.9]; B=[]; BSE=[]
for Rmax in Rmaxs:
    row=[]; rse=[]
    for al in alphas:
        r=cells.r_km.values; vc=cells.Vc.values
        v=np.maximum(np.where(r<=Rmax,vc,vc*(Rmax/np.maximum(r,1e-6))**al),0.1)
        m=pf.fepois("prop ~ lnv + lnr | fips", data=cells.assign(lnv=np.log(v)), vcov={"CRV1":"storm_id"})
        row.append(round(float(m.coef()["lnv"]),3)); rse.append(round(float(m.se()["lnv"]),3))
    B.append(row); BSE.append(rse)
_inci=int(sum(1 for i in range(len(Rmaxs)) for j in range(len(alphas)) if B[i][j]-1.96*BSE[i][j]<=3<=B[i][j]+1.96*BSE[i][j]))
RES["windgrid"]=dict(Rmax_km=Rmaxs, alpha=alphas, beta=B, se=BSE, cells_with_cube_in_ci=_inci, n_cells=len(Rmaxs)*len(alphas))
print(f"  baseline (Rmax=50, alpha=0.6) beta={B[Rmaxs.index(50)][alphas.index(0.6)]:.3f}; "
      f"range {min(min(r) for r in B):.2f}-{max(max(r) for r in B):.2f}")

# ===================== Additional reported text quantities =====================
# (wind-only attribution band, internal-base per-resident comparison, Saffir-Simpson counterfactual,
#  monetized human harm) -- the remaining quantities quoted in the manuscript text.
print("\n"+"="*64); print("TEXT QUANTITIES"); print("="*64)
bw_,gw_=cw_["lnv"],cw_["lnr"]
RES["wind_only_band"]={f"{sV:.3f}":round(float(1-1/((1+sV*dT)**bw_*(1+0.07*dT)**gw_)),3) for sV in [0.01,0.025,0.05]}
int_base_per_yr=alloc.dmg.sum()/30                                     # internal Storm Events total (2025 USD/yr)
sh_tot=1-1/((1+sV_c*dT)**beta*(1+0.07*dT)**gamma); sh_wind=1-1/((1+sV_c*dT)**bw_*(1+0.07*dT)**gw_)
RES["internal_base"]=dict(total_bn_per_yr=round(int_base_per_yr/1e9,1),
    per_resident_wind_only_function=round(sh_wind*int_base_per_yr/POP,1), per_resident_total_function=round(sh_tot*int_base_per_yr/POP,1),
    lower_bound_bn_per_yr={f"{sV:.3f}":round(RES["table5"][f"{sV:.3f}"]["share"]*int_base_per_yr/1e9,1) for sV in [0.01,0.025,0.05]},
    curated_over_internal=round(D0/int_base_per_yr,1),
    wind_only_base_bn_per_yr=round(panel.prop.sum()/30/1e9,1),
    per_resident_wind_function_on_wind_base=round(sh_wind*panel.prop.sum()/30/POP,1),
    per_resident_total_function_on_total_base=round(sh_tot*int_base_per_yr/POP,1))
print(f"  wind-only band {RES['wind_only_band']}; internal base ${int_base_per_yr/1e9:.1f}bn/yr; per-resident internal wind-only {RES['internal_base']['per_resident_wind_only_function']} -> total {RES['internal_base']['per_resident_total_function']}")
# Saffir-Simpson counterfactual: reprice each panel storm's best-track peak wind by 1/(1+sV*dT_year)
def _cat(v):
    return 0 if not np.isfinite(v) or v<64 else 1 if v<83 else 2 if v<96 else 3 if v<113 else 4 if v<137 else 5
_vm=_vmax.reindex(panel.storm_id.unique()).dropna(); _yr=pd.Series(_vm.index.str[4:8].astype(int),index=_vm.index).map(dTmap)
_nm=_trk.groupby("storm_id").storm_name.first()
cf={}
for sV in [0.01,0.015,0.02,0.025,0.03,0.04,0.05]:
    v_cf=_vm/(1+sV*_yr); drop=[(sid,int(_cat(_vm[sid])),int(_cat(v_cf[sid]))) for sid in _vm.index if _cat(_vm[sid])>_cat(v_cf[sid])]
    cf[f"{sV:.3f}"]=dict(n_storms_down=len(drop), n_storms=int(len(_vm)),
        examples={_nm[s]+" "+s[4:8]:f"{a}->{b}" for s,a,b in drop if _nm[s] in ("IAN","MICHAEL","HARVEY","KATRINA","IDA","IRMA","LAURA","HELENE")})
RES["saffir_counterfactual"]=cf
print(f"  Saffir-Simpson: central {cf['0.025']['n_storms_down']} of {cf['0.025']['n_storms']} storms drop a category; range {min(c['n_storms_down'] for c in cf.values())}-{max(c['n_storms_down'] for c in cf.values())}; {cf['0.025']['examples']}")
# Monetized human harm: actual-weighted attributable counts from the compound functions (Table 4),
# counterfactual = lower wind and rain by the warming in the storm's year; heat variant also lowers temperature.
VSL=12e6; INJ=0.03*VSL
dcomp["dTs"]=dcomp.storm_id.str[4:8].astype(int).map(dTmap)
def _attr_counts(c,dep,with_heat):
    q=dcomp; dv=-np.log(1+sV_c*q.dTs); dr=-np.log(1+0.07*q.dTs); dh=-q.dTs if with_heat else 0.0
    lnv2=q.lnv_c+dv; lnr2=q.lnr_c+dr; t2=q.temp_c+dh
    delta=c["lnv_c"]*dv+c["lnr_c"]*dr+c["temp_c"]*dh+c["wxr"]*(lnv2*lnr2-q.wxr)+c["wxh"]*(lnv2*t2-q.wxh)
    frac=1-np.exp(delta); return float((q[dep]*frac).sum())
RES["human_harm_monetized"]={}
for with_heat,lab in [(False,"wind_rain"),(True,"wind_rain_heat")]:
    ad=_attr_counts(cd_,"deaths",with_heat); ai=_attr_counts(ci_,"injuries",with_heat)
    RES["human_harm_monetized"][lab]=dict(attr_deaths_per_yr=round(ad/30,1), attr_injuries_per_yr=round(ai/30,1),
        usd_m_per_yr=round((ad*VSL+ai*INJ)/30/1e6,0), share_of_property_central=round(float((ad*VSL+ai*INJ)/30/(RES["table5"]["0.025"]["bn_per_yr"]*1e9)),3))
    print(f"  human harm ({lab}): {RES['human_harm_monetized'][lab]}")

# ===================== PROPERTY robustness quoted in Methods (month FE; interaction p-values) =====================
_pm=pf.fepois("prop ~ lnv + lnr | fips + month",data=dcomp,vcov={"CRV1":"storm_id"})
_px=pf.fepois("prop ~ lnv_c + lnr_c + wxr | fips",data=dcomp,vcov={"CRV1":"storm_id"})
_pt=pf.fepois("prop ~ lnv + lnr + temp | fips",data=dcomp,vcov={"CRV1":"storm_id"})
def _pv(m,k): return round(float(2*(1-norm.cdf(abs(m.coef()[k]/m.se()[k])))),2)
RES["property_robustness"]=dict(wind_monthFE=[round(float(_pm.coef()["lnv"]),3),round(float(_pm.se()["lnv"]),3)],
    wxr_property=[round(float(_px.coef()["wxr"]),3),round(float(_px.se()["wxr"]),3),_pv(_px,"wxr")],
    temp_property=[round(float(_pt.coef()["temp"]),3),round(float(_pt.se()["temp"]),3),_pv(_pt,"temp")], N=int(_pm._N))
# wind x rain interaction on TOTAL damage (the attribution object), and the attributable share under the
# compound form versus the separable one, damage-weighted with per-storm dT (Methods, "Estimator").
_pxt=pf.fepois("total_prop ~ lnv_c + lnr_c + wxr | fips",data=dcomp,vcov={"CRV1":"storm_id"})
RES["property_robustness"]["wxr_total"]=[round(float(_pxt.coef()["wxr"]),3),round(float(_pxt.se()["wxr"]),3),_pv(_pxt,"wxr")]
_cmp={}
for dep,_m in [("prop",_px),("total_prop",_pxt)]:
    _sep=pf.fepois(f"{dep} ~ lnv_c + lnr_c | fips",data=dcomp,vcov={"CRV1":"storm_id"}).coef(); _c=_m.coef(); _w=dcomp[dep]
    _a=np.log(1+sV_c*dcomp.dTs); _b=np.log(1+0.07*dcomp.dTs)
    _f0=1-np.exp(-_sep["lnv_c"]*_a-_sep["lnr_c"]*_b); _f1=1-np.exp(-_c["lnv_c"]*_a-_c["lnr_c"]*_b+_c["wxr"]*(_a*_b-_a*dcomp.lnr_c-_b*dcomp.lnv_c))
    _cmp[dep]=dict(separable=round(float((_w*_f0).sum()/_w.sum()),3), compound=round(float((_w*_f1).sum()/_w.sum()),3))
RES["property_robustness"]["compound_attribution_central"]=_cmp
print("  property robustness:",RES["property_robustness"])

# ===================== EXPOSURE interaction (Methods: "single elasticity transfers across exposure") =====================
# Requires data/acs_county_housing.csv with columns fips, median_home_value, housing_units
# (Census ACS 5-year tables B25077 and B25001, county level). Exposure = median value x units.
_acs_path=U+"acs_county_housing.csv"
if _os.path.exists(_acs_path):
    _acs=pd.read_csv(_acs_path); _acs["fips"]=_acs.fips.astype(int)
    _acs=_acs[(_acs.median_home_value>0)&(_acs.housing_units>0)]
    _acs["ln_exposure"]=np.log(_acs.median_home_value*_acs.housing_units)
    _ex=panel.merge(_acs[["fips","ln_exposure"]],on="fips",how="inner").dropna(subset=["lnv","lnr"]).copy()
    _ex["ln_exposure_c"]=_ex.ln_exposure-_ex.ln_exposure.mean(); _ex["lnv_c"]=_ex.lnv-_ex.lnv.mean(); _ex["lnr_c"]=_ex.lnr-_ex.lnr.mean()
    _ex["vxe"]=_ex.lnv_c*_ex.ln_exposure_c
    _me=pf.fepois("prop ~ lnv_c + lnr_c + vxe | fips",data=_ex,vcov={"CRV1":"storm_id"})   # exposure main effect absorbed by county FE
    _span=float(_ex.groupby("fips").ln_exposure.first().pipe(lambda x:(x.max()-x.min())/np.log(10)))
    RES["exposure_interaction"]=dict(vxe=[round(float(_me.coef()["vxe"]),3),round(float(_me.se()["vxe"]),3),
        round(float(2*(1-norm.cdf(abs(_me.coef()["vxe"]/_me.se()["vxe"])))),2)],
        lnv_at_mean_exposure=[round(float(_me.coef()["lnv_c"]),3),round(float(_me.se()["lnv_c"]),3)],
        N=int(_me._N), n_counties_matched=int(_ex.fips.nunique()), exposure_orders_of_magnitude=round(_span,1),
        source="ACS 5-year B25077 x B25001 (county); see DATA.md")
    print(f"  exposure interaction: {RES['exposure_interaction']}")
else:
    RES["exposure_interaction"]="not computed: data/acs_county_housing.csv absent (see DATA.md)"
    print("  exposure interaction: skipped (acs_county_housing.csv absent)")

# per-storm reconstructed totals on the allocation base (read by track_panels9.py for panel titles)
_st=alloc.groupby("storm_id").dmg.sum().reset_index().rename(columns={"dmg":"base_total_2025usd"})
_st["storm_name"]=_st.storm_id.map(_trk.groupby("storm_id").storm_name.first()); _st["year"]=_st.storm_id.str[4:8].astype(int)
_st.sort_values("base_total_2025usd",ascending=False).to_csv(O+"storm_totals.csv",index=False)

# ---- write the single source of truth ----
RES["unrounded"]=dict(note="[estimate, s.e.] to six decimals for every regression table entry; round from these, not from the three-decimal entries", **RAW)
RES["meta"]=dict(note="coef/se pairs are [estimate, cluster-robust SE]; clustered by storm_id",
                 D0_usd=D0, coastal_pop=POP, dT=dT)
json.dump(RES, open(O+"results.json","w"), indent=2)
print("\nwrote results.json with keys:", ", ".join(sorted(RES)))
