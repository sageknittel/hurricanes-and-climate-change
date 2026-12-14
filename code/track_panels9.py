"""Warming-attributable damage along the tracks of nine of the costliest storms, two channels.

For each storm the wind- and water-channel damage functions are evaluated on a ~6 km grid:
the wind field is the modified-Rankine profile decayed from the HURDAT2 best track, rainfall is
the storm's county rainfall interpolated to the grid, and each channel's county fixed effects
are the exposure surface. Each channel is scaled by its attributable fraction for the storm's
year and calibrated to the channel's model attributable total for the storm; the two are summed.

The wind channel is drawn where the track-implied wind is at least tropical-storm force (34 kt).
The water channel is drawn inside the footprint of the counties that have a record for the storm
(where the rainfall interpolation is defined), so it is not extrapolated beyond the storm.

Storms whose losses are mostly out-of-episode recovered water (Hurricane Sandy) lie outside the
estimated functions and are skipped.
"""
import os as _os, sys as _sys
def _dir(v): return v if v.endswith(("/","\\")) else v+"/"
U=_dir(_os.environ.get("HURR_DATA","/mnt/user-data/uploads/"))
O=_dir(_os.environ.get("HURR_OUT","/mnt/user-data/outputs/"))
def _in(n): return O + n if _os.path.exists(O + n) else U + n   # derived file: prefer the one this run built

import pandas as pd, numpy as np, geopandas as gpd, json, warnings; warnings.filterwarnings("ignore")
import pyfixest as pf
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
_sys.path.insert(0,_os.path.dirname(_os.path.abspath(__file__)))
from pf_compat import county_effects
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'pdf.fonttype':42,'ps.fonttype':42})
Rmax,ALPHA,sV,sR=50.0,0.6,0.025,0.07
N_PANELS=9

# Candidate storms and their reconstructed totals come from the pipeline (storm_totals.csv, written by
# regenerate_results.py from the allocation base), not from a hardcoded list.
_st=pd.read_csv(O+"storm_totals.csv").head(15)
_RES=json.load(open(O+"results.json"))

panel=pd.read_csv(_in("county_storm_panel_v2.csv"))
tot=panel.dropna(subset=["lnv","lnr"]).copy(); tot["prop"]=tot.prop.fillna(0); tot["sec_prop"]=tot.sec_prop.fillna(0)
mw=pf.fepois("prop ~ lnv + lnr | fips",data=tot,vcov={"CRV1":"storm_id"})
mx=pf.fepois("sec_prop ~ lnr | fips",data=tot,vcov={"CRV1":"storm_id"})
beta,gamma=_RES["table2_wind"]["lnv"][0],_RES["table2_wind"]["lnr"][0]     # elasticities from results.json
delta=_RES["table2_water"]["lnr"][0]
a_wind={k:np.exp(v) for k,v in county_effects(mw).items()}                 # county effects from the local fits
a_water={k:np.exp(v) for k,v in county_effects(mx).items()}
dT=pd.read_csv(U+"dT_by_year.csv").set_index("Year").dT.to_dict()
panel_total=tot.groupby("storm_id").apply(lambda g: float(g.prop.sum()+g.sec_prop.sum()))

cty=gpd.read_file(U+"cb_2018_us_county_500k.shp")[["GEOID","STATEFP","geometry"]]; cty["fips"]=cty.GEOID.astype(int)
cty["expo_wind"]=cty.fips.map(a_wind); cty["expo_water"]=cty.fips.map(a_water)
states=cty[~cty.STATEFP.isin(["02","15","60","66","69","72","78"])].to_crs(4326).dissolve(by="STATEFP")
tr=pd.read_csv(U+"hurdat2_tracks.csv",parse_dates=["dt"])
def to3d(la,lo):
    la=np.radians(la);lo=np.radians(lo); return np.column_stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)])

def storm_field(sid):
    g=tr[tr.storm_id==sid].dropna(subset=["lat","lon","wind_kt"]).sort_values("dt").drop_duplicates("dt")
    if len(g)<2: return None
    yr=int(sid[4:8]); dTs=dT.get(yr,np.nan)
    h=(g.dt-g.dt.min()).dt.total_seconds().values/3600.0; H=np.arange(0,h[-1]+1e-9,1.0)
    tlat=np.interp(H,h,g.lat.values); tlon=np.interp(H,h,g.lon.values); tw=np.interp(H,h,g.wind_kt.values)
    la0,la1=max(23,tlat.min()-3),min(50,tlat.max()+3); lo0,lo1=max(-106,tlon.min()-3),min(-66,tlon.max()+3)
    lats=np.arange(la0,la1,0.06); lons=np.arange(lo0,lo1,0.06); LON,LAT=np.meshgrid(lons,lats)
    flat=LAT.ravel(); flon=LON.ravel()
    pts=gpd.GeoDataFrame(geometry=gpd.points_from_xy(flon,flat),crs=cty.crs)
    jn=gpd.sjoin(pts,cty[["expo_wind","expo_water","geometry"]],how="left",predicate="within")
    jn=jn[~jn.index.duplicated(keep="first")].reindex(range(flat.size))
    ew=jn.expo_wind.values.astype(float); ex=jn.expo_water.values.astype(float)
    # wind field: nearest point of the hourly-interpolated track, modified-Rankine decay
    tree=cKDTree(to3d(tlat,tlon)); dch,idx=tree.query(to3d(flat,flon),k=1)
    rkm=2*6371*np.arcsin(np.clip(dch/2,0,1)); Vc=tw[idx]
    Vloc=np.where(rkm<=Rmax,Vc,Vc*(Rmax/np.maximum(rkm,1e-6))**ALPHA)
    # rainfall: the storm's county rainfall, linear inside the footprint of its counties, nearest outside
    ic=panel[panel.storm_id==sid].dropna(subset=["clat","clon","peak_precip"])
    if len(ic)>=5:
        Rlin=griddata((ic.clon,ic.clat),ic.peak_precip,(flon,flat),method="linear")
        Rnear=griddata((ic.clon,ic.clat),ic.peak_precip,(flon,flat),method="nearest")
    else:
        Rlin=np.full(flat.size,np.nan); Rnear=np.full(flat.size,1.0)
    inside=np.isfinite(Rlin); R=np.clip(np.where(inside,Rlin,Rnear),1.0,None)
    f_wind=1-(1+sV*dTs)**(-beta)*(1+sR*dTs)**(-gamma); f_water=1-(1+sR*dTs)**(-delta)
    raw_w=np.where(np.isfinite(ew)&(Vloc>=34),ew*(Vloc**beta)*(R**gamma),0.0)
    raw_x=np.where(np.isfinite(ex)&inside,ex*(R**delta),0.0)
    # calibrate each channel to its model attributable total over the storm's cells in that channel's sample
    ia=tot[tot.storm_id==sid]
    aw=ia.fips.map(a_wind); ax_=ia.fips.map(a_water)
    tgt_w=float((aw*np.exp(beta*ia.lnv+gamma*ia.lnr)).sum(skipna=True)*f_wind)
    tgt_x=float((ax_*np.exp(delta*ia.lnr)).sum(skipna=True)*f_water)
    kw=tgt_w/raw_w.sum() if raw_w.sum()>0 else 0.0; kx=tgt_x/raw_x.sum() if raw_x.sum()>0 else 0.0
    F=raw_w*kw+raw_x*kx; F=np.where(F>0,F,np.nan).reshape(LAT.shape)
    return dict(LON=LON,LAT=LAT,F=F,tlat=tlat,tlon=tlon,total=tgt_w+tgt_x,wind=tgt_w,water=tgt_x,box=(lo0,lo1,la0,la1))

fields=[]
for r in _st.itertuples():
    if len(fields)==N_PANELS: break
    nm=f"{r.storm_name.title()} ({r.year})"; totbn=int(round(r.base_total_2025usd/1e9))
    in_panel=float(panel_total.get(r.storm_id,0.0))/r.base_total_2025usd
    if in_panel<0.5:                                 # mostly out-of-episode recovered water (Sandy): outside the estimated functions
        print(f"{nm}: skipped ({in_panel:.0%} of its ${totbn}B base is in the estimation panel)"); continue
    f=storm_field(r.storm_id)
    if f is None: print(f"{nm}: skipped (no track)"); continue
    f["name"]=nm; f["totbn"]=totbn; fields.append(f)
    print(f"{nm}: total ${totbn}B, model attributable ${f['total']/1e9:.2f}bn (wind {f['wind']/1e9:.2f}, water {f['water']/1e9:.2f})")
allv=np.concatenate([f["F"][np.isfinite(f["F"])] for f in fields])
vmax=np.nanpercentile(allv,99.5); vmin=vmax/1e4
cmap=LinearSegmentedColormap.from_list("burden",["#fff7ec","#fdd49e","#fc8d59","#d7301f","#7f0000"])
norm=LogNorm(vmin=vmin,vmax=vmax)
fig,axes=plt.subplots(3,3,figsize=(13,13),gridspec_kw={"wspace":0.0,"hspace":0.14})
for ax,f in zip(axes.ravel(),fields):
    states.boundary.plot(ax=ax,color="#999",linewidth=0.4,zorder=1)
    ax.pcolormesh(f["LON"],f["LAT"],np.clip(f["F"],vmin,vmax),cmap=cmap,norm=norm,shading="auto",zorder=2,rasterized=True)
    ax.plot(f["tlon"],f["tlat"],color="#111",lw=1.2,zorder=3)
    lo0,lo1,la0,la1=f["box"]; ax.set_xlim(lo0,lo1); ax.set_ylim(la0,la1); ax.set_aspect(1.22); ax.set_axis_off()
    ax.set_title(f"{f['name']}  ·  ${f['totbn']}B total damage",fontsize=10.5)
cb=fig.colorbar(ScalarMappable(cmap=cmap,norm=norm),ax=axes,orientation="horizontal",fraction=0.045,pad=0.04,aspect=55)
def fmt(x): return f"${x/1e3:.0f}K" if x<1e6 else (f"${x/1e6:.0f}M" if x<1e9 else f"${x/1e9:.1f}B")
tk=[vmin*10,vmin*100,vmin*1000,vmax]; cb.set_ticks(tk); cb.set_ticklabels([fmt(t) for t in tk]); cb.ax.tick_params(labelsize=9)
cb.set_label("Warming-attributable damage along track ($ per ~6 km cell, wind and water channels, log scale)",fontsize=10)
fig.suptitle("Climate-attributable damage along the tracks of nine of the costliest U.S. hurricanes (1996-2025)",fontsize=13.5,y=0.995)
plt.savefig(O+"fig_track_panels9.pdf",bbox_inches="tight",dpi=200); plt.close()
print("saved fig_track_panels9.pdf")
