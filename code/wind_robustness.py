import os as _os
def _dir(v): return v if v.endswith(("/","\\")) else v+"/"
_DATA=_dir(_os.environ.get("HURR_DATA","/mnt/user-data/uploads/"))
_OUT =_dir(_os.environ.get("HURR_OUT","/mnt/user-data/outputs/"))
import pandas as pd, numpy as np, pyfixest as pf, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10.5,
 'axes.linewidth':0.7,'axes.edgecolor':'#333333','pdf.fonttype':42,'ps.fonttype':42,
 'xtick.major.width':0.7,'ytick.major.width':0.7,'xtick.color':'#333','ytick.color':'#333',
 'axes.labelcolor':'#222','text.color':'#222'})
NAVY='#1f4d5f'; ORANGE='#c8622d'

p=pd.read_csv((_OUT if __import__("os").path.exists(_OUT+"county_storm_panel_v2.csv") else _DATA)+"county_storm_panel_v2.csv"); p=p[p.storm_id.str.startswith("AL")]
nm=pd.read_csv(_OUT+"hurdat2_storm_metrics.csv")[['storm_id','storm_name']]
p=p.merge(nm,on='storm_id',how='left')
cells=p.dropna(subset=['clat','clon','vlocal','peak_precip']).copy().reset_index(drop=True)
tr=pd.read_csv(_DATA+"hurdat2_tracks.csv", parse_dates=['dt']).sort_values(["storm_id","dt"])
tr=tr[tr.storm_id.isin(cells.storm_id.unique())]

def hav(lat1,lon1,lat2,lon2):
    R=6371.0;p1,p2=np.radians(lat1),np.radians(lat2)
    dphi=np.radians(lat2-lat1); dl=np.radians(lon2-lon1)
    h=np.sin(dphi/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2*R*np.arcsin(np.sqrt(h))
def densify(g, step_km=10.0):     # canonical chordal step
    lat,lon,w=g.lat.values,g.lon.values,g.wind_kt.values; LAT,LON,W=[],[],[]
    for i in range(len(g)-1):
        d=hav(lat[i],lon[i],lat[i+1],lon[i+1]); n=max(int(d//step_km),1); t=np.linspace(0,1,n,endpoint=False)
        LAT.append(lat[i]+t*(lat[i+1]-lat[i])); LON.append(lon[i]+t*(lon[i+1]-lon[i]))
        w0=w[i] if not np.isnan(w[i]) else 0; w1=w[i+1] if not np.isnan(w[i+1]) else w0; W.append(w0+t*(w1-w0))
    if LAT: return np.concatenate(LAT),np.concatenate(LON),np.concatenate(W)
    return lat,lon,np.nan_to_num(w)
dense={sid:densify(g) for sid,g in tr.groupby("storm_id")}

n=len(cells); R=np.full(n,np.nan); Vnear=np.full(n,np.nan); Vwin=np.full(n,np.nan); Vmax=np.full(n,np.nan)
cl=cells.clat.values; co=cells.clon.values; sd=cells.storm_id.values
for i in range(n):
    if sd[i] not in dense: continue
    LAT,LON,W=dense[sd[i]]; d=hav(cl[i],co[i],LAT,LON); j=int(np.argmin(d))
    R[i]=d[j]; Vnear[i]=W[j]; Vmax[i]=W.max()
    near=W[d<=300.0]; Vwin[i]=near.max() if near.size else W[j]
cells['r_km']=R; cells['Vnear']=Vnear; cells['Vwin']=Vwin; cells['Vmax']=Vmax
cells=cells.dropna(subset=['r_km','Vnear']).copy(); cells['lnr']=np.log(cells.peak_precip)

def vloc(Vc,Rmax,al):
    r=cells.r_km.values; return np.where(r<=Rmax, Vc, Vc*(Rmax/r)**al)
def fit(Vc,Rmax,al,sub=None):
    d=cells.assign(lnv=np.log(vloc(Vc,Rmax,al)))
    if sub is not None: d=d[sub]
    m=pf.fepois('prop ~ lnv + lnr | fips', data=d, vcov={'CRV1':'storm_id'})
    b=m.coef(); se=m.se(); return b['lnv'],se['lnv'],b['lnr'],se['lnr'],int(m._N)

ROWS={}                                   # the rows of the intensity-rule table, written to results.json below
def _row(bv,sv,gr,sr,N): return dict(lnv=[round(float(bv),6),round(float(sv),6)],lnr=[round(float(gr),6),round(float(sr),6)],N=int(N))
print("== PANEL A (intensity rule, Rmax=50, alpha=0.6) ==")
for tag,Vc in [('nearest approach',cells.Vnear.values),('local peak within 300 km',cells.Vwin.values),('storm lifetime-max',cells.Vmax.values)]:
    bv,sv,gr,sr,N=fit(Vc,50,0.6); ROWS[tag.replace(' ','_').replace('-','_')]=_row(bv,sv,gr,sr,N); print(f"  {tag:<28} {bv:.2f} ({sv:.2f}) [{bv-1.96*sv:.2f},{bv+1.96*sv:.2f}]  gR={gr:.2f} ({sr:.2f})  N={N}")
print("== PANEL B (sample) ==")
drop=['KATRINA','WILMA','ALLISON','FLOYD','LAURA']
bv,sv,gr,sr,N=fit(cells.Vnear.values,50,0.6,sub=~cells.storm_name.str.upper().isin(drop))
ROWS['exclude_miscoded_water']=_row(bv,sv,gr,sr,N)
print(f"  exclude miscoded-water     {bv:.2f} ({sv:.2f}) [{bv-1.96*sv:.2f},{bv+1.96*sv:.2f}]  gR={gr:.2f} ({sr:.2f})  N={N}")

# ===== HEATMAP grid (original densify, nearest approach) =====
Rmaxs=[20,30,40,50,60,75,90]; alphas=[0.3,0.4,0.5,0.6,0.7,0.8,0.9]
B=np.zeros((len(Rmaxs),len(alphas)))
for ii,Rmax in enumerate(Rmaxs):
    for jj,al in enumerate(alphas):
        d=cells.assign(lnv=np.log(vloc(cells.Vnear.values,Rmax,al)))
        B[ii,jj]=pf.fepois('prop ~ lnv + lnr | fips', data=d, vcov={'CRV1':'storm_id'}).coef()['lnv']
print("\nheatmap baseline (50,0.6)=%.2f  range %.2f-%.2f"%(B[Rmaxs.index(50),alphas.index(0.6)],B.min(),B.max()))

# ---- write the table rows and the unrounded grid to results.json ----
# The grid is the same construction as results.json['windgrid'] (checked here), kept to six decimals so the
# heatmap's two-decimal cell labels are rounded once from the estimate rather than from a three-decimal value.
import json as _json
_R=_json.load(open(_OUT+"results.json"))
assert _R["windgrid"]["Rmax_km"]==Rmaxs and _R["windgrid"]["alpha"]==alphas and np.allclose(np.round(B,3),np.array(_R["windgrid"]["beta"]),atol=1e-9), \
    "wind-field grid differs from results.json['windgrid']"
_R["wind_intensity_rules"]=dict(note="wind-channel elasticities under alternative intensity-reading rules (Rmax=50 km, alpha=0.6) and excluding the storms whose surge/flood losses NOAA codes under the cyclone record",
                                excluded_storms=drop, **ROWS)
_R["windgrid_unrounded"]=dict(Rmax_km=Rmaxs, alpha=alphas, beta=[[round(float(x),6) for x in row] for row in B])
_json.dump(_R,open(_OUT+"results.json","w"),indent=2)

cmap=LinearSegmentedColormap.from_list('no',[NAVY,'#f4f4f2',ORANGE]); norm=TwoSlopeNorm(vmin=B.min(),vcenter=3.0,vmax=B.max())
fig,ax=plt.subplots(figsize=(6.2,4.8))
im=ax.imshow(B,origin='lower',cmap=cmap,norm=norm,aspect='auto',extent=[-0.5,len(alphas)-0.5,-0.5,len(Rmaxs)-0.5])
AX,AY=np.meshgrid(np.arange(len(alphas)),np.arange(len(Rmaxs)))
cs=ax.contour(AX,AY,B,levels=[3.0],colors='#222',linewidths=1.4,linestyles='--'); ax.clabel(cs,fmt={3.0:'cube ($V^3$)'},fontsize=8,inline=True)
for ii in range(len(Rmaxs)):
    for jj in range(len(alphas)):
        v=B[ii,jj]; tc='white' if (v<2.55 or v>3.55) else '#222'; ax.text(jj,ii,f'{v:.2f}',ha='center',va='center',fontsize=8.2,color=tc)
bi,bj=Rmaxs.index(50),alphas.index(0.6); ax.add_patch(plt.Rectangle((bj-0.5,bi-0.5),1,1,fill=False,edgecolor='#111',lw=2.0))
ax.set_xticks(range(len(alphas))); ax.set_xticklabels([f'{a:g}' for a in alphas])
ax.set_yticks(range(len(Rmaxs))); ax.set_yticklabels([f'{r:g}' for r in Rmaxs])
ax.set_xlabel(r'Decay exponent $\alpha$'); ax.set_ylabel(r'Radius of maximum wind $R_{\max}$ (km)')
cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03); cb.set_label(r'Wind elasticity $\beta$')
for s in ['top','right']: ax.spines[s].set_visible(False); 
ax.tick_params(length=3)
# NOTE: heatmap.py is the CANONICAL wind-field heatmap -- it renders results.json['windgrid'],
# the single source of truth (hourly-interpolated nearest-approach construction). This script's
# grid is a SEPARATE diagnostic built with a 20 km chordal densification, so it must NOT write
# the canonical filename or the shipped figure would depend on run order. Written under a
# distinct name for side-by-side comparison only.
plt.tight_layout(); plt.savefig(_OUT+'fig_wind_robustness_heatmap.pdf'); plt.close()
print("diagnostic heatmap saved -> fig_wind_robustness_heatmap.pdf (canonical figure is from heatmap.py)")
