import os as _os, sys as _sys
def _dir(v): return v if v.endswith(("/","\\")) else v+"/"
_DATA=_dir(_os.environ.get("HURR_DATA","/mnt/user-data/uploads/"))
_OUT =_dir(_os.environ.get("HURR_OUT","/mnt/user-data/outputs/"))
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from matplotlib.lines import Line2D
import logging; logging.disable(logging.INFO)
import pyfixest as pf
_sys.path.insert(0,_os.path.dirname(_os.path.abspath(__file__)))
from pf_compat import county_effects

plt.rcParams.update({
    'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10.5,
    'axes.linewidth':0.7,'axes.edgecolor':'#333333','pdf.fonttype':42,'ps.fonttype':42,
    'xtick.major.width':0.7,'ytick.major.width':0.7,'xtick.color':'#333','ytick.color':'#333',
    'axes.labelcolor':'#222','text.color':'#222'})
NAVY='#1f4d5f'; ORANGE='#c8622d'; TEAL='#2e7d5b'; GRID='#e6e6e6'

# ---- data ----
panel=pd.read_csv((_OUT if _os.path.exists(_OUT+"county_storm_panel_v2.csv") else _DATA)+"county_storm_panel_v2.csv"); panel=panel[panel.storm_id.str.startswith("AL")]
RES=json.load(open(_OUT+"results.json"))   # single source of truth for every plotted estimate
# total damage per cell from the same construction as Table 1 (written by regenerate_results.py)
td=pd.read_csv(_OUT+"total_damage_cells.csv")[["storm_id","fips","total_prop"]].rename(columns={"total_prop":"total_dd"})
p=panel.merge(td,on=['storm_id','fips'],how='left'); p['total_dd']=p.total_dd.fillna(p.prop)

def binmean(x,d,nb=9):
    x=np.asarray(x,float); d=np.asarray(d,float)
    ok=np.isfinite(x)&np.isfinite(d); x=x[ok]; d=d[ok]
    q=np.unique(np.quantile(x,np.linspace(0,1,nb+1)))
    idx=np.clip(np.digitize(x,q[1:-1]),0,len(q)-2)
    xs=[];ys=[]
    for b in range(len(q)-1):
        m=idx==b
        if m.sum()>=8:
            mu=d[m].mean()
            if mu>0: xs.append(x[m].mean()); ys.append(mu)
    return np.array(xs),np.array(ys)

def plain_ticks(a,ticks):
    """Plain-number major ticks on a log x-axis; unlabeled minor ticks (the default labels collide)."""
    a.xaxis.set_major_locator(FixedLocator(ticks)); a.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    a.xaxis.set_minor_formatter(NullFormatter())

# ===== drivers: mean damage by bins of wind and rainfall (wind-coded vs total) =====
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3))
for a in ax: a.set_yscale('log'); a.set_xscale('log'); a.grid(True,which='major',color=GRID,lw=0.6,zorder=0)
xw1,yw1=binmean(p.vlocal,p.prop); xw2,yw2=binmean(p.vlocal,p.total_dd)
ax[0].plot(xw1,yw1/1e6,'o-',color=NAVY,ms=5,lw=1.4,label='Wind-coded',zorder=3)
ax[0].plot(xw2,yw2/1e6,'s--',color=ORANGE,ms=5,lw=1.4,label='Total (incl. surge/flood)',zorder=3)
ax[0].set_xlabel('Local wind speed (kt)'); ax[0].set_ylabel('Mean damage per county-storm (\\$M)')
ax[0].legend(fontsize=8,frameon=False,loc='upper left')
xr1,yr1=binmean(p.peak_precip,p.prop); xr2,yr2=binmean(p.peak_precip,p.total_dd)
ax[1].plot(xr1,yr1/1e6,'o-',color=NAVY,ms=5,lw=1.4,zorder=3)
ax[1].plot(xr2,yr2/1e6,'s--',color=ORANGE,ms=5,lw=1.4,zorder=3)
ax[1].set_xlabel('Local peak rainfall (mm)')
plain_ticks(ax[0],[10,20,30,50,70]); plain_ticks(ax[1],[10,20,50,100])
for a in ax: a.spines[['top','right']].set_visible(False); a.tick_params(length=3); a.tick_params(which='minor',length=2)
plt.tight_layout(); plt.savefig(_OUT+'fig_damage_drivers.pdf'); plt.close()

# ===== zero-damage share by decile of local wind =====
p['zero']=(p.prop==0).astype(int)
q=np.quantile(p.vlocal,np.linspace(0,1,11))
mids=[];zs=[]
idx=np.clip(np.digitize(p.vlocal,q[1:-1]),0,9)
for b in range(10):
    m=idx==b
    if m.sum()>=10: mids.append(p.vlocal[m].mean()); zs.append(p.zero[m].mean()*100)
overall=100*p.zero.mean()                                   # share over all panel cells (computed, not typed)
fig,ax=plt.subplots(figsize=(5.4,3.3))
ax.grid(True,axis='y',color=GRID,lw=0.6,zorder=0)
ax.plot(mids,zs,'o-',color=NAVY,ms=6,lw=1.6,zorder=3)
ax.axhline(overall,ls=':',color='#888',lw=1); ax.text(mids[-1],overall+2,f'{overall:.0f}% overall',ha='right',fontsize=8.5,color='#666')
ax.set_xlabel('Local wind speed (kt)'); ax.set_ylabel('Cells with zero wind-coded damage (%)')
ax.set_ylim(0,100); ax.spines[['top','right']].set_visible(False); ax.tick_params(length=3)
plt.tight_layout(); plt.savefig(_OUT+'fig_zero_share.pdf'); plt.close()

# ===== channel elasticities: wind channel, water channel, and the pooled regression =====
_E=RES.get('elasticities_unrounded')        # six-decimal estimates (attribution_extras.py), so labels are rounded once
_w=_E['wind'] if _E else RES['table2_wind']; _x=_E['water'] if _E else RES['table2_water']; _t=_E['pooled'] if _E else RES['table2_total']
fig,ax=plt.subplots(figsize=(6.6,3.4))
ax.axvspan(2.8,3.2,color='#cfe0e6',alpha=0.5,zorder=0)
ax.axvline(3,ls='--',color='#5a7d8a',lw=1.1,zorder=1)
ax.text(3.06,1.80,'Emanuel cube ($V^3$)',color='#3d5b66',fontsize=8.6,va='center')
def _pt(est,y,marker,color,dy):
    b,se=est
    ax.errorbar(b,y,xerr=1.96*se,fmt=marker,color=color,ms=8,capsize=3,lw=1.6,zorder=4)
    ax.text(b,y+dy,f'{b:.2f}',ha='center',va='center',fontsize=8.4,color=color)
_pt(_w['lnv'],1.20,'o',NAVY,+0.20);  _pt(_t['lnv'],0.80,'s',ORANGE,-0.20)
_pt(_w['lnr'],0.26,'o',NAVY,+0.20);  _pt(_x['lnr'],0.00,'D',TEAL,+0.20);  _pt(_t['lnr'],-0.26,'s',ORANGE,-0.20)
ax.set_yticks([0,1]); ax.set_yticklabels(['Rainfall\nelasticity','Wind\nelasticity'])
ax.set_ylim(-0.65,2.55); ax.set_xlim(-0.8,5.3); ax.set_xlabel('PPML elasticity (95% CI)')
leg=[Line2D([0],[0],marker='o',color=NAVY,lw=0,ms=8,label='Wind channel (wind-coded property)'),
     Line2D([0],[0],marker='D',color=TEAL,lw=0,ms=8,label='Water channel (surge/flood, rain only)'),
     Line2D([0],[0],marker='s',color=ORANGE,lw=0,ms=8,label='Pooled total damage (misspecified)')]
ax.legend(handles=leg,fontsize=8.0,frameon=False,loc='upper left',bbox_to_anchor=(-0.01,1.02))
ax.spines[['top','right','left']].set_visible(False); ax.tick_params(length=0)
plt.tight_layout(); plt.savefig(_OUT+'fig_channel_shift.pdf'); plt.close()

# ===== Harvey: wind-coded record vs curated total =====
fig,ax=plt.subplots(figsize=(4.8,3.4))
wind=RES["harvey"]["wind_attributed_bn"]; total=RES["harvey"]["curated_total_bn"]; water=total-wind
ax.bar(0,wind,width=0.62,color=NAVY,zorder=3)
ax.bar(1,wind,width=0.62,color=NAVY,zorder=3,label='Wind/rain (cyclone record)')
ax.bar(1,water,bottom=wind,width=0.62,color='#e0b089',zorder=3,label='Surge & flood (separate records)')
ax.set_xticks([0,1]); ax.set_xticklabels(['Wind-attributed\n(Storm Events)','Total\n(NOAA, CPI-adj.)'])
ax.set_ylabel('Hurricane Harvey damage (\\$bn)'); ax.set_ylim(0,182)
ax.annotate('',xy=(0.5,total),xytext=(0.5,wind),arrowprops=dict(arrowstyle='<->',color='#777',lw=1.1))
ax.text(0.5,(wind+total)/2,f'  $\\sim${round(100*(1-wind/total))}% of total\n  missed by\n  wind only',fontsize=8.2,color='#555',va='center')
ax.text(0,wind+4,f'\\${wind:.0f}B',ha='center',fontsize=9,color=NAVY)
ax.text(1,total+4,f'\\${total:.0f}B',ha='center',fontsize=9,color='#222')
ax.legend(fontsize=7.8,frameon=False,loc='upper left',bbox_to_anchor=(-0.02,1.02))
ax.spines[['top','right']].set_visible(False); ax.tick_params(length=3)
plt.tight_layout(); plt.savefig(_OUT+'fig_harvey_gap.pdf'); plt.close()
print("drivers: wind bins",len(xw1),"rain bins",len(xr1),f"| zero-damage share over all cells {overall:.1f}%")

# ===== predicted (wind-channel function) vs actual total damage, by storm =====
d=p.assign(lnv=np.log(p.vlocal),lnr=np.log(p.peak_precip)).dropna(subset=['vlocal','peak_precip']).copy()
m=pf.fepois("prop ~ lnv + lnr | fips",data=d,vcov={"CRV1":"storm_id"})
b=m.coef(); d['pred']=np.exp(d.fips.map(county_effects(m))+b['lnv']*d.lnv+b['lnr']*d.lnr)
g=d.dropna(subset=['pred']).groupby('storm_id').agg(pred=('pred','sum'),act_total=('total_dd','sum')).reset_index()
nm=pd.read_csv(_OUT+"hurdat2_storm_metrics.csv")[['storm_id','storm_name']]; g=g.merge(nm,on='storm_id',how='left')
g[['pred','act_total']]=g[['pred','act_total']]/1e9; g=g[(g.act_total>0.1)&(g.pred>0)].copy()
UNDER=4/3                                                   # actual more than a third above predicted = under-predicted by more than 25%
g['under']=g.act_total/g.pred>UNDER
# storms named in the text, keyed by name and year (names recur), with label offsets in points
g['key']=g.storm_name.str.upper()+' '+g.storm_id.str[4:8]
LABELS={'HARVEY 2017':(-8,-13,'right'),'KATRINA 2005':(-8,9,'right'),'WILMA 2005':(22,-20,'left'),'ALLISON 2001':(8,-2,'left'),
        'MICHAEL 2018':(-26,30,'right'),'IAN 2022':(30,-3,'left'),'IDA 2021':(-42,13,'right'),'IRMA 2017':(-14,14,'right')}
fig,ax=plt.subplots(figsize=(6.2,4.9)); lim=[0.08,120]
ax.plot(lim,lim,'-',color='#999',lw=1,zorder=1)
ax.fill_between(lim,lim,lim[0],color='#f3ede6',alpha=0.5,zorder=0)
ax.text(5.5,0.22,'under-predicted',color='#b08a6a',fontsize=8.6,ha='center',va='center')
wd=g[~g.under]; uf=g[g.under]
ax.scatter(wd.act_total,wd.pred,s=40,color=NAVY,zorder=4,edgecolor='white',lw=0.5,label='Within 25% of actual, or above')
ax.scatter(uf.act_total,uf.pred,s=46,marker='s',color=ORANGE,zorder=4,edgecolor='white',lw=0.5,label='Under-predicted by more than 25%')
for _,r in g.iterrows():
    if r.key in LABELS:
        dx,dy,ha=LABELS[r.key]
        ax.annotate(str(r.storm_name).title(),(r.act_total,r.pred),fontsize=7.4,color='#333',xytext=(dx,dy),textcoords='offset points',ha=ha,va='center',
                    zorder=6,arrowprops=dict(arrowstyle='-',color='#777',lw=0.6,shrinkA=1,shrinkB=3))
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
ax.grid(True,which='major',color=GRID,lw=0.6,zorder=0)
ax.set_xlabel('Actual total damage (\\$bn)'); ax.set_ylabel('Predicted by wind-channel function (\\$bn)')
ax.legend(fontsize=8.0,frameon=False,loc='upper left'); ax.set_aspect('equal')
ax.spines[['top','right']].set_visible(False); ax.tick_params(length=3)
plt.tight_layout(); plt.savefig(_OUT+'fig_fitted_storms.pdf'); plt.close()
_named=g[g.key.isin(LABELS)].assign(ratio=lambda x:x.pred/x.act_total).sort_values('act_total',ascending=False)
print("predicted/actual for the storms named in the text:",{r.key.title():round(r.ratio,2) for r in _named.itertuples()})
assert len(_named)==len(LABELS), "a storm named in the text is missing from the figure"
