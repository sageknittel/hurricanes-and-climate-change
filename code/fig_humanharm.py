import os as _os
def _dir(v): return v if v.endswith(("/","\\")) else v+"/"
_DATA=_dir(_os.environ.get("HURR_DATA","/mnt/user-data/uploads/"))
_OUT =_dir(_os.environ.get("HURR_OUT","/mnt/user-data/outputs/"))
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10.5,
 'axes.linewidth':0.7,'axes.edgecolor':'#333333','pdf.fonttype':42,'ps.fonttype':42,
 'xtick.major.width':0.7,'ytick.major.width':0.7,'xtick.color':'#333','ytick.color':'#333',
 'axes.labelcolor':'#222','text.color':'#222'})
NAVY='#1f4d5f'; ORANGE='#c8622d'; Z=1.96; GRID='#e7e3dd'

fig,(axA,axB)=plt.subplots(1,2,figsize=(7.4,3.4),gridspec_kw={'width_ratios':[1.25,1.0]})

# ---------- Panel A: channel specialization (main-effect elasticities) ----------
# rows top->bottom: Property, Deaths, Injuries
rowsA=['Property \\$','Deaths','Injuries']
ypos={2:'Property',1:'Deaths',0:'Injuries'}
import json
R=json.load(open(_OUT+'results.json'))   # single source of truth
wind={'Property':R['table1_prop']['lnv'],'Deaths':R['table1_deaths']['lnv'],'Injuries':R['table1_injuries']['lnv']}
rain={'Property':R['table1_prop']['lnr'],'Deaths':R['table1_deaths']['lnr'],'Injuries':R['table1_injuries']['lnr']}
order=['Property \\$','Deaths','Injuries']; key=['Property','Deaths','Injuries']
yc=[2,1,0]
off=0.16
axA.axvline(0,color='#888',lw=0.9,ls='--',zorder=1)
for y,k in zip(yc,key):
    b,se=wind[k]; axA.errorbar(b,y+off,xerr=Z*se,fmt='o',color=NAVY,ms=6,capsize=3,lw=1.5,zorder=3)
    b,se=rain[k]; axA.errorbar(b,y-off,xerr=Z*se,fmt='s',color=ORANGE,ms=6,capsize=3,lw=1.5,zorder=3)
axA.set_yticks(yc); axA.set_yticklabels(order)
axA.set_ylim(-0.6,2.6); axA.set_xlim(-1.2,6.4)
axA.set_xlabel('Elasticity (% change in expected outcome per 1% in hazard)',fontsize=8.6)
axA.set_title('Channel specialization',fontsize=10.5,pad=8)
for s in ['top','right']: axA.spines[s].set_visible(False)
axA.tick_params(length=3)
# legend
from matplotlib.lines import Line2D
legA=[Line2D([0],[0],marker='o',color=NAVY,lw=0,ms=6,label='Local wind'),
      Line2D([0],[0],marker='s',color=ORANGE,lw=0,ms=6,label='Rainfall')]
axA.legend(handles=legA,loc='lower right',frameon=False,fontsize=8.8,handletextpad=0.4)

# ---------- Panel B: compounding (interaction coefficients) ----------
# rows top->bottom: Deaths, Injuries
wxr={'Deaths':R['table4_deaths']['wxr'],'Injuries':R['table4_injuries']['wxr']}
wxh={'Deaths':R['table4_deaths']['wxh'],'Injuries':R['table4_injuries']['wxh']}
ycB=[1,0]; keyB=['Deaths','Injuries']
axB.axvline(0,color='#888',lw=0.9,ls='--',zorder=1)
for y,k in zip(ycB,keyB):
    b,se=wxr[k]; axB.errorbar(b,y+off,xerr=Z*se,fmt='D',color=NAVY,ms=5.5,capsize=3,lw=1.5,zorder=3)
    b,se=wxh[k]; axB.errorbar(b,y-off,xerr=Z*se,fmt='^',color=ORANGE,ms=6.5,capsize=3,lw=1.5,zorder=3)
axB.set_yticks(ycB); axB.set_yticklabels(['Deaths','Injuries'])
axB.set_ylim(-0.6,1.6); axB.set_xlim(-0.2,2.5)
axB.set_xlabel('Interaction coefficient',fontsize=8.6)
axB.set_title('Compounding',fontsize=10.5,pad=8)
for s in ['top','right']: axB.spines[s].set_visible(False)
axB.tick_params(length=3)
legB=[Line2D([0],[0],marker='D',color=NAVY,lw=0,ms=5.5,label='Wind $\\times$ rainfall'),
      Line2D([0],[0],marker='^',color=ORANGE,lw=0,ms=6.5,label='Wind $\\times$ heat')]
axB.legend(handles=legB,loc='lower right',frameon=False,fontsize=8.8,handletextpad=0.4)

plt.tight_layout(w_pad=2.0)
plt.savefig(_OUT+'fig_human_harm.pdf'); plt.close()
print('saved')
