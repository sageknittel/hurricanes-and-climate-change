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

import json
_J=json.load(open(_OUT+"results.json")); _R=_J["windgrid"]   # single source of truth
# six-decimal grid when wind_robustness.py has run (same grid; avoids rounding the three-decimal values a second time)
Rmaxs=_R["Rmax_km"]; alphas=_R["alpha"]; B=np.array(_J["windgrid_unrounded"]["beta"] if "windgrid_unrounded" in _J else _R["beta"])

cmap=LinearSegmentedColormap.from_list('no',[NAVY,'#f4f4f2',ORANGE])
norm=TwoSlopeNorm(vmin=B.min(),vcenter=3.0,vmax=B.max())
fig,ax=plt.subplots(figsize=(6.2,4.8))
im=ax.imshow(B,origin='lower',cmap=cmap,norm=norm,aspect='auto',
             extent=[-0.5,len(alphas)-0.5,-0.5,len(Rmaxs)-0.5])
# contour at beta=3 (the cube) in grid coords
AX,AY=np.meshgrid(np.arange(len(alphas)),np.arange(len(Rmaxs)))
cs=ax.contour(AX,AY,B,levels=[3.0],colors='#222',linewidths=1.4,linestyles='--')
ax.clabel(cs,fmt={3.0:'cube ($V^3$)'},fontsize=8,inline=True)
for ii in range(len(Rmaxs)):
    for jj in range(len(alphas)):
        val=B[ii,jj]; tc='white' if (val<2.55 or val>3.55) else '#222'
        ax.text(jj,ii,f'{val:.2f}',ha='center',va='center',fontsize=8.2,color=tc)
# baseline marker (Rmax=50, alpha=0.6)
bi=Rmaxs.index(50); bj=alphas.index(0.6)
ax.add_patch(plt.Rectangle((bj-0.5,bi-0.5),1,1,fill=False,edgecolor='#111',lw=2.0))
ax.set_xticks(range(len(alphas))); ax.set_xticklabels([f'{a:g}' for a in alphas])
ax.set_yticks(range(len(Rmaxs))); ax.set_yticklabels([f'{r:g}' for r in Rmaxs])
ax.set_xlabel(r'Decay exponent $\alpha$'); ax.set_ylabel(r'Radius of maximum wind $R_{\max}$ (km)')
cb=fig.colorbar(im,ax=ax,fraction=0.046,pad=0.03); cb.set_label(r'Wind elasticity $\beta$')
cb.ax.axhline((3.0-B.min())/(B.max()-B.min())*0+0,color='none')  # noop
ax.set_title('') 
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.tick_params(length=3)
plt.tight_layout(); plt.savefig(_OUT+'fig_wind_heatmap.pdf'); plt.close()
print('beta range: %.2f to %.2f' % (B.min(),B.max()))
print('baseline (50,0.6): %.2f' % B[bi,bj])
