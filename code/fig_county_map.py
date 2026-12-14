import os as _os
def _dir(v): return v if v.endswith(("/","\\")) else v+"/"
_DATA=_dir(_os.environ.get("HURR_DATA","/mnt/user-data/uploads/"))
_OUT =_dir(_os.environ.get("HURR_OUT","/mnt/user-data/outputs/"))
import pandas as pd, numpy as np, geopandas as gpd, warnings; warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'pdf.fonttype':42,'ps.fonttype':42})

cty=pd.read_csv(_OUT+"county_percapita.csv")[["fips","per_capita"]]
gdf=gpd.read_file(_DATA+"cb_2018_us_county_500k.shp")[["GEOID","STATEFP","geometry"]]
gdf["fips"]=gdf.GEOID.astype(int)
conus=~gdf.STATEFP.isin(["02","15","60","66","69","72","78"])      # drop AK, HI, territories
gdf=gdf[conus].to_crs(5070)
gdf=gdf.merge(cty,on="fips",how="left")
gdf.loc[gdf.per_capita<=0,"per_capita"]=np.nan                      # zero -> treated as no-data (gray)

cmap=LinearSegmentedColormap.from_list("burden",["#fff7ec","#fdd49e","#fc8d59","#d7301f","#7f0000"])
norm=LogNorm(vmin=1,vmax=4000)
states=gdf.dissolve(by="STATEFP")

fig,ax=plt.subplots(figsize=(11,6.8))
gdf.plot(ax=ax,column="per_capita",cmap=cmap,norm=norm,linewidth=0.05,edgecolor="#ffffff",
         missing_kwds={"color":"#e8e8e6","edgecolor":"#ffffff","linewidth":0.05})
states.boundary.plot(ax=ax,color="#5f5f5f",linewidth=0.45)
ax.set_axis_off(); ax.set_aspect("equal")

sm=ScalarMappable(cmap=cmap,norm=norm); sm.set_array([])
cb=fig.colorbar(sm,ax=ax,orientation="horizontal",fraction=0.035,pad=0.02,aspect=42,
                ticks=[1,10,100,1000,4000])
cb.ax.set_xticklabels(["$1","$10","$100","$1,000","$4,000"])
cb.set_label("Climate-attributable hurricane damage per resident ($/yr, log scale)",fontsize=10.5)
cb.ax.tick_params(labelsize=9,length=3)
# no-data swatch
ax.add_patch(plt.Rectangle((0.012,0.07),0.022,0.035,transform=ax.transAxes,facecolor="#e8e8e6",edgecolor="#999",lw=0.5))
ax.text(0.04,0.088,"No recorded tropical-cyclone damage",transform=ax.transAxes,fontsize=8.6,va="center",color="#444")
plt.tight_layout()
plt.savefig(_OUT+"fig_county_map.pdf",bbox_inches="tight")
plt.close()
print("saved; nonzero counties mapped:",gdf.per_capita.notna().sum())
