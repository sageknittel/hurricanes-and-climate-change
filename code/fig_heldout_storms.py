"""
fig_heldout_storms.py -- held-out prediction of each storm's losses by a wind-only and by the two-channel
loss function (main-text figure). Reads heldout_storm_predictions.csv and results.json, both written by
attribution_extras.py, and writes fig_heldout_storms.pdf.

Each storm is dropped in turn and predicted from loss functions estimated on the other storms. Wind-only:
total loss on log local wind alone. Two-channel: the wind channel (log wind, log rainfall) plus the water
channel (log rainfall). Storms with at least $10 million of recorded loss are drawn; a prediction below
$1 million is drawn at that floor.
"""
import os as _os, json
def _dir(v): return v if v.endswith(("/", "\\")) else v + "/"
_DATA = _dir(_os.environ.get("HURR_DATA", "/mnt/user-data/uploads/"))
_OUT = _dir(_os.environ.get("HURR_OUT", "/mnt/user-data/outputs/"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 10.5,
    'axes.linewidth': 0.7, 'axes.edgecolor': '#333333', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'xtick.major.width': 0.7, 'ytick.major.width': 0.7, 'xtick.color': '#333', 'ytick.color': '#333',
    'axes.labelcolor': '#222', 'text.color': '#222'})
NAVY = '#1f4d5f'; TEAL = '#2e7d5b'

RES = json.load(open(_OUT + "results.json")); H = RES["heldout_storms"]
ho = pd.read_csv(_OUT + "heldout_storm_predictions.csv")
L = ho[ho.recorded >= 1e7].copy(); FLOOR = 1e6
big = L.recorded >= 1e9
NAMES = {"AL092017": ("Harvey", (5, 0), "left"), "AL122005": ("Katrina", (5, 6), "left"),
         "AL092008": ("Ike", (6, 0), "left"), "AL142018": ("Michael", (24, -24), "left")}
money = {1e6: "$1M", 1e7: "$10M", 1e8: "$100M", 1e9: "$1B", 1e10: "$10B", 1e11: "$100B"}

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharex=True, sharey=True)
for ax, (k, title, col) in zip(axs, [("wind_only", "Wind-only loss function", NAVY),
                                     ("two_channel", "Two-channel loss function", TEAL)]):
    xs = np.logspace(6.5, 12, 50)
    ax.fill_between(xs, xs / 2, xs * 2, color="#e9e9e9", lw=0, zorder=0)
    ax.plot(xs, xs, ls="--", color="#777", lw=0.8, zorder=1)
    y = L[k].clip(lower=FLOOR)
    ax.scatter(L.recorded[~big], y[~big], s=10, color=col, alpha=0.45, lw=0, zorder=3)
    ax.scatter(L.recorded[big], y[big], s=22, color=col, edgecolor="white", lw=0.4, zorder=4)
    for sid, (nm, off, ha) in NAMES.items():
        r = L[L.storm_id == sid].iloc[0]
        ax.annotate(nm, (r.recorded, max(r[k], FLOOR)), xytext=off, textcoords="offset points", fontsize=7.6, va="center", ha=ha, color="#333",
                    arrowprops=dict(arrowstyle="-", color="#777", lw=0.6, shrinkA=1, shrinkB=3) if nm == "Michael" else None)
    a = H[k]
    ax.text(0.03, 0.97, f"Storms over \\$1 billion\n(n = {H['storms_over_1bn']}): median error ×{a['median_error_factor']:.1f};\n"
                        f"{a['within_factor_2']:.0%} within ×2",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8, color="#333")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(5e6, 3e11); ax.set_ylim(5e5, 6e11)
    fmt = FuncFormatter(lambda v, _: money.get(v, ""))
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title, loc="left", fontsize=10.5); ax.set_xlabel("Recorded loss (2025 USD)")
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=3)
axs[0].set_ylabel("Predicted loss, storm held out")
for ax, letter in zip(axs, "ab"):
    ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=11.5, va="bottom")
plt.tight_layout(); plt.savefig(_OUT + "fig_heldout_storms.pdf"); plt.close()
print("held-out accuracy, storms over $1 billion:", {k: H[k] for k in ("wind_only", "two_channel")})
