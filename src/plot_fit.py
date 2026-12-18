"""Fitted versus actual iPhone sales (Section 7.1, figure of the calibration).

Uses the estimates with gamma fixed at 0.00042 from results/estimates.json (run
estimate_bass.py first). Writes figures/fig_fit_iphone.png and results/iphone_quarterly_fit.csv.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from common import FIG, RES, write_csv
from estimate_bass import load_data

D = load_data()
run = json.load(open(RES / "estimates.json"))["runs"]["gamma_fixed_0.00042 (Table 2)"]
pred, trend, S = np.array(run["fitted"]), np.array(run["trend"]), D["S"]
n = len(S)
x = np.arange(n)

fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(x, pred, color="#257de0", lw=2, label="Fitted (price-dependent Bass with seasonal factors)")
ax.plot(x, trend, color="#666666", lw=1.2, ls="--", label="Fitted trend without seasonal factors")
ax.scatter(x, S, s=22, color="#191919", zorder=3, edgecolor="white", linewidth=1,
           label="Actual (Apple 10-Q/10-K filings)")
ax.set_xticks(x[::4])
ax.set_xticklabels([D["labels"][i] for i in x[::4]], fontsize=8)
ax.set_ylabel("iPhone units sold per quarter (million)")
ax.grid(axis="x", visible=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_ylim(0, None)
fig.tight_layout()
fig.savefig(FIG / "fig_fit_iphone.png")

write_csv(RES / "iphone_quarterly_fit.csv",
          ["calendar_quarter", "units_million", "asp_usd", "fitted_units_million", "trend_units_million"],
          [[D["labels"][k], round(S[k], 3), round(D["P"][k], 1), round(pred[k], 3), round(trend[k], 3)]
           for k in range(n)])
print(f"wrote figures/fig_fit_iphone.png and results/iphone_quarterly_fit.csv ({n} quarters)")
