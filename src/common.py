"""Paths and plotting style shared by the scripts."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.grid": True,
                     "grid.color": "#e0e0e0", "grid.linewidth": 0.6,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
BLACK, RED, BLUE, GREY = "#111111", "#d62728", "#1f77b4", "#777777"


def bn(J):
    """US$ million -> US$ billion."""
    return J / 1e3


def write_csv(path, header, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
