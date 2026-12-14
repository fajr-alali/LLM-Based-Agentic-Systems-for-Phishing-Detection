"""Step 5. Plot F1 against CPU time per email for every configuration.

    python steps/step5_figure.py

Writes figures/f1_vs_time.png from results/metrics.csv.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from _common import FIGURES, RESULTS

M = pd.read_csv(os.path.join(RESULTS, "metrics.csv")).set_index("configuration")
points = [
    ("Baseline", "TF-IDF + SVD + LR baseline", "#1B1B1B", "s", True, (8, 0, "left")),
    ("Qwen2.5-0.5B, calibrated", "0.5B, calibrated", "#B07AA1", "o", True, (-9, 0, "right")),
    ("Qwen2.5-1.5B, calibrated", "1.5B, calibrated", "#2F5D8A", "o", True, (9, 0, "left")),
    ("Qwen2.5-0.5B, zero-shot, uncalibrated", "0.5B, uncalibrated", "#B07AA1", "o", False, (-9, 0, "right")),
    ("Qwen2.5-1.5B, zero-shot, uncalibrated", "1.5B, uncalibrated", "#2F5D8A", "o", False, (9, 0, "left")),
    ("Routing to 0.5B (calibrated), band 0.1-0.9", "Routing to 0.5B, band 0.1-0.9", "#B07AA1", "D", True, (-9, 0, "right")),
    ("Routing to 1.5B (calibrated), band 0.1-0.9", "Routing to 1.5B, band 0.1-0.9", "#2F5D8A", "D", True, (9, 0, "left")),
    ("Routing to 1.5B (calibrated), band 0.2-0.8", "Routing to 1.5B, band 0.2-0.8", "#2F5D8A", "^", True, (-9, 0, "right")),
]
fig, ax = plt.subplots(figsize=(7, 3.6))
for key, label, color, marker, filled, (dx, dy, ha) in points:
    r = M.loc[key]
    ax.errorbar(r.seconds_per_email, r.f1, yerr=[[r.f1 - r.f1_lo], [r.f1_hi - r.f1]], fmt=marker, color=color,
                mfc=color if filled else "white", mec="black" if filled else color, ms=6, capsize=2, lw=0.8)
    ax.annotate(label, (r.seconds_per_email, r.f1), xytext=(dx, dy), textcoords="offset points", fontsize=8,
                ha=ha, va="center", color="black" if filled else "#555555")
ax.set_xscale("log")
ax.set_xlim(1.5e-4, 40)
ax.set_ylim(-0.05, 1.08)
ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10], ["1 ms", "10 ms", "100 ms", "1 s", "10 s"])
ax.set_xlabel("CPU time per email (log scale)")
ax.set_ylabel("F1 on 400 test emails")
ax.text(0.02, 0.5, "Filled: LLM calibrated on validation data\nOpen: same LLM, uncalibrated",
        transform=ax.transAxes, fontsize=8, color="#555555", va="center")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.tight_layout()
out = os.path.join(FIGURES, "f1_vs_time.png")
fig.savefig(out, dpi=300)
print("saved", out)
