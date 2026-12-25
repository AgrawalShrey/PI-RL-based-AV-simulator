"""Draw what learning added to the physics.   Run after test_car.py."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("learning_gain.csv")))
names = [r["scenario"] for r in rows]
gain = [float(r["score_gain"]) for r in rows]
margin = [float(r["margin_95pct"]) for r in rows]
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.axvline(0, color="#888888", lw=1)
ax.errorbar(gain, range(len(rows)), xerr=margin, fmt="o", color="#257de0",
            ms=8, lw=2, capsize=0)
for k, (g, m) in enumerate(zip(gain, margin)):
    ax.text(g + m + 0.04, k, f"{g:+.2f}", va="center", fontsize=10, color="#191919")
ax.set_yticks(range(len(rows)), [n + (" (trained on)" if k == 0 else "")
                                 for k, n in enumerate(names)], color="#191919")
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xlabel("points per minute added to the score by learning (line: 95% confidence)",
              color="#666666")
ax.grid(axis="x", color="#e7e7e7", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(colors="#666666", length=0)
ax.tick_params(axis="y", labelcolor="#191919")
ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
fig.tight_layout()
fig.savefig("learning_gain.png", dpi=150)
print("Saved learning_gain.png")
