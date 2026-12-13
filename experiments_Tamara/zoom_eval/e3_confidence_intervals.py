"""E3 label check: 95 % confidence intervals by a cluster bootstrap over students (tiles).

Input:  experiments_Tamara/results/zoom_runs/t15_matched.csv (238 human head-direction labels, online_004)
Output: experiments_Tamara/results/zoom_runs/t15_confidence_intervals.csv
The crops of one student are not independent, so whole tiles are resampled (2,000 resamples, seed 0).
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "zoom_runs"
m = pd.read_csv(ROOT / "t15_matched.csv")
m["att_ok"] = (m.att_human == m.att_system).astype(int)
tiles = m.tile_id.unique()
rng = np.random.default_rng(0)
rows = []
for col, name in [("correct", "direction_accuracy"), ("att_ok", "attentive_vs_not_accuracy")]:
    g = m.groupby("tile_id")[col].agg(["sum", "count"])
    stats = []
    for _ in range(2000):
        s = g.loc[rng.choice(tiles, len(tiles), replace=True)]
        stats.append(s["sum"].sum() / s["count"].sum())
    per_tile = g["sum"] / g["count"]
    rows.append(dict(metric=name, n_labels=len(m), n_tiles=len(tiles),
                     value_pct=round(100 * m[col].mean(), 1),
                     ci95_low=round(100 * np.percentile(stats, 2.5), 1),
                     ci95_high=round(100 * np.percentile(stats, 97.5), 1),
                     per_tile_min=round(100 * per_tile.min(), 1),
                     per_tile_max=round(100 * per_tile.max(), 1)))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "t15_confidence_intervals.csv", index=False)
print(out.to_string(index=False))
