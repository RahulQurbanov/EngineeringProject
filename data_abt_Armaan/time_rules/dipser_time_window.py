"""
Which time window matches human attention labels best? (DIPSER: real lecture, desk camera per student,
attention labelled every second by 4 experts.)  Run:  python time_rules/dipser_time_window.py
Compares, per student second, the time rules' output with the expert label (3 = attentive, 2 = less attentive):
  - raw direction rule (no smoothing), majority smoothing over 3-60 s, and episode status for on_s = 5-60 s.
Metric: balanced accuracy (mean of the recalls of the two classes; 0.5 = chance). Students are never mixed:
every student gets his own baseline, so there is no training and no leakage.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from attention_time import TimeRules, run_session  # noqa: E402

abt = pd.read_csv(HERE.parent / "ABTs" / "abt_dipser.csv")
h, m, s = (abt.second.str.split("_", expand=True).astype(int)[i] for i in range(3))
abt["timestamp"] = h * 3600 + m * 60 + s
abt["timestamp"] -= abt.groupby("subject_id").timestamp.transform("min")
abt["student_id"] = abt.subject_id.str[-2:]
y = (abt.sort_values(["timestamp"]).reset_index(drop=True))


def score(rules, column):
    dec, eps = run_session(y, rules)
    d = dec.merge(y[["timestamp", "student_id", "attention"]], on=["timestamp", "student_id"])
    d = d[d[column] != ""]
    pred = d[column].astype(int) if column != "status" else (d.status != "inattentive").astype(int)
    truth = (d.attention == 3).astype(int)
    per = {sid: round(balanced_accuracy_score((g.attention == 3).astype(int), pred[g.index]), 3)
           if g.attention.nunique() > 1 else None for sid, g in d.groupby("student_id")}
    return round(balanced_accuracy_score(truth, pred), 3), per, eps


rows = []
ba, per, _ = score(TimeRules(smooth_s=0.5), "attentive_raw")
rows.append(dict(method="raw direction, no smoothing", window_s=0, balanced_accuracy=ba, **per))
for w in (3, 5, 10, 15, 30, 60):
    ba, per, _ = score(TimeRules(smooth_s=w), "attentive_smoothed")
    rows.append(dict(method="majority smoothing", window_s=w, balanced_accuracy=ba, **per))
for on in (5, 10, 15, 30, 60):
    ba, per, eps = score(TimeRules(smooth_s=5, on_s=on), "status")
    rows.append(dict(method="episodes (smooth 5 s)", window_s=on, balanced_accuracy=ba, n_episodes=len(eps), **per))
res = pd.DataFrame(rows)
out = HERE.parent / "ABTs" / "time_window_dipser.csv"
res.to_csv(out, index=False)
print("share attentive (label 3):", round((y.attention == 3).mean(), 3), "rows", len(y))
print(res.to_string(index=False))
