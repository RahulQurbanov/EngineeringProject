"""
How well do the time rules (direction + 10 s episodes) agree with the experts on the real classroom table (DIPSER, 5 students)?
    python decision_Rahul/models/evaluate_time_rules.py
Writes decision_Rahul/models/results/time_rules_dipser.csv (default rules) and time_rules_sensitivity.csv (settings sweep).
Scored on the rows after the first 60 s (the straight-ahead baseline needs them). Experts: attention 3 = attentive, 2 = less attentive.
"""
import itertools, os, sys, warnings
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "AttentionDecider"))
from attention_time import run_session, TimeRules  # noqa: E402


def repo_root(start):
    """The repo root = the nearest parent folder that contains decision_Rahul/ (or set the environment variable REPO_ROOT)."""
    if os.environ.get("REPO_ROOT"):
        return os.path.abspath(os.environ["REPO_ROOT"])
    p = os.path.abspath(start)
    while True:
        if os.path.isdir(os.path.join(p, "decision_Rahul")):
            return p
        if os.path.dirname(p) == p:
            raise SystemExit("Could not find the repo root (the folder that contains decision_Rahul/). Run from inside the repo, or set REPO_ROOT.")
        p = os.path.dirname(p)


def find_abt(root):
    """Armaan's ABT folder = the folder that holds abt_dipser.csv (under data_abt_Armaan/, data/abt/ or data/). Or set ABT_DIR."""
    if os.environ.get("ABT_DIR"):
        return os.path.abspath(os.environ["ABT_DIR"])
    for base in ("data_abt_Armaan", os.path.join("data", "abt"), "data"):
        for dp, _, files in os.walk(os.path.join(root, base)):
            if "abt_dipser.csv" in files:
                return dp
    raise SystemExit("Could not find Armaan's ABT files (abt_dipser.csv) under data_abt_Armaan/ or data/abt/. Set ABT_DIR=<folder> to point to them.")


def secs(v):
    h, m, s = [float(x) for x in str(v).split("_")]; return h * 3600 + m * 60 + s


d = pd.read_csv(os.path.join(find_abt(repo_root(HERE)), "abt_dipser.csv")); d["timestamp"] = d["second"].map(secs)
sess = pd.DataFrame(dict(timestamp=d.timestamp, student_id=d.subject_id, face_present=d.pred_gaze_yaw.notna().astype(int),
                         pred_gaze_yaw=d.pred_gaze_yaw, pred_gaze_pitch=d.pred_gaze_pitch))
lab = d[["timestamp", "subject_id", "attention"]].rename(columns={"subject_id": "student_id"})


def score(rules):
    dec, eps = run_session(sess, rules)
    m = dec.merge(lab, on=["timestamp", "student_id"]); first = m.groupby("student_id").timestamp.transform("min")
    m = m[(m.timestamp - first >= 60) & (m.attentive_smoothed != "")]
    y = (m.attention == 3).astype(int); p = m.attentive_smoothed.astype(int); inep = m.in_episode == 1; less = m.attention == 2
    return dict(rows=len(m), balanced_acc_smoothed=round(balanced_accuracy_score(y, p), 3), balanced_acc_unsmoothed=round(balanced_accuracy_score(y, m.attentive_raw.astype(int)), 3),
                predicted_attentive=round(p.mean(), 2), experts_attentive=round(y.mean(), 2), episodes=len(eps),
                recall_less_attentive_time_in_episodes=round((inep & less).sum() / less.sum(), 2),
                precision_episode_time_that_experts_call_less_attentive=round((inep & less).sum() / max(inep.sum(), 1), 2),
                base_rate_less_attentive=round(less.mean(), 2))


out = os.path.join(HERE, "results"); os.makedirs(out, exist_ok=True)
default = pd.DataFrame([score(TimeRules())]); default.to_csv(os.path.join(out, "time_rules_dipser.csv"), index=False); print(default.T.to_string(header=False))
rows = []
for side, up, down, on in itertools.product([10, 15, 20], [10, 15], [15, 25], [10, 5]):
    r = score(TimeRules(side_deg=side, up_deg=up, down_deg=down, on_s=on))
    rows.append(dict(side_deg=side, up_deg=up, down_deg=down, on_s=on, balanced_acc=r["balanced_acc_smoothed"], episodes=r["episodes"],
                     recall=r["recall_less_attentive_time_in_episodes"], precision=r["precision_episode_time_that_experts_call_less_attentive"]))
pd.DataFrame(rows).sort_values("balanced_acc", ascending=False).to_csv(os.path.join(out, "time_rules_sensitivity.csv"), index=False)
print("saved time_rules_dipser.csv and time_rules_sensitivity.csv in", out)
