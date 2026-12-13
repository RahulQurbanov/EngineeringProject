"""Writes the SYNTHETIC demo files in decision_Rahul/AttentionDecider/demo_data/ (made-up students, to demo the formats and the dashboard).
    python decision_Rahul/AttentionDecider/make_samples.py
Events per student (seconds): what the time rules should find is written in the comments."""
import os, sys, tempfile
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_demo import main as run_main  # noqa: E402

S = os.path.join(HERE, "demo_data"); os.makedirs(S, exist_ok=True); rng = np.random.default_rng(7)
# (yaw, pitch) of "straight ahead" per student; pitch < 0 = looking down
BASE = {"S01": (10, -5), "S02": (-8, 0), "S03": (20, -10)}
# (start, end, what): forward | down | up | side | camera_off | turned_away
EVENTS = {
    "S01": [(0, 100, "forward"), (100, 105, "side"), (105, 150, "forward"), (150, 175, "up"), (175, 240, "forward")],   # 5 s glance ignored, 25 s lapse found
    "S02": [(0, 60, "forward"), (60, 120, "down"), (120, 140, "side"), (140, 200, "down"), (200, 240, "forward")],      # writing = attentive, 20 s lapse found
    "S03": [(0, 80, "forward"), (80, 120, "camera_off"), (120, 200, "forward"), (200, 230, "turned_away"), (230, 240, "forward")],  # camera off and face out of view: not visible, not counted
}
OFFS = {"forward": (0, 0), "down": (0, -24), "up": (0, 25), "side": (32, 0)}
rows = []
for sid, ev in EVENTS.items():
    for t in range(240):
        what = next(w for a, b, w in ev if a <= t < b); by, bp = BASE[sid]
        if what in ("camera_off", "turned_away"):
            rows.append(dict(timestamp=float(t), student_id=sid, face_present=0, pred_gaze_yaw=np.nan, pred_gaze_pitch=np.nan,
                             face_w_rel=np.nan, face_cx_rel=np.nan, face_cy_rel=np.nan, person_present=int(what == "turned_away")))
        else:
            dy, dp = OFFS[what]
            rows.append(dict(timestamp=float(t), student_id=sid, face_present=1, pred_gaze_yaw=round(by + dy + rng.normal(0, 2), 2),
                             pred_gaze_pitch=round(bp + dp + rng.normal(0, 2), 2), face_w_rel=0.22, face_cx_rel=0.5, face_cy_rel=0.45, person_present=1))
pd.DataFrame(rows).round(3).to_csv(os.path.join(S, "session_example.csv"), index=False)
cal = []
for sid, (by, bp) in BASE.items():                      # synthetic zone calibration around each student's own straight ahead
    for z, (dy, dp) in {"slides": (0, 0), "teacher": (-30, 5), "notebook": (0, -24), "phone": (22, -26), "other": (45, 15)}.items():
        for _ in range(5):
            cal.append(dict(student_id=sid, zone=z, pred_gaze_yaw=round(by + dy + rng.normal(0, 2), 2), pred_gaze_pitch=round(bp + dp + rng.normal(0, 2), 2)))
pd.DataFrame(cal).to_csv(os.path.join(S, "calibration_example.csv"), index=False)
out = run_main(["--source", "replay", "--session", os.path.join(S, "session_example.csv"), "--calib", os.path.join(S, "calibration_example.csv"),
                "--out", tempfile.mkdtemp()])
for f, name in [("decision.csv", "decision_example.csv"), ("episodes.csv", "episodes_example.csv"), ("summary.csv", "summary_example.csv")]:
    t = pd.read_csv(os.path.join(out, f))
    for c in ("attentive", "in_episode"):
        if c in t:
            t[c] = t[c].astype("Int64")                    # 1 / 0 / empty, not 1.0
    t.to_csv(os.path.join(S, name), index=False)
print("demo data written to", S)
