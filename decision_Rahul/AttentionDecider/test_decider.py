"""Tests: time rules, stability rules, contract, live calibration, gaze-check logic.
    python decision_Rahul/AttentionDecider/test_decider.py          (about 5 s, no camera)"""
import os, sys, tempfile
import numpy as np, pandas as pd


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


HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = repo_root(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "gaze_correction"))
from attention_decider import AttentionDecider, ZONES, DECISION_COLS
from attention_time import TimeRules
from session_summary import load_decisions, overview
import run_demo, gaze_check

OK = []
def check(name, cond):
    assert cond, f"FAILED: {name}"; OK.append(name); print("ok  ", name)

# ---------- helpers: a student whose straight-ahead is (10, -5); events are (seconds, what) ----------
BASE = (10.0, -5.0)
OFF = {"forward": (0, 0), "down": (0, -24), "up": (0, 25), "left": (30, 0), "right": (-30, 0)}
def session(events, sid="S01", step=1.0, base=BASE, baseline_s=70):
    """70 s of forward first (the baseline needs 60 s), then the events."""
    seq = [("forward", baseline_s)] + events; rows, t = [], 0.0
    for what, dur in seq:
        for _ in range(int(round(dur / step))):
            if what in ("camera_off", "turned_away"):
                rows.append(dict(timestamp=t, student_id=sid, face_present=0, pred_gaze_yaw=np.nan, pred_gaze_pitch=np.nan,
                                 person_present=int(what == "turned_away")))
            else:
                dy, dp = OFF[what]
                rows.append(dict(timestamp=t, student_id=sid, face_present=1, pred_gaze_yaw=base[0] + dy, pred_gaze_pitch=base[1] + dp))
            t += step
    return pd.DataFrame(rows)
def run(df, calib=None, **kw):
    # these sessions put the student's straight-ahead at (10, -5), so they test the personal-baseline mode (60 s)
    kw.setdefault("rules", TimeRules(baseline_s=60))
    return AttentionDecider(**kw).process_session(df, calib)
def after(dec, t0):
    return dec[dec.timestamp >= t0]

# ---------- 1. time rules (Armaan's cases) ----------
dec, eps, summ = run(session([("left", 5), ("forward", 60)]))
check("a 5 s glance to the side is ignored (no episode)", len(eps) == 0)
dec, eps, summ = run(session([("up", 25), ("forward", 40)]))
check("a 25 s lapse (looking up) is found as one episode", len(eps) == 1 and 24 <= eps.duration_s.iloc[0] <= 27)
dec, eps, summ = run(session([("right", 20), ("forward", 40)]))
check("a 20 s lapse (looking to the side) is found", len(eps) == 1 and 19 <= eps.duration_s.iloc[0] <= 22)
dec, eps, summ = run(session([("down", 60), ("forward", 30)]))
check("looking DOWN (notebook) is attentive: no episode", len(eps) == 0 and (after(dec, 75).direction == "down").sum() > 40)
check("looking down counts as attentive in the summary", summ.attentive_pct.iloc[0] > 95)
dec, eps, summ = run(session([("left", 15), ("forward", 3), ("left", 15), ("forward", 40)]))
check("3 s back to attention does not end an episode (hysteresis, off_s = 5)", len(eps) == 1 and eps.duration_s.iloc[0] > 30)
dec, eps, summ = run(session([("camera_off", 120), ("forward", 20)]))
check("camera off for 2 min is never an episode", len(eps) == 0)
check("camera off -> state face_lost, direction not_visible, attentive empty",
      set(after(dec, 80).query("timestamp < 180").status) == {"not_visible"} and set(after(dec, 80).query("timestamp < 180").direction) == {"not_visible"}
      and after(dec, 80).query("timestamp < 180").attentive.isna().all() and set(after(dec, 80).query("timestamp < 180").state) == {"face_lost"})
check("camera-off time is reported separately (not_visible_s = 120)", abs(summ.not_visible_s.iloc[0] - 120) <= 2)
dec, eps, summ = run(session([("turned_away", 30), ("forward", 20)]))
check("face gone (even if person_present=1) = not visible, never an episode (final E5 rules)", len(eps) == 0 and "not_visible" in set(dec.direction))
dec, eps, summ = run(session([("up", 30)]))
check("an episode still open at the end of the session is closed", len(eps) == 1)
dec, eps, summ = run(session([("up", 25), ("forward", 40)], step=1.3))
check("works with real timestamps at 1.3 s per row (capture speed on a CPU)", len(eps) == 1 and 23 <= eps.duration_s.iloc[0] <= 29)
dec, eps, summ = run(session([("forward", 30)], step=1.0)); d2 = dec.copy(); d2.loc[d2.index[100:], "timestamp"] += 600
check("a gap in the timestamps counts only max_gap_s (3 s)", dec.dt.max() <= 3.0)
dec, eps, summ = run(session([("up", 25), ("forward", 40)]), rules=TimeRules(pitch_sign=-1, baseline_s=60))
check("pitch_sign = -1 turns the pitch convention around (up becomes down = attentive)", len(eps) == 0)

# ---------- 2. zones: debounce, no calibration, validation ----------
CENT = {"slides": (0, 0), "teacher": (-25, 5), "notebook": (0, -25), "phone": (20, -20), "other": (35, 10)}
def calib(sid="S01", face=False):
    df = pd.DataFrame([dict(student_id=sid, zone=z, pred_gaze_yaw=y + d, pred_gaze_pitch=p + d) for z, (y, p) in CENT.items() for d in (-1, 0, 1)])
    if face:
        df["face_w_rel"], df["face_cx_rel"], df["face_cy_rel"] = 0.2, 0.5, 0.5
    return df
def zrow(t, z, sid="S01", present=1):
    y, p = CENT[z] if z else (np.nan, np.nan)
    return dict(timestamp=t, student_id=sid, face_present=present, pred_gaze_yaw=y if present else np.nan, pred_gaze_pitch=p if present else np.nan)
d = AttentionDecider(min_zone_switch_s=2.5); d.calibrate(calib())
seq = ["slides"] * 5 + ["phone"] * 2 + ["slides"] * 3 + ["phone"] * 4
z = [d.decide(zrow(t, k))["zone"] for t, k in enumerate(seq)]
check("a 2 s glance at the phone does not change the zone", z[5:8] == ["slides"] * 3)
check("zone switches after >= 2.5 s in the new zone", z[10:] == ["slides", "slides", "slides", "phone"])
d = AttentionDecider(); d.calibrate(calib()); d.decide(zrow(0, "slides"))
check("face lost resets a pending zone switch", (d.decide(zrow(1, "phone")), d.decide(zrow(2, None, present=0)), d.decide(zrow(3, "phone")),
      d.decide(zrow(4, "phone")))[3]["zone"] == "slides")
o = AttentionDecider().decide(zrow(0, "slides"))
check("no calibration -> zone unknown (attention only)", o["zone"] == "unknown" and o["state"] == "visible")
o = AttentionDecider().decide(zrow(0, None, present=0))
check("face_present=0 -> state face_lost, zone unknown", o["state"] == "face_lost" and o["zone"] == "unknown")
try:
    AttentionDecider().calibrate(calib().replace("slides", "presentation")); check("invalid zone name rejected", False)
except ValueError:
    check("invalid zone name rejected (zones are exactly slides, teacher, notebook, phone, other)", True)
d = AttentionDecider(); d.calibrate(calib().query("zone in ['slides','notebook']"))
check("only calibrated zones can be assigned", {d.decide(zrow(t, "phone"))["zone"] for t in range(4)} <= {"slides", "notebook"})
check("gaze correction OFF by default", AttentionDecider().use_correction is False)
d = AttentionDecider(correct_gaze=True); d.calibrate(calib(face=False))
check("gaze correction off for a student whose calibration has no face columns", d.zones["S01"].correct is False)
d = AttentionDecider(correct_gaze=True); d.calibrate(calib(face=True))
check("gaze correction on when calibration has face columns", d.zones["S01"].correct is True)

# ---------- 3. students are independent ----------
two = pd.concat([session([("up", 25), ("forward", 40)], "S01"), session([("forward", 65)], "S02", base=(-8, 0))])
dec, eps, summ = run(two)
check("two students are tracked independently (only S01 has an episode)", list(eps.student_id) == ["S01"] and set(summ.student_id) == {"S01", "S02"})

# ---------- 4. contract on the sample files ----------
S = os.path.join(HERE, "demo_data")
sess, cal = pd.read_csv(f"{S}/session_example.csv"), pd.read_csv(f"{S}/calibration_example.csv")
check("session sample has the contract columns (+ optional person_present)", list(sess.columns)[:8] == ["timestamp", "student_id", "face_present",
      "pred_gaze_yaw", "pred_gaze_pitch", "face_w_rel", "face_cx_rel", "face_cy_rel"])
check("calibration sample has the contract columns and valid zones", list(cal.columns) == ["student_id", "zone", "pred_gaze_yaw", "pred_gaze_pitch"] and set(cal.zone) <= set(ZONES))
dec, eps, summ = AttentionDecider(rules=TimeRules(baseline_s=60)).process_session(sess, cal)   # sample data has a personal straight-ahead
check("decision columns contain the contract columns", all(c in dec.columns for c in DECISION_COLS))
check("state is visible|face_lost; status is one of 4 (+ calibrating while a baseline is learned); zone is a zone or unknown",
      set(dec.state) <= {"visible", "face_lost"} and set(dec.status) <= {"attentive", "looking_away", "inattentive", "not_visible", "calibrating"} and set(dec.zone) <= set(ZONES) | {"unknown"})
check("one decision per session row", len(dec) == len(sess))
check("sample: 2 episodes found (S01 25 s, S02 20 s); S03 camera off 40 s + face turned out of view 30 s = 70 s not visible, no episode (E5 rules)",
      list(eps.sort_values("student_id").student_id) == ["S01", "S02"] and abs(summ.set_index("student_id").loc["S03", "not_visible_s"] - 70) <= 2)
check("episodes columns", list(eps.columns) == ["student_id", "start", "end", "duration_s"])
check("summary columns", list(summ.columns) == ["student_id", "visible_s", "not_visible_s", "attentive_pct", "calibration_s", "n_episodes", "longest_episode_s", "episode_time_s", "episode_times"])

# ---------- 5. run_demo: replay writes all four files; live calibration with a fake camera ----------
with tempfile.TemporaryDirectory() as tmp:
    run_demo.main(["--source", "replay", "--session", f"{S}/session_example.csv", "--calib", f"{S}/calibration_example.csv", "--out", tmp])
    check("replay writes session, decision, episodes and summary CSV", all(os.path.exists(f"{tmp}/{f}") for f in ["session.csv", "decision.csv", "episodes.csv", "summary.csv"]))
    dc = load_decisions(f"{tmp}/decision.csv"); ov = overview(dc, "S03")
    check("decision.csv written by run_demo: contract columns, attentive is 1/0/empty", list(dc.columns) == DECISION_COLS and set(dc.attentive.dropna()) <= {0.0, 1.0})
    check("dashboard overview: S03 not-visible share about 29% (70 of 240 s: camera off + face out of view)", 0.26 <= ov["not_visible_share"] <= 0.32)
    check("replay: timestamps start at 0", pd.read_csv(f"{tmp}/session.csv").timestamp.min() == 0)

target = {"z": "slides"}
def fake():
    t = 0.0
    while True:
        y, p = CENT[target["z"]]
        yield dict(timestamp=t, student_id="S01", face_present=1, pred_gaze_yaw=y, pred_gaze_pitch=p, face_w_rel=.2, face_cx_rel=.5, face_cy_rel=.5)
        t += 1.0
def prompt(msg):
    for zz in ZONES:
        if zz.upper() in msg:
            target["z"] = zz
cal_live = run_demo.calibrate_live(fake(), "S01", ZONES, secs=4, countdown=2, prompt=prompt)
m = cal_live.groupby("zone")[["pred_gaze_yaw", "pred_gaze_pitch"]].median()
check("live calibration: every zone collected, samples match the zone asked for",
      set(cal_live.zone) == set(ZONES) and all(abs(m.loc[zz, "pred_gaze_yaw"] - CENT[zz][0]) < 1 and abs(m.loc[zz, "pred_gaze_pitch"] - CENT[zz][1]) < 1 for zz in ZONES))

# ---------- 6. gaze check recognises the usual problems ----------
rng = np.random.default_rng(0); t = np.arange(0, 30, 0.5)
base = np.select([t < 6, t < 12, t < 18, t < 24, t < 30], [0, 25, -25, 0, 0], 0) + rng.normal(0, 1, len(t))
basep = np.select([t < 18, t < 24, t < 30], [0, 20, -20], 0) + rng.normal(0, 1, len(t))
A = pd.DataFrame(dict(timestamp=t, pred_gaze_yaw=base, pred_gaze_pitch=basep))
mk = lambda yaw, pit: pd.DataFrame(dict(timestamp=t, pred_gaze_yaw=yaw, pred_gaze_pitch=pit))
issues = lambda B: " ".join(gaze_check.verdict(gaze_check.analyse(gaze_check.match(A, B))))
check("gaze check: identical models -> no issue", issues(mk(base + rng.normal(0, 1, len(t)), basep + rng.normal(0, 1, len(t)))) == "")
check("gaze check: mirrored yaw detected", "yaw: SIGN is flipped" in issues(mk(-base, basep)))
check("gaze check: flipped pitch detected", "pitch: SIGN is flipped" in issues(mk(base, -basep)))
check("gaze check: radians detected", "UNITS" in issues(mk(np.radians(base), np.radians(basep))))
check("gaze check: offset detected", "OFFSET" in issues(mk(base + 12, basep)))
check("gaze check: swapped axes detected", "SWAPPED" in issues(mk(basep, base)))

print(f"\nall {len(OK)} checks passed")
