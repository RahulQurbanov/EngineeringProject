"""
Evaluate the time rules on a scripted session (Trello T17): what each person did, and when, is known from the script,
so we can count found / missed episodes, false alarms and how late the system reacts.

  python experiments_Tamara/end_to_end_tests/evaluate_scripted_session.py \
      --script experiments_Tamara/end_to_end_tests/script_template.csv \
      --decisions runs/scripted_decisions.csv --episodes runs/scripted_episodes.csv \
      --out experiments_Tamara/end_to_end_tests/results/scripted

Script CSV (one row per action, times in seconds from the START OF THE RECORDING; student_id = the ID the system gave
that person, read it from the overlay video / live window):
    student_id,start,end,action
    S01,0,60,forward
    S01,60,90,down
    S01,90,95,glance        <- short look away, must NOT become an episode
    S01,95,115,side         <- must become an episode (10 s rule)
actions:  forward | down (writing)        -> attentive, an episode here is a FALSE ALARM
          glance (shorter than on_s)       -> must not trigger, an episode here is a FALSE ALARM
          side | up | away (>= on_s long)  -> an episode is EXPECTED
          camera_off                       -> must be "not_visible", never an episode
Output: <out>_segments.csv (one row per scripted action) and <out>_scores.csv (totals), printed as tables.
"""
import argparse
from pathlib import Path

import pandas as pd

EXPECT = {"side": True, "up": True, "away": True, "forward": False, "down": False, "glance": False, "camera_off": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--decisions", required=True, help="*_decisions.csv from live_zoom.py / live_onnx_demo.py / run_demo.py")
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--on-s", type=float, default=10.0, help="episode length used in the run")
    ap.add_argument("--tolerance-s", type=float, default=2.0, help="an episode that starts this close before a segment counts for it")
    ap.add_argument("--out", default="scripted")
    a = ap.parse_args()

    sc = pd.read_csv(a.script)
    sc["action"] = sc.action.str.strip().str.lower()
    bad = set(sc.action) - set(EXPECT)
    if bad:
        raise SystemExit(f"unknown actions in the script: {bad}; allowed: {sorted(EXPECT)}")
    dec = pd.read_csv(a.decisions)
    eps = pd.read_csv(a.episodes)
    for d in (sc, dec, eps):
        d["student_id"] = d.student_id.astype(str)

    rows = []
    for r in sc.itertuples():
        e = eps[(eps.student_id == r.student_id) & (eps.start < r.end) & (eps.end > r.start)]          # overlaps
        started = eps[(eps.student_id == r.student_id) & (eps.start >= r.start - a.tolerance_s) & (eps.start < r.end)]
        d = dec[(dec.student_id == r.student_id) & (dec.timestamp >= r.start) & (dec.timestamp < r.end)]
        expected = EXPECT[r.action] and (r.end - r.start) >= a.on_s
        found = len(e) > 0
        out = dict(student_id=r.student_id, action=r.action, start=r.start, end=r.end, expected_episode=expected,
                   episode_found=found, samples=len(d),
                   share_attentive=round((d.status == "attentive").mean(), 2) if len(d) else None,
                   share_not_visible=round((d.status == "not_visible").mean(), 2) if len(d) else None)
        if expected:
            out["result"] = "found" if found else "MISSED"
            if found:   # the system shows red on_s seconds after the episode start
                out["flagged_after_s"] = round(max(0.0, e.start.min() + a.on_s - r.start), 1)
        elif r.action == "camera_off":
            out["result"] = "FALSE ALARM" if len(started) else (
                "ok" if len(d) and out["share_not_visible"] >= 0.5 else "check: not shown as not visible")
        else:   # an episode that only runs on into this segment (end delay of the rules) is not a false alarm
            out["result"] = "FALSE ALARM" if len(started) else "ok"
        rows.append(out)
    seg = pd.DataFrame(rows)

    exp = seg[seg.expected_episode]
    neg = seg[~seg.expected_episode]
    scores = pd.DataFrame([dict(
        expected_episodes=len(exp), found=int((exp.result == "found").sum()), missed=int((exp.result == "MISSED").sum()),
        recall=round((exp.result == "found").mean(), 2) if len(exp) else None,
        segments_that_must_not_trigger=len(neg), false_alarms=int((neg.result == "FALSE ALARM").sum()),
        mean_flagged_after_s=round(exp.flagged_after_s.mean(), 1) if "flagged_after_s" in exp and exp.flagged_after_s.notna().any() else None,
        episodes_outside_the_script=int(sum(
            not ((sc.student_id == x.student_id) & (sc.start < x.end) & (sc.end > x.start)).any() for x in eps.itertuples())))])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    seg.to_csv(f"{a.out}_segments.csv", index=False)
    scores.to_csv(f"{a.out}_scores.csv", index=False)
    print(seg.to_string(index=False))
    print()
    print(scores.T.to_string(header=False))


if __name__ == "__main__":
    main()
