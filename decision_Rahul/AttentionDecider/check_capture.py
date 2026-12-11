"""
Check Raphael's frames() against the contract (docs/INTERFACES.md) - run it on the real camera before the demo, and when reviewing his PR.

    python decision_Rahul/AttentionDecider/check_capture.py                 # contract check on ~15 live rows
    python decision_Rahul/AttentionDecider/check_capture.py --directions    # + guided 30 s: which sign does left/right/up/down give?
Options: --rows 15  --camera 0  --capture-dir <folder that contains capture/live.py>
"""
import argparse, math, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_demo import load_frames_function, repo_root  # noqa: E402

COLS = ["timestamp", "student_id", "face_present", "pred_gaze_yaw", "pred_gaze_pitch", "face_w_rel", "face_cx_rel", "face_cy_rel"]
SCHEDULE = [("centre", 0, 6), ("left", 6, 12), ("right", 12, 18), ("up", 18, 24), ("down", 24, 30)]
isnum = lambda v: v is not None and not (isinstance(v, float) and math.isnan(v))


def validate(rows, wall_s, student):
    res = []
    def add(level, name, detail=""):
        res.append((level, name, detail))
    d = pd.DataFrame(rows)
    miss = [c for c in COLS if c not in d.columns]
    add("FAIL" if miss else "PASS", "all session columns are present", f"missing {miss}" if miss else "")
    if miss:
        return res
    ts = d.timestamp.astype(float).values; step = np.diff(ts)
    add("PASS" if (np.all(step > 0)) else "FAIL", "timestamps increase")
    med = float(np.median(step)) if len(step) else float("nan")
    add("PASS" if 0.5 <= med <= 2.0 else "FAIL", "about 1 row per second", f"median step {med:.2f} s")
    add("PASS" if abs(ts[0]) < 5 else "WARN", "timestamps start near 0 (seconds since start)", f"first = {ts[0]:.2f}")
    if len(ts) > 3 and wall_s > 0:
        ratio = (ts[-1] - ts[0]) / wall_s
        add("PASS" if 0.7 <= ratio <= 1.4 else "WARN", "rows arrive in real time (no stale / buffered frames)", f"timestamps advanced {ratio:.2f}x wall clock")
    add("PASS" if set(d.face_present.astype(int)) <= {0, 1} else "FAIL", "face_present is 0 or 1")
    add("PASS" if (d.student_id.astype(str) == student).all() else "FAIL", f"student_id = {student}")
    vis, lost = d[d.face_present.astype(int) == 1], d[d.face_present.astype(int) == 0]
    if len(vis):
        y, p = vis.pred_gaze_yaw.astype(float), vis.pred_gaze_pitch.astype(float)
        add("PASS" if np.isfinite(y).all() and np.isfinite(p).all() else "FAIL", "gaze present when face_present = 1")
        add("PASS" if (y.abs() <= 180).all() and (p.abs() <= 90).all() else "FAIL", "angles inside +-180 / +-90 degrees")
        add("WARN" if len(vis) >= 8 and max(y.abs().max(), p.abs().max()) < 1.6 else "PASS", "angles look like DEGREES (not radians)",
            f"largest |angle| = {max(y.abs().max(), p.abs().max()):.2f}")
        f = vis[["face_w_rel", "face_cx_rel", "face_cy_rel"]].astype(float)
        add("PASS" if ((f > 0) & (f <= 1)).all().all() else "FAIL", "face_w_rel / face_cx_rel / face_cy_rel are fractions in (0, 1]")
    else:
        add("WARN", "no row with a face was seen: stand in front of the camera and run again")
    if len(lost):
        add("PASS" if not lost.pred_gaze_yaw.map(isnum).any() else "FAIL", "gaze empty when face_present = 0")
    else:
        add("INFO", "no face-lost row seen (cover the camera for 3 s to test that case)")
    return res


def directions(it, student):
    print("\nGuided recording, 30 s, camera fixed. Look to YOUR OWN left/right. Follow the prompts.")
    rows, t0, shown = [], None, -1
    for fr in it:
        t = float(fr["timestamp"]); t0 = t if t0 is None else t0; rel = t - t0
        for i, (name, s, e) in enumerate(SCHEDULE):
            if s <= rel < e and i != shown:
                print(f"  t={rel:4.0f}s  look {name.upper()}"); shown = i
        if rel >= 30:
            break
        rows.append({**fr, "rel": rel})
    d = pd.DataFrame(rows); d = d[d.face_present.astype(int) == 1]
    out = []
    for name, s, e in SCHEDULE:
        x = d[(d.rel >= s + 1) & (d.rel < e)]                       # skip the first second of every segment (eyes still moving)
        out.append(dict(direction=name, n=len(x), yaw=round(x.pred_gaze_yaw.astype(float).mean(), 1), pitch=round(x.pred_gaze_pitch.astype(float).mean(), 1)))
    tab = pd.DataFrame(out); print("\n" + tab.to_string(index=False))
    g = tab.set_index("direction")
    sy = "POSITIVE" if g.loc["left", "yaw"] > g.loc["right", "yaw"] else "NEGATIVE"; sp = "POSITIVE" if g.loc["up", "pitch"] > g.loc["down", "pitch"] else "NEGATIVE"
    print(f"\nlive model: looking LEFT gives yaw {sy};  looking UP gives pitch {sp}")
    print("\nABT model convention (Armaan, checked on MPIIFaceGaze): looking UP gives POSITIVE pitch, looking DOWN gives negative pitch.")
    if sp == "POSITIVE":
        print("PITCH OK: same as the ABT model. The attention rules (forward / down / up) can be used as they are.")
    else:
        print("PITCH IS FLIPPED: run the demo with  --pitch-sign -1  (or flip the sign once inside capture/live.py). Otherwise looking down would count as looking up.")
    print("Yaw sign does NOT matter for attention (left and right count the same) and zones use each student's own calibration.")
    print("A mirrored camera image flips yaw only, never pitch.")
    print("Write the result in docs/gaze_check.md. Full comparison with the ABT model: python decision_Rahul/gaze_correction/gaze_check.py")
    d[["rel", "pred_gaze_yaw", "pred_gaze_pitch"]].rename(columns={"rel": "timestamp"}).to_csv("live_l2cs.csv", index=False)
    print("saved live_l2cs.csv (timestamp relative to the start of this recording)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", type=int, default=15); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--student", default="S01"); ap.add_argument("--capture-dir", default=None); ap.add_argument("--directions", action="store_true")
    a = ap.parse_args()
    frames = load_frames_function(repo_root(HERE), a.capture_dir)
    it = frames(camera_index=a.camera, student_id=a.student)
    t0 = time.time(); rows = []
    try:
        for fr in it:
            rows.append(dict(fr))
            if len(rows) == 1:
                print(f"first row after {time.time() - t0:.1f} s: {fr}")
            if len(rows) >= a.rows:
                break
    except NotImplementedError as e:
        sys.exit(f"capture/live.py is still the stub: {e}")
    res = validate(rows, time.time() - t0, a.student)
    for lvl, name, det in res:
        print(f"{lvl:5s} {name}" + (f"   ({det})" if det else ""))
    fails = sum(r[0] == "FAIL" for r in res); warns = sum(r[0] == "WARN" for r in res)
    print(f"\n{'CONTRACT OK' if not fails else 'CONTRACT NOT MET'}: {fails} fail, {warns} warning(s)")
    if a.directions and not fails:
        directions(frames(camera_index=a.camera, student_id=a.student), a.student)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
