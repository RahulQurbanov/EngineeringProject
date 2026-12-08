"""
One command: camera (or a recorded session) -> calibration -> decisions -> CSV files.

LIVE (needs Raphael's capture_Raphael/capture/live.py):
    python decision_Rahul/AttentionDecider/run_demo.py --source live --student S01 --duration 120
    python decision_Rahul/AttentionDecider/run_demo.py --source live --student S01 --no-calibration     # zone unknown, attention only
REPLAY (no camera: test, fallback, or a session recorded earlier, e.g. Armaan's zoom_session.py output):
    python decision_Rahul/AttentionDecider/run_demo.py --source replay --session decision_Rahul/AttentionDecider/demo_data/session_example.csv --calib decision_Rahul/AttentionDecider/demo_data/calibration_example.csv

Output folder (default decision_Rahul/runs/<time>/, git-ignored):
    session.csv     what came in (T3 session format)         decision.csv   one row per student per second
    episodes.csv    inattention episodes (start, end, s)     summary.csv    one row per student (% attentive, episodes, ...)
    calibration.csv zone calibration (live only)
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd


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
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from attention_decider import AttentionDecider, ZONES, FACE_COLS, DECISION_COLS, read_session  # noqa: E402
from attention_time import TimeRules, summarize  # noqa: E402

SESSION_COLS = ["timestamp", "student_id", "face_present", "pred_gaze_yaw", "pred_gaze_pitch"] + FACE_COLS
CALIB_COLS = ["student_id", "zone", "pred_gaze_yaw", "pred_gaze_pitch"] + FACE_COLS


def load_frames_function(root, capture_dir=None):
    """Find and import frames() from Raphael's capture loop.
    Looks (in this order) in --capture-dir, <root>/capture_Raphael/capture/live.py, <root>/capture/live.py (the stub)."""
    import importlib
    cands = [capture_dir] if capture_dir else [os.path.join(root, "capture_Raphael"), root]
    for base in cands:
        if base and os.path.isfile(os.path.join(base, "capture", "live.py")):
            for m in [m for m in sys.modules if m == "capture" or m.startswith("capture.")]:
                del sys.modules[m]                            # forget an earlier 'capture' package
            sys.path.insert(0, os.path.abspath(base))
            try:
                mod = importlib.import_module("capture.live")
            except ImportError as e:
                sys.exit(f"Could not import {base}/capture/live.py: {e}\n(are opencv-python / mediapipe / the gaze model installed?)")
            print(f"[capture] using {mod.__file__}")
            return mod.frames
    sys.exit("No capture/live.py found (looked in capture_Raphael/capture/ and capture/). Use --source replay, or pass --capture-dir.")


def calibrate_live(frames_iter, student_id, zones, secs, countdown=3, prompt=print):
    """Phase per zone: countdown (frames are read and discarded, so no stale buffer), then `secs` seconds of samples.
    Driven by the frame timestamps, so it works for a real camera and for a fake source in tests."""
    rows, zone_i, state, phase_start = [], 0, "start", None
    for fr in frames_iter:
        t = float(fr["timestamp"])
        if state == "start":
            prompt(f"[calibration] look at: {zones[zone_i].upper()} in {countdown} s"); phase_start, state = t, "countdown"
        if state == "countdown" and t - phase_start >= countdown:
            prompt(f"[calibration] NOW look at {zones[zone_i].upper()} ({secs} s)"); phase_start, state = t, "collect"
        elif state == "collect":
            if int(fr.get("face_present", 1) or 0) == 1 and pd.notna(fr.get("pred_gaze_yaw")):
                rows.append({"student_id": student_id, "zone": zones[zone_i], **{k: fr.get(k) for k in CALIB_COLS[2:]}})
            if t - phase_start >= secs:
                zone_i += 1
                if zone_i == len(zones):
                    return pd.DataFrame(rows, columns=CALIB_COLS)
                prompt(f"[calibration] next: {zones[zone_i].upper()} in {countdown} s"); phase_start, state = t, "countdown"
    return pd.DataFrame(rows, columns=CALIB_COLS)          # source ended early


def _cell(v):
    return "" if (v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))) else str(v)


def run_session(frames_iter, dec, out_dir, duration=None, log=print):
    """Per frame: decide() and append to session.csv and decision.csv (flushed, so a crash keeps the data).
    At the end: close open episodes, write episodes.csv and summary.csv. Returns (decisions, episodes, summary)."""
    os.makedirs(out_dir, exist_ok=True)
    fs = fd = None; outs, n, t_origin, cols = [], 0, None, None
    try:
        for fr in frames_iter:
            if fs is None:                                    # the optional column person_present is kept if capture provides it
                cols = SESSION_COLS + (["person_present"] if "person_present" in fr else [])
                fs = open(os.path.join(out_dir, "session.csv"), "w", newline=""); fd = open(os.path.join(out_dir, "decision.csv"), "w", newline="")
                fs.write(",".join(cols) + "\n"); fd.write(",".join(DECISION_COLS) + "\n")
            t_origin = float(fr["timestamp"]) if t_origin is None else t_origin
            fr = dict(fr); fr["timestamp"] = round(float(fr["timestamp"]) - t_origin, 3)
            out = dec.decide(fr); outs.append(out)
            fs.write(",".join(_cell(fr.get(c)) for c in cols) + "\n")
            show = dict(out); show["attentive"] = "" if pd.isna(out["attentive"]) else int(out["attentive"])
            fd.write(",".join(_cell(show[c]) for c in DECISION_COLS) + "\n")
            fs.flush(); fd.flush(); n += 1
            if n % 10 == 0:
                log(f"  t={fr['timestamp']:.0f}s  {out['student_id']}: {out['status']:12s} direction={out['direction']:11s} zone={out['zone']}")
            if duration and fr["timestamp"] >= duration:
                break
    except KeyboardInterrupt:
        log("stopped by user")
    finally:
        for f in (fs, fd):
            if f:
                f.close()
    eps = dec.close(); dec_df = pd.DataFrame(outs)
    summ = summarize(dec_df, eps) if len(dec_df) else pd.DataFrame()
    eps.to_csv(os.path.join(out_dir, "episodes.csv"), index=False); summ.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    return dec_df, eps, summ


def replay_frames(path):
    """All students of a recorded session as ONE stream ordered by time (like a live class)."""
    for r in read_session(path).sort_values("timestamp").to_dict("records"):
        yield r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["live", "replay"], required=True)
    ap.add_argument("--session", help="replay: session CSV"); ap.add_argument("--calib", help="replay: calibration CSV (optional)")
    ap.add_argument("--student", default="S01"); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--zones", default=",".join(ZONES)); ap.add_argument("--calib-seconds", type=float, default=5)
    ap.add_argument("--no-calibration", action="store_true", help="zone unknown, attention only (online-video mode)")
    ap.add_argument("--duration", type=float, default=None, help="seconds of session after calibration")
    ap.add_argument("--correct-gaze", action="store_true", help="apply the gaze correction (off by default, see docs/gaze_check.md)")
    ap.add_argument("--capture-dir", default=None, help="folder that contains capture/live.py (default: capture_Raphael/, then the repo root)")
    for k, v in vars(TimeRules()).items():                    # every rule of the time rules can be changed: --side-deg 15, --on-s 8, ...
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v, help=f"time rule (default {v})")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rules = TimeRules(**{k: getattr(a, k) for k in vars(TimeRules())})
    out_dir = a.out or os.path.join(ROOT, "decision_Rahul", "runs", time.strftime("%Y%m%d_%H%M%S"))
    dec = AttentionDecider(correct_gaze=a.correct_gaze, rules=rules)

    if a.source == "replay":
        if not a.session:
            ap.error("--session is required for --source replay")
        if a.calib:
            dec.calibrate(pd.read_csv(a.calib))
        dec_df, eps, summ = run_session(replay_frames(a.session), dec, out_dir, a.duration)
    else:
        frames = load_frames_function(ROOT, a.capture_dir)
        try:
            it = frames(camera_index=a.camera, student_id=a.student); first = next(it)
        except NotImplementedError as e:
            sys.exit(f"Live capture is not available yet: {e}\nUse --source replay to test the decision layer.")
        import itertools
        it = itertools.chain([first], it)
        if not a.no_calibration:
            cal = calibrate_live(it, a.student, [z for z in a.zones.split(",") if z], a.calib_seconds)
            os.makedirs(out_dir, exist_ok=True); cal.to_csv(os.path.join(out_dir, "calibration.csv"), index=False)
            dec.calibrate(cal); print(f"[calibration] done: {cal.groupby('zone').size().to_dict()}")
        dec_df, eps, summ = run_session(it, dec, out_dir, a.duration)

    print(f"\nSaved to {out_dir}: session.csv, decision.csv, episodes.csv, summary.csv")
    if len(summ):
        print(summ.drop(columns="episode_times").to_string(index=False))
    return out_dir


if __name__ == "__main__":
    main()
