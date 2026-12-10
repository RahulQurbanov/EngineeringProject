"""Live ONNX gaze demo (Hicham) with terminal output and CSV streaming, connected to the time rules.

Run from the repo root:   python capture_Raphael/capture/live_onnx_demo.py [--camera 0] [--fps 1]
Dashboards (second terminal):
    streamlit run dashboard_Rahul/streamlit/live_gaze_app.py      # live: status per student + raw angles
    streamlit run dashboard_Rahul/streamlit/app.py                # afterwards: upload the session CSV

Writes to data_abt_Armaan/results/ (git-ignored), all with the same time stamp in the name:
  live_gaze_stream_<ts>.csv   every processed frame, every face: raw gaze and head angles (for the live charts)
  live_session_<ts>.csv       the session CSV of docs/INTERFACES.md: one row per student per sample (--fps, default 1),
                              timestamp = seconds since start, student_id S01, S02 ... (faces followed by position)
  live_decisions_<ts>.csv     the time-rule decision for every session row (direction, status, in_episode), live
  live_episodes_<ts>.csv, live_summary_<ts>.csv   written when you press Q
Uses the same model (resnet50_gaze.onnx, pitch < 0 = looking down) and the same time rules as the rest of the system.
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from uniface import RetinaFace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data_abt_Armaan" / "time_rules"))
from data_abt_Armaan.src.extract_features import GazeModel, head_pose   # noqa: E402
from attention_time import AttentionTracker, TimeRules, run_session, summarize   # noqa: E402
from live_zoom import StudentTracker, person_area                    # noqa: E402

RESULTS = ROOT / "data_abt_Armaan" / "results"
STREAM_FIELDS = ["timestamp", "frame", "face_id", "student_id", "face_present", "face_conf",
                 "n_faces", "gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch", "head_roll"]
SESSION_FIELDS = ["timestamp", "student_id", "face_present", "pred_gaze_yaw", "pred_gaze_pitch",
                  "face_w_rel", "face_cx_rel", "face_cy_rel", "person_present"]
DECISION_FIELDS = ["timestamp", "student_id", "direction", "attentive_raw", "attentive_smoothed", "in_episode", "status"]
COLOURS = {"attentive": (60, 180, 60), "looking_away": (0, 170, 255), "inattentive": (40, 40, 220), "not_visible": (150, 150, 150)}


def writer(path, fields):
    fh = path.open("w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    fh.flush()
    return fh, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--fps", type=float, default=1.0, help="session/decision samples per second (contract: 1)")
    ap.add_argument("--on-s", type=float, default=TimeRules().on_s, help="episode starts after this many seconds")
    a = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    paths = {k: RESULTS / f"live_{k}_{ts}.csv" for k in ("gaze_stream", "session", "decisions", "episodes", "summary")}
    fs, ws = writer(paths["gaze_stream"], STREAM_FIELDS)
    fss, wss = writer(paths["session"], SESSION_FIELDS)
    fsd, wsd = writer(paths["decisions"], DECISION_FIELDS)

    detector, gaze = RetinaFace(), GazeModel()
    rules = TimeRules(on_s=a.on_s)
    rules_tracker, students = AttentionTracker(rules), StudentTracker(keep_s=20)
    camera = cv2.VideoCapture(a.camera)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    print("Live ONNX gaze demo. Press Q to quit.")
    print(f"Live data: {paths['session'].name}, {paths['decisions'].name}")
    print("Look at the screen first (about a minute = your 'straight ahead'), then try writing, looking away, ...\n")
    t0, next_sample, frame_number, status = time.monotonic(), 0.0, 0, {}
    session_rows = []
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read webcam frame.")
            frame_number += 1
            t = round(time.monotonic() - t0, 3)
            h, w = frame.shape[:2]
            faces = sorted([f for f in detector.detect(frame) if float(f.confidence) >= 0.5],
                           key=lambda f: (f.bbox_xyxy[2] - f.bbox_xyxy[0]) * (f.bbox_xyxy[3] - f.bbox_xyxy[1]), reverse=True)
            boxes = [(max(0, f.bbox_xyxy[0]), max(0, f.bbox_xyxy[1]), min(w, f.bbox_xyxy[2]), min(h, f.bbox_xyxy[3])) for f in faces]
            assigned, _ = students.update(boxes, t)
            by_box = {tuple(b): sid for sid, b in assigned.items()}
            results = {}
            print(f"\nFrame {frame_number} | t {t:.1f} s | Faces detected: {len(faces)}", flush=True)
            if not faces:
                ws.writerow(dict(timestamp=t, frame=frame_number, face_id=-1, face_present=0, n_faces=0))
            for face_id, (face, b) in enumerate(zip(faces, boxes)):
                x1, y1, x2, y2 = map(int, b)
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                yaw, pitch = gaze(frame[y1:y2, x1:x2])
                try:
                    hy, hp, hr = head_pose(face.landmarks, w, h)
                except Exception:
                    hy = hp = hr = float("nan")
                sid = by_box.get(tuple(b), "")
                results[sid] = (yaw, pitch, (x1, y1, x2, y2))
                print(f"{sid or 'Face ' + str(face_id)} | conf {float(face.confidence):.3f} | gaze yaw {yaw:.1f}° "
                      f"pitch {pitch:.1f}° | head yaw {hy:.1f}° pitch {hp:.1f}° | {status.get(sid, '')}", flush=True)
                ws.writerow(dict(timestamp=t, frame=frame_number, face_id=face_id, student_id=sid, face_present=1,
                                 face_conf=round(float(face.confidence), 4), n_faces=len(faces), gaze_yaw=round(yaw, 3),
                                 gaze_pitch=round(pitch, 3), head_yaw=round(hy, 3), head_pitch=round(hp, 3), head_roll=round(hr, 3)))
            fs.flush()

            if t >= next_sample:                                  # one session row per student per sample (1 fps)
                next_sample = t + 1.0 / a.fps
                for sid, tr in students.tracks.items():
                    row = dict(timestamp=t, student_id=sid, face_present=0)
                    if sid in results:
                        yaw, pitch, (x1, y1, x2, y2) = results[sid]
                        row.update(face_present=1, pred_gaze_yaw=round(yaw, 3), pred_gaze_pitch=round(pitch, 3),
                                   face_w_rel=round((x2 - x1) / w, 4), face_cx_rel=round((x1 + x2) / 2 / w, 4),
                                   face_cy_rel=round((y1 + y2) / 2 / h, 4), person_present=1)
                    else:
                        row["person_present"] = int(person_area(frame, tr["box"]))
                    session_rows.append(row)
                    wss.writerow(row)
                    d = rules_tracker.update(row)
                    status[sid] = d["status"]
                    wsd.writerow(d)
                fss.flush()
                fsd.flush()

            for sid, (yaw, pitch, (x1, y1, x2, y2)) in results.items():
                col = COLOURS.get(status.get(sid), (0, 255, 0))
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                length = max(40, int((x2 - x1) * 1.2))
                end = (int(cx - length * np.sin(np.radians(yaw))), int(cy - length * np.sin(np.radians(pitch))))
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
                cv2.putText(frame, f"{sid} {status.get(sid, '')}  Y:{yaw:.0f} P:{pitch:.0f}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                cv2.arrowedLine(frame, (cx, cy), end, (255, 255, 0), 2)
            cv2.putText(frame, f"Faces: {len(faces)}   t = {t:.0f} s   Q = quit", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Live ONNX Gaze Demo", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        for fh in (fs, fss, fsd):
            fh.close()
        if session_rows:
            import pandas as pd
            dec, eps = run_session(pd.DataFrame(session_rows), rules)
            eps.to_csv(paths["episodes"], index=False)
            summ = summarize(dec, eps)
            summ.to_csv(paths["summary"], index=False)
            print("\n" + summ.to_string(index=False))
        print(f"\nStopped. Files in {RESULTS}: live_*_{ts}.csv  (session CSV can be opened in dashboard_Rahul/streamlit/app.py)")


if __name__ == "__main__":
    main()
