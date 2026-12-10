"""
LIVE Zoom attention view: grab the Zoom window from the screen (or play a recording in real time), find every
student, run gaze per student, apply the time rules, and show the gallery with coloured boxes while it runs.

Students are found AUTOMATICALLY (default): faces are detected on the whole frame and followed by position, so no
tile layout has to be written by hand and it adapts when Zoom changes the gallery (people join/leave, screen share
with a webcam strip, speaker view). A fixed layout from layouts.json can still be used with --layout-name.

  # screen (macOS: allow Terminal in System Settings > Privacy & Security > Screen Recording)
  python time_rules/live_zoom.py --screen --model ../models/resnet50_gaze.onnx
  python time_rules/live_zoom.py --screen --region 0,80,1440,800 ...     # only this part of the screen (pixels)
  # a recording, played as if it were live (same code path; good for rehearsing the demo)
  python time_rules/live_zoom.py --video test_online_video.mov --model ../models/resnet50_gaze.onnx
  # the laptop webcam (one or more people in front of it), same model and rules
  python time_rules/live_zoom.py --camera 0 --model ../models/resnet50_gaze.onnx
  # fixed tiles instead of automatic students
  python time_rules/live_zoom.py --video online_005.mp4 --layout-file layouts.json --layout-name online_005.mp4 ...

Window: q = stop. Writes <out>_session.csv, _decisions.csv, _episodes.csv, _summary.csv (+ _overlay.mp4 with --record).
Colours: green attentive · amber looking away (< on_s so far) · red inattentive episode · grey not visible.

Automatic mode, how it works and its limits:
  - every cycle: RetinaFace on the whole frame -> faces (min size --min-face px) -> matched to the known students by
    distance (Hungarian-free greedy match, within 0.6 x face size); an unmatched face becomes a new student S01, S02 ...
  - a student whose face is not found keeps his last box for --keep-s seconds: if that area still shows a person
    (not a flat avatar) he counts as "away" (turned away), otherwise "not visible"; after --keep-s he is dropped
  - IDs follow screen POSITIONS, not identities: if Zoom reshuffles the gallery, a student can get another ID.
    The window shows "layout changed" when most faces jump at once.
  - faces in a shared slide or photo are also faces: use --region to grab only the gallery / webcam strip.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from attention_time import AttentionTracker, TimeRules, run_session, summarize  # noqa: E402
from zoom_session import Gaze, tiles                                           # noqa: E402

COLOURS = {"attentive": (60, 180, 60), "looking_away": (0, 170, 255), "inattentive": (40, 40, 220), "not_visible": (150, 150, 150)}
SESSION_FIELDS = ["timestamp", "student_id", "face_present", "pred_gaze_yaw", "pred_gaze_pitch",
                  "face_w_rel", "face_cx_rel", "face_cy_rel", "person_present", "tile_id"]


# ----------------------------------------------------------------------------- sources
class ScreenSource:
    def __init__(self, region, monitor):
        import mss
        self.sct = mss.mss()
        mon = self.sct.monitors[monitor]
        self.box = mon if not region else {"left": mon["left"] + region[0], "top": mon["top"] + region[1],
                                           "width": region[2], "height": region[3]}

    def read(self):
        return np.ascontiguousarray(np.array(self.sct.grab(self.box))[:, :, :3])


class CameraSource:
    """A webcam (one or several people in front of it)."""
    def __init__(self, index):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            sys.exit(f"Could not open camera {index}")

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None


class VideoSource:
    """Plays a recording at real speed: returns the frame that belongs to the current wall-clock time."""
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.t0 = time.monotonic()

    def read(self):
        i = int((time.monotonic() - self.t0) * self.fps)
        if i >= self.n:
            return None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = self.cap.read()
        return frame if ok else None


# ----------------------------------------------------------------------------- students
def detect_faces(det, img, min_face):
    """Faces on the whole frame, as (x0, y0, x1, y1) in pixels, largest first."""
    H, W = img.shape[:2]
    scale = 1.0 if W <= 1920 else 1920 / W                      # keep RetinaFace fast on big screens
    small = cv2.resize(img, (int(W * scale), int(H * scale))) if scale < 1 else img
    out = []
    for f in det.detect(small):
        if f.confidence < 0.5:
            continue
        x0, y0, x1, y1 = [v / scale for v in f.bbox_xyxy]
        if min(x1 - x0, y1 - y0) >= min_face:
            out.append((max(0, x0), max(0, y0), min(W, x1), min(H, y1)))
    return sorted(out, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)


class StudentTracker:
    """Follows faces by position; each confirmed track = one student (S01, S02, ...).

    - a face becomes a student only after it was seen `confirm` times (stray detections - posters, reflections,
      someone walking past - never become students)
    - a face is matched to the nearest track within `radius` x face size (people move, lean in to write, turn)
    - with one face and one student on screen they are always the same person (laptop webcam)
    - a tentative face not seen again within `tentative_s` is forgotten; a student is dropped after `keep_s`
    """
    def __init__(self, keep_s, confirm=3, radius=1.5, tentative_s=3.0):
        self.keep_s, self.confirm, self.radius, self.tentative_s = keep_s, confirm, radius, tentative_s
        self.all, self.next, self.next_key = {}, 1, 0

    @property
    def tracks(self):
        return {tr["sid"]: tr for tr in self.all.values() if tr["sid"]}

    def update(self, boxes, t):
        free = dict(self.all)
        assigned, jumped = {}, 0
        confirmed = [k for k, tr in free.items() if tr["sid"]]
        for b in boxes:
            cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])
            best, bd = None, None
            if len(boxes) == 1 and len(confirmed) == 1 and confirmed[0] in free:
                best = confirmed[0]                                    # one person, one student: same person
            else:
                for k, tr in free.items():
                    d = np.hypot(cx - tr["cx"], cy - tr["cy"])
                    if d <= self.radius * max(s, tr["s"]) and (bd is None or d < bd or (tr["sid"] and not free[best]["sid"])):
                        best, bd = k, d
            if best is None:
                best, self.next_key = f"_k{self.next_key}", self.next_key + 1
                self.all[best] = dict(sid=None, hits=0)
                jumped += 1
            else:
                free.pop(best)
            tr = self.all[best]
            tr.update(cx=cx, cy=cy, s=s, box=b, seen=t, hits=tr["hits"] + 1)
            if tr["sid"] is None and tr["hits"] >= self.confirm:
                tr["sid"], self.next = f"S{self.next:02d}", self.next + 1
            if tr["sid"]:
                assigned[tr["sid"]] = b
        for k in [k for k, tr in self.all.items()
                  if t - tr["seen"] > (self.keep_s if tr["sid"] else self.tentative_s)]:
            del self.all[k]                                            # gone for good
        changed = len(boxes) >= 3 and jumped >= 0.5 * len(boxes)
        if changed:                                                    # Zoom re-arranged the screen: the old positions
            for k in [k for k, tr in self.all.items() if tr["seen"] != t]:   # are meaningless, so drop them (not "away")
                del self.all[k]
        return assigned, changed


def person_area(frame, box, grow=1.6):
    """Area around the last face box: is there still a person (not a flat avatar / black tile)?"""
    H, W = frame.shape[:2]
    cx, cy, s = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(box[2] - box[0], box[3] - box[1]) * grow
    x0, y0, x1, y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    a = frame[y0:y1, x0:x1]
    return a.size > 0 and float(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).std()) > 12


# ----------------------------------------------------------------------------- drawing
def draw_box(frame, p0, p1, label, status):
    col = COLOURS.get(status, (255, 255, 255))
    cv2.rectangle(frame, p0, p1, col, 5)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, p0, (p0[0] + tw + 10, p0[1] + th + 10), col, -1)
    cv2.putText(frame, label, (p0[0] + 5, p0[1] + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--screen", action="store_true")
    src.add_argument("--video")
    src.add_argument("--camera", type=int, default=None, help="webcam index (0 = built-in camera)")
    ap.add_argument("--region", default=None, help="x,y,w,h of the part of the screen to watch (pixels)")
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--layout-file", default=None, help="fixed tiles instead of automatic students")
    ap.add_argument("--layout-name", default=None)
    ap.add_argument("--model", default="models/resnet50_gaze.onnx")
    ap.add_argument("--min-face", type=float, default=40, help="automatic mode: ignore faces smaller than this (px)")
    ap.add_argument("--keep-s", type=float, default=20, help="automatic mode: keep a student this long without a face")
    ap.add_argument("--out", default="live_zoom")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--record", action="store_true", help="also write <out>_overlay.mp4")
    ap.add_argument("--no-window", action="store_true", help="headless test (implies --record)")
    ap.add_argument("--no-live-csv", action="store_true",
                    help="do not write data_abt_Armaan/results/live_decisions_<time>.csv while running "
                         "(that file feeds the live dashboard, dashboard_Rahul/streamlit/live_gaze_app.py)")
    for k, v in TimeRules().__dict__.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v)
    a = ap.parse_args()
    rules = TimeRules(**{k: getattr(a, k) for k in TimeRules().__dict__})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    fixed = None
    if a.layout_file:
        name = a.layout_name or (Path(a.video).name if a.video else None)
        fixed = tiles(json.loads(Path(a.layout_file).read_text())[name])
        tile_sid = {t: f"S{i + 1:02d}" for i, t in enumerate(fixed)}
    region = [int(v) for v in a.region.split(",")] if a.region else None
    source = (VideoSource(a.video) if a.video else CameraSource(a.camera) if a.camera is not None
              else ScreenSource(region, a.monitor))

    from uniface import RetinaFace
    det, gaze = RetinaFace(), Gaze(a.model)
    rules_tracker = AttentionTracker(rules)
    students = StudentTracker(a.keep_s)
    away, last_t, state, sess_rows = {}, {}, {}, []
    writer, t0, changed_until = None, time.monotonic(), -1
    live = None                                                  # live_decisions_<time>.csv for the live dashboard
    if not a.no_live_csv:
        res = Path(__file__).resolve().parents[1] / "results"
        res.mkdir(parents=True, exist_ok=True)
        live_path = res / f"live_decisions_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        live = open(live_path, "w", newline="")
        live_w = csv.DictWriter(live, fieldnames=["timestamp", "student_id", "direction", "attentive_raw",
                                                  "attentive_smoothed", "in_episode", "status"], extrasaction="ignore")
        live_w.writeheader()
        print(f"live dashboard file: {live_path}")
    print("automatic students" if fixed is None else f"{len(fixed)} fixed tiles", "- press q in the window to stop")

    while True:
        frame = source.read()
        t = round(time.monotonic() - t0, 3)
        if frame is None or (a.duration and t > a.duration):
            break
        H, W = frame.shape[:2]
        rows = []
        if fixed is None:                                            # ---- automatic: faces on the whole frame
            assigned, changed = students.update(detect_faces(det, frame, a.min_face), t)
            if changed:
                changed_until = t + 3
            for sid, tr in students.tracks.items():
                b = tr["box"]
                row = dict(timestamp=t, student_id=sid, tile_id="auto", face_present=0)
                if sid in assigned:
                    x0, y0, x1, y1 = [int(v) for v in b]
                    gy, gp = gaze(frame[y0:y1, x0:x1])
                    row.update(face_present=1, pred_gaze_yaw=round(gy, 3), pred_gaze_pitch=round(gp, 3),
                               face_w_rel=round((x1 - x0) / W, 4), face_cx_rel=round((x0 + x1) / 2 / W, 4),
                               face_cy_rel=round((y0 + y1) / 2 / H, 4), person_present=1)
                else:
                    row["person_present"] = int(person_area(frame, b))
                rows.append((row, b))
        else:                                                        # ---- fixed tiles from layouts.json
            for tag, (x0, y0, x1, y1) in fixed.items():
                tile = frame[round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)]
                fb = detect_faces(det, cv2.resize(tile, None, fx=2, fy=2) if tile.shape[1] < 400 else tile, 8)
                up = 2 if tile.shape[1] < 400 else 1
                row = dict(timestamp=t, student_id=tile_sid[tag], tile_id=tag, face_present=0)
                if fb:
                    bx = [int(v / up) for v in fb[0]]
                    gy, gp = gaze(tile[bx[1]:bx[3], bx[0]:bx[2]])
                    h, w = tile.shape[:2]
                    row.update(face_present=1, pred_gaze_yaw=round(gy, 3), pred_gaze_pitch=round(gp, 3),
                               face_w_rel=round((bx[2] - bx[0]) / w, 4), face_cx_rel=round((bx[0] + bx[2]) / 2 / w, 4),
                               face_cy_rel=round((bx[1] + bx[3]) / 2 / h, 4))
                row["person_present"] = int(row["face_present"] == 1 or float(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).std()) > 12)
                rows.append((row, (x0 * W, y0 * H, x1 * W, y1 * H)))

        shown = frame.copy()
        for row, b in rows:
            sess_rows.append(row)
            d = rules_tracker.update(row)
            if live:
                live_w.writerow(d)
            s = row["student_id"]
            dt = 0 if s not in last_t else t - last_t[s]
            away[s] = away.get(s, 0.0) + dt if d["attentive_smoothed"] == 0 else 0.0
            last_t[s] = t
            if fixed is None:                                        # box around the face, a bit larger
                cx, cy, sz = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) * 1.5
                p0, p1 = (int(max(0, cx - sz / 2)), int(max(0, cy - sz / 2))), (int(min(W - 1, cx + sz / 2)), int(min(H - 1, cy + sz / 2)))
            else:
                p0, p1 = (int(b[0]) + 3, int(b[1]) + 3), (int(b[2]) - 3, int(b[3]) - 3)
            draw_box(shown, p0, p1, f"{s} {d['direction']}" + (f" {away[s]:.0f}s" if away[s] else ""), d["status"])
        if live:
            live.flush()
        n_vis = sum(1 for r, _ in rows if r["face_present"])
        msg = f"t = {t:5.1f} s   students {len(rows)} (faces {n_vis})   episode after {rules.on_s:.0f} s   q = stop"
        if t < changed_until:
            msg += "   LAYOUT CHANGED"
        cv2.putText(shown, msg, (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if a.record or a.no_window:
            if writer is None:
                writer = cv2.VideoWriter(f"{a.out}_overlay.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 2, (W, H))
            writer.write(shown)
        if not a.no_window:
            cv2.imshow("Live attention (q = stop)", shown)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if live:
        live.close()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    if not sess_rows:
        sys.exit("no frames processed")

    sess = pd.DataFrame(sess_rows)
    dec, eps = run_session(sess, rules)                       # the same rules, one clean pass over the session
    summ = summarize(dec, eps)
    sess.reindex(columns=SESSION_FIELDS).to_csv(f"{a.out}_session.csv", index=False)
    dec.drop(columns="dt").to_csv(f"{a.out}_decisions.csv", index=False)
    eps.to_csv(f"{a.out}_episodes.csv", index=False)
    summ.to_csv(f"{a.out}_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"saved {a.out}_session.csv, _decisions.csv, _episodes.csv, _summary.csv")


if __name__ == "__main__":
    main()
