"""
Reference for T35: a recorded Zoom gallery video -> one session CSV with one student per tile (INTERFACES.md format).

  python time_rules/zoom_session.py online_005.mp4 --layouts config/layouts.json --out session_online_005.csv
  python time_rules/attention_time.py session_online_005.csv --out-prefix results/online_005

- Tiles come from Tamara's layouts.json (same rectangles as her src/dataset.py `tiles()`).
- One frame per second; per tile: RetinaFace (tiles narrower than 400 px are upscaled x2) + L2CS gaze (resnet50_gaze.onnx).
- student_id = S01, S02 ... in tile order (r1c1, r1c2, ...); the tile name is kept in `tile_id`.
- person_present: the tile showed a face in the last 60 s and is not a flat image (grey std > 12). It lets the
  time rules tell "turned away" (no face, person there) from "camera off / left" (not visible). Heuristic: check it.
Requires: opencv-python, onnxruntime, uniface, numpy, pandas; models/resnet50_gaze.onnx (see data_abt_Armaan/README.md).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

FIELDS = ["timestamp", "student_id", "face_present", "pred_gaze_yaw", "pred_gaze_pitch",
          "face_w_rel", "face_cx_rel", "face_cy_rel", "person_present", "tile_id"]


def tiles(lay):
    """Same rectangles (fractions of the frame) as Tamara's src/dataset.py."""
    b, rows, cols, omit = lay["gallery_bounds"], lay["rows"], lay["cols"], set(lay.get("omit", []))
    rects = {}
    for r in range(rows):
        for c in range(cols):
            tag = f"r{r + 1}c{c + 1}"
            if tag not in omit:
                rects[tag] = [b[0] + (b[2] - b[0]) * c / cols, b[1] + (b[3] - b[1]) * r / rows,
                              b[0] + (b[2] - b[0]) * (c + 1) / cols, b[1] + (b[3] - b[1]) * (r + 1) / rows]
    rects.update(lay.get("extra_tiles", {}))
    return dict(sorted(rects.items()))


class Gaze:
    def __init__(self, path):
        o = ort.SessionOptions()
        o.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.outs = [x.name for x in self.sess.get_outputs()]
        self.idx = np.arange(90, dtype=np.float32)
        self.m = np.array([0.485, 0.456, 0.406], np.float32)
        self.sd = np.array([0.229, 0.224, 0.225], np.float32)

    def __call__(self, face):
        x = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2RGB), (448, 448)).astype(np.float32) / 255.0
        x = ((x - self.m) / self.sd).transpose(2, 0, 1)[None]
        yl, pl = self.sess.run(self.outs, {self.inp: x})
        sm = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
        return float((sm(yl[0]) * self.idx).sum() * 4 - 180), float((sm(pl[0]) * self.idx).sum() * 4 - 180)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--layouts", required=True)
    ap.add_argument("--layout-name", default=None, help="key in layouts.json (default: the video file name)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="models/resnet50_gaze.onnx")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--start", type=float, default=0.0, help="skip seconds before this and append (resume)")
    a = ap.parse_args()

    from uniface import RetinaFace
    det, gaze = RetinaFace(), Gaze(a.model)
    lay = json.loads(Path(a.layouts).read_text())[a.layout_name or Path(a.video).name]
    rects = tiles(lay)
    sid = {t: f"S{i + 1:02d}" for i, t in enumerate(rects)}
    last_face = defaultdict(lambda: -1e9)

    cap = cv2.VideoCapture(a.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step, n = max(1, int(round(src_fps / a.fps))), 0
    with open(a.out, "a" if a.start else "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if not a.start:
            wr.writeheader()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n % step == 0 and n / src_fps >= a.start - 1e-6:
                t = round(n / src_fps, 3)
                H, W = frame.shape[:2]
                for tag, (x0, y0, x1, y1) in rects.items():
                    tile = frame[round(y0 * H):round(y1 * H), round(x0 * W):round(x1 * W)]
                    h, w = tile.shape[:2]
                    up = 2 if w < 400 else 1
                    big = cv2.resize(tile, (w * up, h * up)) if up > 1 else tile
                    fs = sorted([f for f in det.detect(big) if f.confidence >= 0.5],
                                key=lambda f: (f.bbox_xyxy[2] - f.bbox_xyxy[0]) * (f.bbox_xyxy[3] - f.bbox_xyxy[1]),
                                reverse=True)
                    row = dict(timestamp=t, student_id=sid[tag], tile_id=tag, face_present=0)
                    if fs:
                        bx = [int(round(v / up)) for v in fs[0].bbox_xyxy]
                        bx = [max(0, bx[0]), max(0, bx[1]), min(w, bx[2]), min(h, bx[3])]
                        if bx[2] - bx[0] >= 8 and bx[3] - bx[1] >= 8:
                            gy, gp = gaze(tile[bx[1]:bx[3], bx[0]:bx[2]])
                            row.update(face_present=1, pred_gaze_yaw=round(gy, 3), pred_gaze_pitch=round(gp, 3),
                                       face_w_rel=round((bx[2] - bx[0]) / w, 4),
                                       face_cx_rel=round((bx[0] + bx[2]) / 2 / w, 4),
                                       face_cy_rel=round((bx[1] + bx[3]) / 2 / h, 4))
                            last_face[tag] = t
                    flat = float(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).std()) <= 12
                    row["person_present"] = int(row["face_present"] == 1 or (t - last_face[tag] <= 60 and not flat))
                    wr.writerow(row)
                fh.flush()
            n += 1
    cap.release()
    print("saved", a.out)


if __name__ == "__main__":
    main()
