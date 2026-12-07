"""Face + gaze + head pose on the Zoom tile crops (same models as src/extract_features.py; tiles narrower than 400 px upscaled x2).

  python src/zoom_features.py <tamara_folder> results/extracted/zoom_tile_features.csv models/resnet50_gaze.onnx   (resumable)
"""
import csv, sys
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort, pandas as pd
ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); MODEL = Path(sys.argv[3])   # Tamara's folder, output CSV, resnet50_gaze.onnx
FACE_3D = np.array([[-32.0, 35.0, -30.0], [32.0, 35.0, -30.0], [0.0, 0.0, 0.0], [-26.0, -32.0, -25.0], [26.0, -32.0, -25.0]])
class Gaze:
    def __init__(s):
        o = ort.SessionOptions(); o.log_severity_level = 3
        s.sess = ort.InferenceSession(str(MODEL), o, providers=["CPUExecutionProvider"])
        s.inp = s.sess.get_inputs()[0].name; s.outs = [x.name for x in s.sess.get_outputs()]
        s.idx = np.arange(90, dtype=np.float32); s.m = np.array([0.485, 0.456, 0.406], np.float32); s.sd = np.array([0.229, 0.224, 0.225], np.float32)
    def __call__(s, f):
        x = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (448, 448)).astype(np.float32) / 255.0
        x = ((x - s.m) / s.sd).transpose(2, 0, 1)[None]
        yl, pl = s.sess.run(s.outs, {s.inp: x}); sm = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
        return float((sm(yl[0]) * s.idx).sum() * 4 - 180), float((sm(pl[0]) * s.idx).sum() * 4 - 180)
def head_pose(lm, w, h):
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rv, _ = cv2.solvePnP(FACE_3D, np.asarray(lm, np.float64), cam, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok: return np.nan, np.nan, np.nan
    R, _ = cv2.Rodrigues(rv); sy = np.hypot(R[0, 0], R[1, 0])
    p = np.degrees(np.arctan2(R[2, 1], R[2, 2])); y = np.degrees(np.arctan2(-R[2, 0], sy)); r = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    p = (p + 180) % 360 - 180; p = p - 180 if p > 90 else (p + 180 if p < -90 else p)
    return y, p, r
from uniface import RetinaFace
det = RetinaFace(); gz = Gaze()
idx = pd.read_csv(ROOT / "data/processed/crop_index.csv")
done = set(pd.read_csv(OUT).crop_path) if OUT.exists() else set()
F = ["crop_path", "face_present", "face_conf", "n_faces", "face_w_rel", "face_cx_rel", "face_cy_rel", "crop_w", "crop_h",
     "pred_gaze_yaw", "pred_gaze_pitch", "head_yaw", "head_pitch", "head_roll", "brightness_gray", "tile_std"]
fh = open(OUT, "a", newline=""); wr = csv.DictWriter(fh, fieldnames=F)
if not done: wr.writeheader()
for i, cp in enumerate([c for c in idx.crop_path if c not in done]):
    img = cv2.imread(str(ROOT / cp)); h, w = img.shape[:2]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    row = dict(crop_path=cp, crop_w=w, crop_h=h, brightness_gray=round(float(g.mean()), 2), tile_std=round(float(g.std()), 2))
    up = 2 if w < 400 else 1                                   # small tiles: upscale so RetinaFace finds the face
    im2 = cv2.resize(img, (w * up, h * up)) if up > 1 else img
    fs = sorted([f for f in det.detect(im2) if f.confidence >= 0.5], key=lambda f: (f.bbox_xyxy[2]-f.bbox_xyxy[0])*(f.bbox_xyxy[3]-f.bbox_xyxy[1]), reverse=True)
    row.update(face_present=int(bool(fs)), n_faces=len(fs))
    if fs:
        f = fs[0]; x1, y1, x2, y2 = [int(round(v / up)) for v in f.bbox_xyxy]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            gy, gp = gz(img[y1:y2, x1:x2]); hy, hp, hr = head_pose(np.asarray(f.landmarks) / up, w, h)
            row.update(face_conf=round(float(f.confidence), 4), face_w_rel=round((x2 - x1) / w, 4), face_cx_rel=round((x1 + x2) / 2 / w, 4),
                       face_cy_rel=round((y1 + y2) / 2 / h, 4), pred_gaze_yaw=round(gy, 3), pred_gaze_pitch=round(gp, 3),
                       head_yaw=round(hy, 3), head_pitch=round(hp, 3), head_roll=round(hr, 3))
        else:
            row.update(face_present=0)
    wr.writerow(row); fh.flush()
    if i % 100 == 0: print(i, flush=True)
print("done")
