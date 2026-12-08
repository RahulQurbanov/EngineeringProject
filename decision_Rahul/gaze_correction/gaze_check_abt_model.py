"""
Run the ABT gaze model (models/resnet50_gaze.onnx, L2CS-Net ResNet50 trained on Gaze360) on a video and write
timestamp, pred_gaze_yaw, pred_gaze_pitch (degrees) at 1 frame/s, the same way the ABTs were built.
It mirrors GazeModel / FeatureExtractor of Armaan's src/extract_features.py (RetinaFace crop -> 448x448 -> ImageNet
normalisation -> softmax over 90 bins x 4 deg - 180).
    python decision_Rahul/gaze_correction/gaze_check_abt_model.py --video check.mp4 --model path/to/resnet50_gaze.onnx --out abt_model.csv
Needs: opencv-python onnxruntime uniface.   NOT tested here (the .onnx file and the video were not available).
"""
import argparse
import cv2, numpy as np, pandas as pd, onnxruntime as ort


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--video", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="abt_model.csv"); ap.add_argument("--fps", type=float, default=1.0); a = ap.parse_args()
    from uniface import RetinaFace
    det = RetinaFace(); so = ort.SessionOptions(); so.log_severity_level = 3
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name; outs = [o.name for o in sess.get_outputs()]
    idx = np.arange(90, dtype=np.float32); mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
    soft = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 30; step = max(1, int(round(fps / a.fps))); rows, i = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = img.shape[:2]
            faces = [f for f in det.detect(img) if f.confidence >= 0.5]
            if faces:
                f = max(faces, key=lambda f: (f.bbox_xyxy[2] - f.bbox_xyxy[0]) * (f.bbox_xyxy[3] - f.bbox_xyxy[1]))
                x1, y1, x2, y2 = [int(round(v)) for v in f.bbox_xyxy]; x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                x = cv2.resize(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB), (448, 448)).astype(np.float32) / 255.0
                x = ((x - mean) / std).transpose(2, 0, 1)[None]
                yl, pl = sess.run(outs, {inp: x})
                rows.append(dict(frame=i, timestamp=round(i / fps, 3), pred_gaze_yaw=float((soft(yl[0]) * idx).sum() * 4 - 180),
                                 pred_gaze_pitch=float((soft(pl[0]) * idx).sum() * 4 - 180)))
        i += 1
    pd.DataFrame(rows).to_csv(a.out, index=False); print(f"{len(rows)} frames -> {a.out}")


if __name__ == "__main__":
    main()
