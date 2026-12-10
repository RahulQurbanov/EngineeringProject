"""Live ONNX gaze demo with terminal output and CSV streaming."""
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from uniface import RetinaFace
from data_abt_Armaan.src.extract_features import GazeModel, head_pose

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data_abt_Armaan" / "results"
FIELDS = [
    "timestamp", "frame", "face_id", "face_present", "face_conf",
    "n_faces", "gaze_yaw", "gaze_pitch",
    "head_yaw", "head_pitch", "head_roll"
]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    session_file = RESULTS / (
        "live_gaze_stream_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv"
    )

    detector = RetinaFace()
    gaze = GazeModel()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    frame_number = 0

    print("Live ONNX gaze demo. Press Q to quit.")
    print(f"Dashboard data file: {session_file}")
    print("Move your head left, right, up and down to demonstrate changes.\n")

    try:
        with session_file.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()

            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Could not read webcam frame.")

                frame_number += 1
                h, w = frame.shape[:2]

                faces = [
                    f for f in detector.detect(frame)
                    if float(f.confidence) >= 0.5
                ]
                faces.sort(
                    key=lambda f: (
                        (f.bbox_xyxy[2] - f.bbox_xyxy[0]) *
                        (f.bbox_xyxy[3] - f.bbox_xyxy[1])
                    ),
                    reverse=True
                )

                print(
                    f"\nFrame {frame_number} | Faces detected: {len(faces)}",
                    flush=True
                )

                if not faces:
                    writer.writerow({
                        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                        "frame": frame_number,
                        "face_id": -1,
                        "face_present": 0,
                        "face_conf": "",
                        "n_faces": 0,
                        "gaze_yaw": "",
                        "gaze_pitch": "",
                        "head_yaw": "",
                        "head_pitch": "",
                        "head_roll": ""
                    })
                    file.flush()

                for face_id, face in enumerate(faces):
                    x1, y1, x2, y2 = map(int, face.bbox_xyxy)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    if x2 - x1 < 8 or y2 - y1 < 8:
                        continue

                    crop = frame[y1:y2, x1:x2]
                    yaw, pitch = gaze(crop)

                    try:
                        hy, hp, hr = head_pose(face.landmarks, w, h)
                    except Exception:
                        hy, hp, hr = float("nan"), float("nan"), float("nan")

                    confidence = float(face.confidence)

                    print(
                        f"Face {face_id} | Confidence: {confidence:.3f} | "
                        f"Gaze yaw: {yaw:.2f}° | Gaze pitch: {pitch:.2f}° | "
                        f"Head yaw: {hy:.2f}° | Head pitch: {hp:.2f}°",
                        flush=True
                    )

                    writer.writerow({
                        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                        "frame": frame_number,
                        "face_id": face_id,
                        "face_present": 1,
                        "face_conf": confidence,
                        "n_faces": len(faces),
                        "gaze_yaw": yaw,
                        "gaze_pitch": pitch,
                        "head_yaw": hy,
                        "head_pitch": hp,
                        "head_roll": hr
                    })
                    file.flush()

                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    length = max(40, int((x2 - x1) * 1.2))
                    end = (
                        int(cx - length * np.sin(np.radians(yaw))),
                        int(cy - length * np.sin(np.radians(pitch)))
                    )

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"Gaze Y:{yaw:.1f} P:{pitch:.1f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )
                    cv2.arrowedLine(frame, (cx, cy), end, (255, 255, 0), 2)

                cv2.putText(
                    frame, f"Faces: {len(faces)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                )
                cv2.imshow("Live ONNX Gaze Demo", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print(f"\nLive gaze demo stopped. Results saved to: {session_file}")


if __name__ == "__main__":
    main()
