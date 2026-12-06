
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from camera.webcam import open_camera
from L2CS.estimator import GazeEstimator


CSV_FIELDS = [
    "timestamp",
    "student_id",
    "face_present",
    "pred_gaze_yaw",
    "pred_gaze_pitch",
    "face_w_rel",
    "face_cx_rel",
    "face_cy_rel",
]


def frames(camera_index=0, student_id="S01", weights_path=None):
    camera = open_camera(camera_index)
    estimator = GazeEstimator(weights_path=weights_path)

    start_time = time.monotonic()
    next_sample = start_time

    try:
        while True:
            success, frame = camera.read()

            if not success:
                raise RuntimeError("Could not read a frame from the camera")

            cv2.imshow("Live capture - press Q to stop", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            current_time = time.monotonic()

            if current_time < next_sample:
                continue

            height, width = frame.shape[:2]
            detection = estimator.estimate_largest_face(frame)

            timestamp = round(time.monotonic() - start_time, 3)

            if detection is None:
                row = {
                    "timestamp": timestamp,
                    "student_id": student_id,
                    "face_present": 0,
                    "pred_gaze_yaw": "",
                    "pred_gaze_pitch": "",
                    "face_w_rel": "",
                    "face_cx_rel": "",
                    "face_cy_rel": "",
                }
            else:
                yaw, pitch, box = detection
                x1, y1, x2, y2 = box

                x1 = max(0, min(x1, width))
                x2 = max(0, min(x2, width))
                y1 = max(0, min(y1, height))
                y2 = max(0, min(y2, height))

                row = {
                    "timestamp": timestamp,
                    "student_id": student_id,
                    "face_present": 1,
                    "pred_gaze_yaw": round(yaw, 3),
                    "pred_gaze_pitch": round(pitch, 3),
                    "face_w_rel": round((x2 - x1) / width, 6),
                    "face_cx_rel": round(((x1 + x2) / 2) / width, 6),
                    "face_cy_rel": round(((y1 + y2) / 2) / height, 6),
                }

            yield row

            # Schedule against the original clock and skip missed slots.
            elapsed = time.monotonic() - start_time
            next_sample = start_time + int(elapsed) + 1

    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--student-id", default="S01")
    parser.add_argument("--output", default="session.csv")
    parser.add_argument("--weights", default=None)

    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        try:
            for row in frames(
                camera_index=args.camera_index,
                student_id=args.student_id,
                weights_path=args.weights,
            ):
                writer.writerow(row)
                file.flush()

        except KeyboardInterrupt:
            pass

    print(f"Session CSV saved to: {output_path}")


if __name__ == "__main__":
    main()
