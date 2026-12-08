import argparse
from pathlib import Path
import sys
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

import csv
import time
from pathlib import Path

import cv2

from camera.webcam import open_camera
from L2CS.estimator import GazeEstimator


ZONES = {
    ord("1"): "slides",
    ord("2"): "teacher",
    ord("3"): "notebook",
    ord("4"): "phone",
    ord("5"): "other",
}

CSV_FIELDS = [
    "student_id",
    "zone",
    "pred_gaze_yaw",
    "pred_gaze_pitch",
]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--student-id", default="S01")
    parser.add_argument("--output", default="calibration.csv")
    parser.add_argument("--weights", default=None)

    args = parser.parse_args()

    camera = open_camera(args.camera_index)
    estimator = GazeEstimator(weights_path=args.weights)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    current_zone = None
    last_sample = 0.0

    try:
        with output_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=CSV_FIELDS
            )
            writer.writeheader()

            print("Calibration controls:")
            print("1 = slides")
            print("2 = teacher")
            print("3 = notebook")
            print("4 = phone")
            print("5 = other")
            print("Q = quit")
            print("Look at each target for approximately five seconds.")

            while True:
                success, frame = camera.read()

                if not success:
                    raise RuntimeError("Could not read webcam frame")

                display = frame.copy()

                cv2.putText(
                    display,
                    f"Current zone: {current_zone or 'Select 1-5'}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow("Calibration", display)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key in ZONES:
                    current_zone = ZONES[key]
                    last_sample = 0.0
                    print(f"Selected zone: {current_zone}")

                now = time.monotonic()

                if current_zone is None:
                    continue

                if now - last_sample < 1.0:
                    continue

                last_sample = now

                detection = estimator.estimate_largest_face(frame)

                if detection is None:
                    print(f"No face detected for {current_zone}")
                    continue

                yaw, pitch, _ = detection

                writer.writerow({
                    "student_id": args.student_id,
                    "zone": current_zone,
                    "pred_gaze_yaw": round(yaw, 3),
                    "pred_gaze_pitch": round(pitch, 3),
                })

                file.flush()

                print(
                    f"{current_zone}: "
                    f"yaw={yaw:.2f}, pitch={pitch:.2f}"
                )

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Calibration saved to: {output_path}")


if __name__ == "__main__":
    main()

