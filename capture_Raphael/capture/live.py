
import argparse
import csv
import re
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


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


class FaceTracker:
    """Basic position-based face tracker."""

    def __init__(self, first_id="S01", max_missed=3):
        match = re.match(r"^(.*?)(\d+)$", first_id)

        if match:
            self.prefix = match.group(1)
            self.next_number = int(match.group(2))
        else:
            self.prefix = first_id
            self.next_number = 1

        self.max_missed = max_missed
        self.tracks = []

    def new_id(self):
        student_id = f"{self.prefix}{self.next_number:02d}"
        self.next_number += 1
        return student_id

    def update(self, detections, width, height):
        candidates = []

        for ti, track in enumerate(self.tracks):
            old_box = track["box"]

            for di, detection in enumerate(detections):
                new_box = detection["box"]

                old_cx = (old_box[0] + old_box[2]) / 2 / width
                old_cy = (old_box[1] + old_box[3]) / 2 / height
                new_cx = (new_box[0] + new_box[2]) / 2 / width
                new_cy = (new_box[1] + new_box[3]) / 2 / height

                distance = (
                    (old_cx - new_cx) ** 2
                    + (old_cy - new_cy) ** 2
                ) ** 0.5

                overlap = iou(old_box, new_box)

                if distance <= 0.18 or overlap >= 0.05:
                    candidates.append(
                        (distance - 0.1 * overlap, ti, di)
                    )

        candidates.sort()

        matched_tracks = set()
        matched_detections = set()

        for _, ti, di in candidates:
            if ti in matched_tracks or di in matched_detections:
                continue

            track = self.tracks[ti]
            track["box"] = detections[di]["box"]
            track["detection"] = detections[di]
            track["missed"] = 0

            matched_tracks.add(ti)
            matched_detections.add(di)

        for ti, track in enumerate(self.tracks):
            if ti not in matched_tracks:
                track["detection"] = None
                track["missed"] += 1

        for di, detection in enumerate(detections):
            if di not in matched_detections:
                self.tracks.append({
                    "student_id": self.new_id(),
                    "box": detection["box"],
                    "detection": detection,
                    "missed": 0,
                })

        self.tracks = [
            track for track in self.tracks
            if track["missed"] <= self.max_missed
        ]

        return [track.copy() for track in self.tracks]


def frames(camera_index=0, student_id="S01", weights_path=None):
    camera = open_camera(camera_index)
    estimator = GazeEstimator(weights_path=weights_path)
    tracker = FaceTracker(first_id=student_id)

    start_time = time.monotonic()
    next_sample = start_time

    try:
        while True:
            success, frame = camera.read()

            if not success:
                raise RuntimeError(
                    "Could not read a frame from the camera"
                )

            current_time = time.monotonic()

            if current_time < next_sample:
                cv2.imshow(
                    "Multi-student capture - press Q to stop",
                    frame
                )
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            height, width = frame.shape[:2]

            # Detect every face, not only the largest one.
                        #            # Detect every face and measure processing time.
            processing_start = time.perf_counter()
            detections = estimator.estimate_faces(frame)
            processing_ms = (
                time.perf_counter() - processing_start
            ) * 1000

            print(f"Processing time: {processing_ms:.1f} ms")
            print(f"Detected faces: {len(detections)}")
            print(f"Detected faces: {len(detections)}")

            # Draw detection boxes for visual verification.
            for i, detection in enumerate(detections):
                x1, y1, x2, y2 = map(int, detection["box"])

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), (0, 255, 0), 2
                )
                cv2.putText(
                    frame,
                    f"Face {i + 1}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            cv2.putText(
                frame,
                f"Faces detected: {len(detections)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            cv2.imshow(
                "Multi-student capture - press Q to stop",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            tracked = tracker.update(detections, width, height)

            timestamp = round(time.monotonic() - start_time, 3)

            for track in tracked:
                detection = track["detection"]

                if detection is None:
                    row = {
                        "timestamp": timestamp,
                        "student_id": track["student_id"],
                        "face_present": 0,
                        "pred_gaze_yaw": "",
                        "pred_gaze_pitch": "",
                        "face_w_rel": "",
                        "face_cx_rel": "",
                        "face_cy_rel": "",
                    }
                else:
                    x1, y1, x2, y2 = detection["box"]

                    x1 = max(0, min(x1, width))
                    x2 = max(0, min(x2, width))
                    y1 = max(0, min(y1, height))
                    y2 = max(0, min(y2, height))

                    row = {
                        "timestamp": timestamp,
                        "student_id": track["student_id"],
                        "face_present": 1,
                        "pred_gaze_yaw": round(detection["yaw"], 3),
                        "pred_gaze_pitch": round(detection["pitch"], 3),
                        "face_w_rel": round(
                            (x2 - x1) / width, 6
                        ),
                        "face_cx_rel": round(
                            ((x1 + x2) / 2) / width, 6
                        ),
                        "face_cy_rel": round(
                            ((y1 + y2) / 2) / height, 6
                        ),
                    }

                yield row

            # Schedule next sample approximately one second later.
            next_sample += 1
            while next_sample <= time.monotonic():
                next_sample += 1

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

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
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
