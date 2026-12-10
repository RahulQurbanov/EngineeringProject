
"""Live ONNX gaze demo. Run from the EngineeringProject root."""
import cv2
import numpy as np
from uniface import RetinaFace
from data_abt_Armaan.src.extract_features import GazeModel


def main():
    detector = RetinaFace()
    gaze = GazeModel()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    frame_number = 0

    try:
        print("Live ONNX gaze demo. Press Q to quit.")
        print("Waiting for face detections...\n")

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

            print(f"\nFrame {frame_number} | Faces detected: {len(faces)}", flush=True)

            for face_id, face in enumerate(faces):
                x1, y1, x2, y2 = map(int, face.bbox_xyxy)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue

                yaw, pitch = gaze(frame[y1:y2, x1:x2])

                print(
                    f"Face {face_id} | "
                    f"Confidence: {float(face.confidence):.3f} | "
                    f"Yaw: {yaw:.2f}° | "
                    f"Pitch: {pitch:.2f}°",
                    flush=True
                )

                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                length = max(40, int((x2 - x1) * 1.2))

                end = (
                    int(cx - length * np.sin(np.radians(yaw))),
                    int(cy - length * np.sin(np.radians(pitch)))
                )

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                cv2.putText(
                    frame,
                    f"Yaw: {yaw:.1f} Pitch: {pitch:.1f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

                cv2.arrowedLine(
                    frame, (cx, cy), end, (255, 255, 0), 2
                )

            cv2.putText(
                frame,
                f"Faces: {len(faces)}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow("Live ONNX Gaze Demo", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("\nLive gaze demo stopped.", flush=True)


if __name__ == "__main__":
    main()
