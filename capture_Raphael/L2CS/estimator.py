
import os
from pathlib import Path

import numpy as np
import torch
from l2cs import Pipeline


class GazeEstimator:
    def __init__(self, weights_path=None, confidence_threshold=0.5):
        weights_path = weights_path or os.environ.get("L2CS_WEIGHTS")

        if not weights_path:
            raise RuntimeError("Set L2CS_WEIGHTS or provide a weights_path.")

        if not Path(weights_path).is_file():
            raise FileNotFoundError(f"L2CS weights not found: {weights_path}")

        self.pipeline = Pipeline(
            weights=str(weights_path),
            arch="ResNet50",
            device=torch.device("cpu"),
            include_detector=True,
            confidence_threshold=confidence_threshold,
        )

    def estimate_faces(self, frame):
        try:
            result = self.pipeline.step(frame)
        except ValueError as error:
            if "need at least one array to stack" in str(error):
                return []
            raise

        boxes = result.bboxes

        if boxes is None or len(boxes) == 0:
            return []

        boxes = np.asarray(boxes)
        yaw = np.asarray(result.yaw).reshape(-1)
        pitch = np.asarray(result.pitch).reshape(-1)

        if boxes.ndim != 2 or boxes.shape[1] < 4:
            raise RuntimeError(f"Unexpected bounding box shape: {boxes.shape}")

        if len(yaw) != len(boxes) or len(pitch) != len(boxes):
            raise RuntimeError("L2CS output dimensions do not match")

        detections = []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(float, box[:4])

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "yaw": float(np.degrees(yaw[i])),
                "pitch": float(np.degrees(pitch[i])),
                "box": (x1, y1, x2, y2),
            })

        return detections

    def estimate_largest_face(self, frame):
        detections = self.estimate_faces(frame)

        if not detections:
            return None

        return max(
            detections,
            key=lambda d: (
                (d["box"][2] - d["box"][0])
                * (d["box"][3] - d["box"][1])
            ),
        )["yaw"], max(
            detections,
            key=lambda d: (
                (d["box"][2] - d["box"][0])
                * (d["box"][3] - d["box"][1])
            ),
        )["pitch"], max(
            detections,
            key=lambda d: (
                (d["box"][2] - d["box"][0])
                * (d["box"][3] - d["box"][1])
            ),
        )["box"]
