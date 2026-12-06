import os
from pathlib import Path

import numpy as np
import torch
from l2cs import Pipeline


class GazeEstimator:
    def __init__(self, weights_path=None, confidence_threshold=0.5):
        weights_path = weights_path or os.environ.get("L2CS_WEIGHTS")

        if not weights_path:
            raise RuntimeError(
                "Set L2CS_WEIGHTS or provide a weights_path."
            )

        if not Path(weights_path).is_file():
            raise FileNotFoundError(
                f"L2CS weights not found: {weights_path}"
            )

        self.pipeline = Pipeline(
            weights=str(weights_path),
            arch="ResNet50",
            device=torch.device("cpu"),
            include_detector=True,
            confidence_threshold=confidence_threshold,
        )

    def estimate_largest_face(self, frame):
        try:
            result = self.pipeline.step(frame)
        except ValueError as error:
            if "need at least one array to stack" in str(error):
                return None
            raise

        boxes = result.bboxes

        if boxes is None or len(boxes) == 0:
            return None

        boxes = np.asarray(boxes)

        if boxes.ndim != 2 or boxes.shape[1] < 4:
            raise RuntimeError(
                f"Unexpected bounding box shape: {boxes.shape}"
            )

        yaw = np.asarray(result.yaw).reshape(-1)
        pitch = np.asarray(result.pitch).reshape(-1)

        if len(yaw) != len(boxes) or len(pitch) != len(boxes):
            raise RuntimeError("L2CS output dimensions do not match")

        areas = (
            (boxes[:, 2] - boxes[:, 0])
            * (boxes[:, 3] - boxes[:, 1])
        )

        index = int(np.argmax(areas))

        yaw_degrees = float(np.degrees(yaw[index]))
        pitch_degrees = float(np.degrees(pitch[index]))

        box = tuple(float(value) for value in boxes[index, :4])

        return yaw_degrees, pitch_degrees, box
