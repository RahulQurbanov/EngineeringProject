# Capture Raphael

Webcam capture and multi-face gaze estimation using L2CS.

## Requirements

Install dependencies:

    python -m pip install -r capture_Raphael/requirements.txt

## Model weights

Download the L2CS Gaze360 weights separately. Model weights are not stored in Git.

Set the path to the downloaded weights in PowerShell:

    $env:L2CS_WEIGHTS="C:\path\to\L2CSNet_gaze360.pkl"

## Live capture

    python capture_Raphael/capture/live.py --student-id S01 --output session.csv

The capture code detects multiple faces and assigns temporary session IDs (S01, S02, etc.). Tracking is position-based and does not identify people permanently.

## Calibration

    python capture_Raphael/calibration/record_calibration.py --student-id S01 --output calibration.csv

Calibration zones: slides, teacher, notebook, phone, other.

## Limitations

- Processing time depends on the number of detected faces.
- The capture loop does not guarantee exactly one processed frame per second.
- L2CS model weights must be downloaded separately.
- Zoom gallery tile processing is a separate task.
