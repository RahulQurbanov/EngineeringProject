# Capture Raphael

Webcam capture and gaze estimation using L2CS.

## Requirements
pip install -r requirements.txt

## Live capture
$env:L2CS_WEIGHTS="C:\path\to\L2CSNet_gaze360.pkl"
python capture_Raphael/capture/live.py --student-id S01 --output session.csv

## Calibration
python capture_Raphael/calibration/record_calibration.py --student-id S01 --output calibration.csv

Zones: slides, teacher, notebook, phone, other.

Current limitation: captures the largest detected face only; multi-student tracking is not implemented.
