# Capture and Decision Interface Contract

## General rules
- All gaze angles are in degrees.
- timestamp is seconds since session start (float).
- One row per student per second (1 FPS).
- student_id uses anonymous IDs such as S01, S02.
- Empty cells mean the value is unavailable.

## Session CSV

Exact header:

timestamp,student_id,face_present,pred_gaze_yaw,pred_gaze_pitch,face_w_rel,face_cx_rel,face_cy_rel

Fields:
- timestamp: seconds since session start.
- student_id: anonymous student identifier.
- face_present: 1 if a face is detected, otherwise 0.
- pred_gaze_yaw: gaze yaw in degrees; empty if face_present=0.
- pred_gaze_pitch: gaze pitch in degrees; empty if face_present=0.
- face_w_rel: face bounding-box width divided by image width (0-1).
- face_cx_rel: face bounding-box centre x divided by image width (0-1).
- face_cy_rel: face bounding-box centre y divided by image height (0-1).
- Face-relative fields are empty when no face is detected.

## Calibration CSV

Exact header:

student_id,zone,pred_gaze_yaw,pred_gaze_pitch

Allowed zone values (case-sensitive):
- slides
- teacher
- notebook
- phone
- other

Record approximately five seconds per zone, with one sample per second.
Angles are in degrees.

## Capture implementation
- Live capture writes one row per student per second.
- A row must still be written when no face is detected.
- The same gaze estimation model must be used for calibration and live capture.
- Face-relative fields must use the detected face bounding box.
- Do not include model weights, videos, face crops, participant clips, or raw datasets in Git.

## Decision layer notes
- If face_present=0, the decision layer uses face_lost / unknown.
- Zone labels must use the exact five values listed above.
- Gaze correction is off by default and is enabled with --correct-gaze.
- Calibration is required for calibrated zone estimation.

## Decision CSV

Exact header:
timestamp,student_id,state,zone,attentive

- timestamp: seconds since session start.
- student_id: anonymous student identifier such as S01.
- state: visible or face_lost.
- zone: slides, teacher, notebook, phone, other, or unknown.
- attentive: attention decision produced by the decision layer.
