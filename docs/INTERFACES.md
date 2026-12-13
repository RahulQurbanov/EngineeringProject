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

## Zoom Gallery Extension (7 December)

### Session CSV extension

Optional additional column:

person_present

- person_present: 1 if a human person is visible in the tile; 0 if the tile is empty or shows only an avatar.
- face_present remains separate: 1 if a face is detected; 0 otherwise.
- A person may be present even when face_present=0.
- A tile with person_present=0 must not be counted as an inattentive student.
- The final time rules (E5) do not use person_present: any row without a face is not visible, never inattentive.

Extended header when person_present is included:

timestamp,student_id,face_present,pred_gaze_yaw,pred_gaze_pitch,face_w_rel,face_cx_rel,face_cy_rel,person_present

### Decision CSV extension

Extended header:

timestamp,student_id,state,zone,attentive,direction,attentive_smoothed,in_episode,status

Additional fields:

- attentive: binary decision; 1 = attentive, 0 = not attentive.
- direction: forward, down, left, right, up, away, or not_visible.
- attentive_smoothed: binary time-rule decision; 1 = attentive, 0 = not attentive.
- in_episode: 1 when the student is currently in an inattentive episode; otherwise 0.
- status: attentive, looking_away, inattentive, or not_visible.

Time-rule behaviour:

- Forward or down (writing) is attentive.
- Looking sideways, up, or away becomes inattentive only after 10 or more continuous seconds.
- Short glances are ignored.
- Camera off / no person visible is not_visible and is never counted as inattentive.

### Episodes CSV

Exact header:

student_id,start,end,duration_s

- One row per detected inattentive episode.
- start and end are seconds since session start.
- duration_s is episode duration in seconds.

### Summary CSV

Exact header (what `attention_time.summarize()` writes; agreed 10 December):

student_id,visible_s,not_visible_s,attentive_pct,n_episodes,longest_episode_s,episode_time_s,episode_times

- visible_s: seconds the student was visible (face, or a person in the tile).
- not_visible_s: seconds with the camera off / empty tile (never counted as inattentive).
- attentive_pct: percentage of the visible time that was attentive (majority of the last 5 s; the status and the episodes use the direction of each second).
- n_episodes: number of inattentive episodes (at least on_s seconds, default 10 s).
- longest_episode_s, episode_time_s: longest episode and total episode time in seconds.
- episode_times: "start-end s" of every episode, separated by "; ".

## Live demo files (10 December)

`capture_Raphael/capture/live_onnx_demo.py` and `data_abt_Armaan/time_rules/live_zoom.py` write the session CSV above
(plus `tile_id` in live_zoom), the decision CSV of the time rules (`timestamp, student_id, direction, attentive_raw,
attentive_smoothed, in_episode, status`), the episodes CSV and the summary CSV. One model everywhere:
`resnet50_gaze.onnx` (pitch < 0 = looking down).
