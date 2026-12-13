# Data and ABTs (Armaan)

Analytics base tables (ABTs) for the Smart Classroom Attention Analyzer and the code that built them.
To train or test a model you only need the CSVs in `ABTs/`; the raw datasets are not in the repo.
Questions about the data: ask Armaan.

## Quick start

```bash
cd data_abt_Armaan
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install pandas scikit-learn tabulate
python starter.py                 # abt_zone by default -> "grouped 5-fold accuracy: 0.25"
python starter.py abt_dipser      # any ABT name; abt_gaze reports the error in degrees
```

## Folder

| Path | What it is |
|---|---|
| `ABTs/<name>.csv` | the ABT: one row per prediction unit |
| `ABTs/<name>_columns.csv` | role of every column: id, group, feature, target, reference |
| `ABTs/<name>_dqr_continuous.csv`, `_dqr_categorical.csv` | data quality reports (Lab 1 format) |
| `ABTs/abt_summary.md` | every ABT with notes and its data quality report |
| `ABTs/models_summary.md`, `ABTs/models_*.csv` | first model results (baselines) |
| `starter.py` | minimal grouped cross-validation example for any ABT |
| `src/` | scripts that built the ABTs (only needed for a rebuild) |
| `requirements.txt` | full requirements for a rebuild |
| `ABTs/zoom_prelabels.csv` | gaze-model pre-labels of all Zoom crops for Tamara's review (Trello T8) |
| `ABTs/time_window_dipser.csv` | DIPSER evaluation of the time rules |
| `time_rules/` | **time rules** - the one implementation used by the whole project (final E5 rules: direction per second, 10 s episodes, per-student summary), tests, DIPSER evaluation, Zoom gallery reference (`zoom_session.py`) — see `time_rules/README.md` |

## The ABTs

| ABT | Model it trains | Unit (one row) | Rows | Target | Split by (group) | Source |
|---|---|---|---|---|---|---|
| `abt_dipser` | attention classifier, real classroom | student second, 1 fps | 1,395 | `attention` (median of 4 experts; only 2 and 3 occur) | `subject_id` (5) | DIPSER, desk camera per student |
| `abt_gaze` | gaze correction | face image | 2,728 | `gaze_yaw`, `gaze_pitch` (degrees) | `participant` (15) | MPIIFaceGaze, laptop webcam |
| `abt_zone` | zone classifier | student line of sight | 720 | `zone` (notebook, other, phone, teacher) | `looker` (12) or `segment` (10) | GESCAM, rendered classroom |
| `abt_attention` | attention classifier | video frame | 6,241 | `label` (1 = inattentive) | `block` (20) | Mendeley, online-class webcam |
| `abt_vat` | looking-away state | head, 1 fps | 6,272 | `in_frame` (0 = looking away) | `show` (`split`: train / test) | VideoAttentionTarget, TV and film |
| `abt_ouc_cge` | class-level attention | 10 s clip | 36 | `engagement` (0, 1, 2) | `clip` | OUC-CGE samples |
| `abt_zoom` | direction per Zoom tile (the target situation) | tile crop, every 10 s | 1,188 (109 excluded) | `direction` (human-reviewed only, 23 so far), `attentive` | `video_name` (7) | our own Zoom recordings (Tamara) |

Features in `abt_dipser`, `abt_gaze`, `abt_vat` and `abt_ouc_cge` come from our own pipeline (RetinaFace face box,
L2CS gaze `resnet50_gaze.onnx`, head pose), so a model trained on them runs directly in the live system.
All videos are sampled at 1 frame per second (GESCAM: every 10th frame, its frame rate is not stated; Zoom crops: every 10 s, as labelled).

`abt_zoom` is the only table from the target situation (several students in one Zoom call). Our pipeline finds a face in 94 % of the tile crops (Tamara's Haar screen: 57 %). Only 23 crops have reviewed labels yet, all from two tiles, and they use two left/right conventions; until more are reviewed use it for attentive (forward/down) vs not, split by `video_name`. The raw crops and videos are not in the repo (real, named people).

## Rules

1. Use only `feature` columns as inputs; pass the `group` column to `GroupKFold(groups=...)`; `reference` columns are for analysis only.
2. Split by the group column, never at random: on Mendeley a random split puts a near-identical frame in training for 62.5 % of test rows.
3. Drop near-constant columns flagged in `abt_summary.md` (`face_present`, `no_of_face`, `head_roll` in attention; `face_conf` in gaze and dipser).
4. Distrust high scores: the Mendeley label follows a 3-condition rule (0.918 without training); OUC-CGE classes match the camera set-up; `abt_zone` has no slides zone.

## Baselines (random forest, grouped CV)

| ABT | Model | Result |
|---|---|---|
| `abt_dipser` | gaze only, unseen students | 0.595 balanced accuracy (majority 0.5) |
| `abt_gaze` | raw gaze model | 9.98° mean error |
| `abt_gaze` | RF correction: gaze + face position and size | 7.35° |
| `abt_zone` | position + gaze, unseen students / same students later | 0.23 / 0.82 accuracy |
| `abt_vat` | head position + gaze -> in frame | 0.643 accuracy, AUC 0.62 |

## Rebuilding the ABTs (only if needed)

Needs the raw datasets in `data/` and the gaze model in `models/` (both ignored by Git; do not commit them, most licences are non-commercial and forbid redistribution):

```bash
pip install -r requirements.txt
mkdir -p models && curl -L -o models/resnet50_gaze.onnx https://github.com/yakhyo/gaze-estimation/releases/download/weights/resnet50_gaze.onnx
python -m src.refine && python -m src.extract_features mpii && python -m src.gescam_gaze
python -m src.vat_gaze && python -m src.dipser
python -m src.extract_features video data/ouc_cge results/extracted/ouc_cge_frames.csv --width 1092
python -m src.abt          # -> ABTs/
python -m src.abt_models   # -> ABTs/models_summary.md
```

Download links: DIPSER https://www.scidb.cn/en/detail?dataSetId=7856c716c0cc4589a23ee4a23d8a0893 ·
MPIIFaceGaze doi:10.18419/DARUS-3240 · Mendeley v3 https://data.mendeley.com/datasets/smzggbnkd2/3 ·
GESCAM https://data.mendeley.com/datasets/76s5pymmp3/1 · VideoAttentionTarget https://github.com/ejcgt/attention-target-detection ·
OUC-CGE https://osf.io/ (high aw2kp, mid dnex8, low xcwj8).

## T4 - Gaze Estimation Inference Test

Implemented ONNX ResNet50 gaze inference with RetinaFace face detection.
Extracted features include predicted gaze yaw and pitch, head pose, face bounding boxes and detection confidence.

### Local test
- Input: 10-second webcam recording
- Frames reported: 291
- Videos processed: 1
- Two faces detected in the first sampled frame
- Numeric gaze yaw and pitch predictions successfully exported.

### Reproduction
Run from this directory with the virtual environment activated:

python -m src.extract_features video .\test_videos .\results\t4_test_gaze.csv --fps 2

### Evidence and limitation
Sample predictions: evidence/t4_test_gaze_sample.csv
This smoke test verifies inference execution, not gaze accuracy. Accuracy evaluation requires labelled ground-truth data.
