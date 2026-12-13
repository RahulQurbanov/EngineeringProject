# Zoom recordings: whole pipeline on all 7 videos (T15)

Only numbers are stored here. The videos, crops and participant clips stay on Tamara's computer (real, named people).

## Files

| File | What |
|---|---|
| `run_all_videos.py` | Runs every recording: face + gaze per tile, 1 frame per second (`zoom_session.py`), then the time rules (`attention_time.py`). Makes one row per video in `all_videos_summary.csv` |
| `compare_labels.py` | Joins the human direction labels with the system's direction at the same video, tile and second. Reports accuracy, per direction and per video, and a confusion table |
| `../dataset/config/layouts_tamara.json` | Tamara's corrected gallery layouts (12 Dec): 95 tiles; tiles whose person changes or whose camera is always off are omitted |
| `../results/zoom_runs/` | Results of the run on 13 Dec (final E5 time rules, corrected layouts): `<video>_session / _decisions / _episodes / _summary.csv` + `all_videos_summary.csv` |

Student IDs here follow the tile order (S01 = r1c1, ...); the tile name is in the `tile_id` column of every session file, so the labels can be joined.

## Commands (from the repo root, venv active)

```bash
# 1. all videos (about 10-30 min per video; skips videos whose session file already exists)
python experiments_Tamara/zoom_eval/run_all_videos.py --videos <your folder>/data/videos \
  --layouts experiments_Tamara/dataset/config/layouts_tamara.json --model data_abt_Armaan/models/resnet50_gaze.onnx \
  --out experiments_Tamara/results/zoom_runs

# 2. agreement with the human labels (human_review rows only)
python experiments_Tamara/zoom_eval/compare_labels.py --labels experiments_Tamara/labels/direction_labels.csv \
  --runs experiments_Tamara/results/zoom_runs --out experiments_Tamara/results/zoom_runs/t15
```

## Results (13 Dec, final E5 time rules, corrected layouts)

| video | tiles | face found | attentive | students with episode | episodes |
|---|---|---|---|---|---|
| online_001 | 23 | 97.5 % | 72.7 % | 5 | 6 |
| online_002 | 9 | 99.9 % | 58.2 % | 4 | 5 |
| online_003 | 16 | 97.6 % | 60.2 % | 4 | 5 |
| online_004 | 10 | 99.3 % | 58.8 % | 4 | 4 |
| online_005 | 8 | 99.9 % | 76.4 % | 1 | 1 |
| online_006 | 24 | 96.8 % | 83.5 % | 1 | 1 |
| online_007 | 5 | 90.5 % | 82.1 % | 2 | 2 |

All 7 videos: 95 students (tiles), a face in 97.6 % of the student-seconds, median student 85.7 % attentive,
21 students with at least one episode, 24 episodes, median episode 45 s (longest 118 s).
"Attentive" = share of the visible seconds with status attentive (green).
Rules: `data_abt_Armaan/time_rules/attention_time.py` (raw angles, direction per second, episode after 10 s, ends after 5 s,
a lost face = not visible and closes the episode).

**Label check (238 human labels from online_004, `experiments_Tamara/labels/direction_labels.csv`):**

| System setting | Direction correct | Attentive-or-not correct |
|---|---|---|
| personal baseline (first 60 visible s) | 42.0 % | 56.3 % |
| **raw angles, no baseline (default)** | **64.7 %** | **76.1 %** |

Left/right: the labels and the system use the same convention (swapping gives 38.7 %). Results in `../results/zoom_runs/t15_*`.
The labels describe the head direction relative to the camera. One video only: development results, not a final test.
