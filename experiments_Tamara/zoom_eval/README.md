# Zoom recordings: whole pipeline on all 7 videos (T15)

Only numbers are stored here. The videos, crops and participant clips stay on Tamara's computer (real, named people).

## Files

| File | What |
|---|---|
| `run_all_videos.py` | Runs every recording: face + gaze per tile, 1 frame per second (`zoom_session.py`), then the time rules (`attention_time.py`). Makes one row per video in `all_videos_summary.csv` |
| `compare_labels.py` | Joins the human direction labels with the system's direction at the same video, tile and second. Reports accuracy, per direction and per video, and a confusion table |
| `../DECISIONS_excluded_crops.csv` | Crops/tiles excluded in the T9 tile check (person changes, camera off, hidden tile) |
| `../results/zoom_runs/` | Results of the run on 10 Dec: `<video>_session / _decisions / _episodes / _summary.csv` + `all_videos_summary.csv` |

Student IDs here follow the tile order (S01 = r1c1, ...); the tile name is in the `tile_id` column of every session file, so the labels can be joined.

## Commands (from the repo root, venv active)

```bash
# 1. all videos (about 15-30 min per video; skips videos whose session file already exists)
python experiments_Tamara/zoom_eval/run_all_videos.py --videos <your folder>/data/videos \
  --layouts <your folder>/config/layouts.json --model data_abt_Armaan/models/resnet50_gaze.onnx \
  --out experiments_Tamara/results/zoom_runs --excluded experiments_Tamara/DECISIONS_excluded_crops.csv

# 2. after correcting the labels (human_review rows only are used)
python experiments_Tamara/zoom_eval/compare_labels.py --labels <your folder>/data/annotations/direction_labels.csv \
  --runs experiments_Tamara/results/zoom_runs --excluded experiments_Tamara/DECISIONS_excluded_crops.csv \
  --out experiments_Tamara/results/t15
# run it once more with --swap-lr: whichever gives the higher left/right accuracy shows which convention the labels use
```

## Results so far (10 Dec)

| video | tiles | used | face found | attentive | episodes | note |
|---|---|---|---|---|---|---|
| online_001 | 25 | 21 | 97.2 % | 73.8 % | 13 | 4 tiles dropped: person changes |
| online_002 | 9 | 9 | 99.9 % | 61.3 % | 7 | |
| online_003 | 16 | 15 | 80.3 % | 42.8 % | 13 | crop window shifted; 3 tiles almost never show a face — fix layout and re-run |
| online_004 | 10 | 10 | 99.3 % | 58.5 % | 9 | |
| online_005 | 9 | 8 | 99.9 % | 76.9 % | 5 | |
| online_006 | 25 | 24 | 96.8 % | 86.0 % | 5 | |
| online_007 | 5 | 4 | 100 % | 98.1 % | 0 | |

All 7 videos: 91 students (tiles), median 83.2 % attentive, 42 students with at least one episode,
52 episodes, median episode 29.5 s (longest 119 s). Default time rules: raw angles (no personal baseline), episode after 10 s.

**Label check (T15, 238 human labels from online_004, `experiments_Tamara/labels/direction_labels.csv`):**

| System setting | Direction correct | Attentive-or-not correct |
|---|---|---|
| personal baseline (first 60 visible s) | 42.0 % | 56.3 % |
| **raw angles, no baseline (default since 11 Dec)** | **64.7 %** | **76.1 %** |

Left/right: the labels and the system use the same convention (swapping gives 38.7 %). Results in `../results/T15/`.
Students who keep one pose (e.g. always turned to the right) are "forward" with a baseline but "right" in the labels;
the labels describe the head direction relative to the camera. One video only: development results, not a final test.
