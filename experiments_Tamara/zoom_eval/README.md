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
| online_001 | 25 | 21 | 97.2 % | 70.6 % | 13 | 4 tiles dropped: person changes |
| online_002 | 9 | 9 | 99.9 % | 67.3 % | 10 | |
| online_003 | 16 | 15 | 80.3 % | 74.4 % | 6 | crop window shifted; 3 tiles almost never show a face — fix layout and re-run |
| online_004 | 10 | 10 | 99.3 % | 73.8 % | 8 | |
| online_005 | 9 | 8 | 99.9 % | 81.6 % | 4 | |
| online_006 | 25 | 24 | 96.8 % | 82.6 % | 6 | |
| online_007 | 5 | 4 | 100 % | 97.9 % | 0 | |

All 7 videos: 91 students (tiles), median 84.9 % attentive, 37 students with at least one episode,
47 episodes, median episode 23 s (longest 89 s). Default time rules (episode after 10 s).

**Label check (only 22 human labels so far, all in online_004 — too few to report):** the system's "left" and
"right" match the labels only after swapping left/right, so the labels and the system use opposite conventions.
Decide one convention before correcting the rest. Small head turns labelled left/right are often "forward" for
the system, because it only calls a turn "side" beyond 20° from the student's own straight-ahead.
