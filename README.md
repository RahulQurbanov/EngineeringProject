# Smart Classroom Attention Analyzer

P170M109 Computational Intelligence and Decision Making, KTU · Group 1, Topic 1 · El Bouzidi Hicham, Gurbanov Rahul, Mollah Armaan, Yegorova Tamara

Several students in one Zoom call (or in front of webcams). For every student, about once per second, the system finds the face,
estimates the gaze with L2CS-Net (`resnet50_gaze.onnx`) and decides with **time rules** whether the student is attentive:

- looking **forward or down** (notebook, writing) = attentive
- looking **sideways, up or turned away** = inattentive, but only after **10 s** in a row (short glances are ignored)
- camera off / empty tile = **not visible**, never counted as inattentive

The professor sees coloured boxes live (green attentive · amber looking away · red inattentive episode · grey not visible)
and, afterwards, a per-student summary (% attentive, episodes and their times) and the class attention curve.

## Folders

| Folder | Owner | What is inside |
|---|---|---|
| `capture_Raphael/` | Hicham | webcam capture, calibration, **live ONNX demo** (`capture/live_onnx_demo.py`) |
| `decision_Rahul/` | Rahul | `AttentionDecider` (time rules + zones + face-lost), `run_demo.py`, tests, model experiments |
| `dashboard_Rahul/streamlit/` | Rahul, Hicham | `app.py` = full report from a session CSV · `live_gaze_app.py` = live dashboard during the webcam demo |
| `data_abt_Armaan/` | Armaan | ABTs + data quality reports, `time_rules/` (rules, tests, Zoom tools `live_zoom.py`, `zoom_session.py`, `render_overlay.py`) |
| `experiments_Tamara/` | Tamara | experiments: scripted session, lighting, direction labels (see its README) |
| `docs/INTERFACES.md` | all | the CSV formats every part reads and writes |

## Install (once)

Needs **Python 3.10 or newer** (3.12 recommended; macOS's built-in 3.9 cannot install `uniface`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate        # Windows: py -3.12 -m venv .venv && .venv\Scripts\activate
pip install --upgrade pip
pip install -r capture_Raphael/requirements.txt -r decision_Rahul/requirements.txt
python data_abt_Armaan/download_gaze_model.py                 # -> data_abt_Armaan/models/resnet50_gaze.onnx (95 MB)
```

## Check that everything works (1 minute, no camera)

```bash
python data_abt_Armaan/time_rules/test_attention_time.py       # -> ok
python decision_Rahul/AttentionDecider/test_decider.py         # -> all 44 checks passed
python experiments_Tamara/end_to_end/test_time_rules_tamara.py  # -> 6/6 passed
```

## Run the demo

Use **two Terminal windows**, both in the repo folder with `source .venv/bin/activate`:
window 1 runs the camera or Zoom capture, window 2 the live dashboard (open http://localhost:8501).

Directions are measured from the raw gaze angles, which assumes the camera sits on top of the screen (normal
laptop / Zoom). If a camera is off to the side, add `--baseline-s 60`: each student's straight-ahead is then learned
from their first 60 visible seconds (everyone should look at the screen during that minute).

```bash
MODEL=data_abt_Armaan/models/resnet50_gaze.onnx

# Window 1 - pick one:
python data_abt_Armaan/time_rules/live_zoom.py --screen --model $MODEL --record --out runs/zoom_live   # A. live Zoom call (gallery view)
python data_abt_Armaan/time_rules/live_zoom.py --camera 0 --model $MODEL --out runs/webcam            # B. webcam, several people
python capture_Raphael/capture/live_onnx_demo.py                                                     # C. webcam (Hicham's demo, gaze arrows)
python data_abt_Armaan/time_rules/live_zoom.py --video my_zoom_recording.mp4 --model $MODEL --record --out runs/zoom_rec   # D. a recording

# Window 2 - live dashboard (status per student, refreshes every second, follows the newest run):
streamlit run dashboard_Rahul/streamlit/live_gaze_app.py

# Afterwards - full report: "Run from session.csv" and upload runs/<name>_session.csv
streamlit run dashboard_Rahul/streamlit/app.py
```

Press **q** in the camera window to stop; that writes `<out>_session / _decisions / _episodes / _summary.csv`
(and `_overlay.mp4` with `--record`). Ctrl+C stops the dashboard.

macOS: the first `--screen` run asks to allow Terminal under System Settings > Privacy & Security > Screen Recording
(and the first camera run under Camera); allow it and run the command again.
Use `--region x,y,w,h` to watch only the Zoom gallery (faces in a shared slide would otherwise count as students).
Time-rule settings are command-line options on every tool (`--on-s 15`, `--side-deg 25`, ...); defaults = the agreed rules.

All 7 of Tamara's Zoom recordings have been run through the pipeline: `experiments_Tamara/zoom_eval/README.md`.

## Rules for the repo

- Work on a branch from `integration` (`git checkout integration && git pull && git checkout -b <name>/<topic>`), push it, open a pull request into `integration`.
- **Never commit** videos, face crops, participant clips, raw datasets or model weights: they show real, named people or are licensed. `.gitignore` blocks the usual file types; check `git status` before every commit.
- Formats between parts: only as written in `docs/INTERFACES.md`.

## Status (13 December)

| Part | Status |
|---|---|
| Data, ABTs, time rules (+ DIPSER evidence for 10 s) | done, tested |
| Decision layer, dashboards | done, 44 checks pass |
| Live webcam demo with time rules (ONNX) | done, tested on a recording; to be tried on each laptop camera |
| Zoom: automatic students (`live_zoom.py`), live dashboard while it runs | done, tested on recordings; `--screen` still to try on a real call |
| All 7 Zoom recordings through the pipeline | done (13 Dec, final rules, Tamara's corrected layouts): 95 students, results in `experiments_Tamara/results/zoom_runs/` |
| Original L2CS path (`capture/live.py`, `run_demo.py --source live`) | not part of the demo; the demo uses ONNX everywhere |
| Controlled four-person session (E5), direction labels (E3), lighting (E4) | done: `experiments_Tamara/results/E5/` (incl. bootstrap CIs), `experiments_Tamara/results/zoom_runs/t15_*` (incl. CIs), `experiments_Tamara/results/E4_final_rules/` |
| Gaze error and head pose vs gaze (E1, E2) | done: summary tables in `data_abt_Armaan/evidence/E1_E2/` |
| Known limits | IDs follow screen positions (a reshuffled gallery can swap IDs); looking down cannot tell writing from a phone |
