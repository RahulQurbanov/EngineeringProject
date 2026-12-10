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

```bash
python3 -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r capture_Raphael/requirements.txt -r decision_Rahul/requirements.txt
python data_abt_Armaan/download_gaze_model.py                 # -> data_abt_Armaan/models/resnet50_gaze.onnx (95 MB)
```

## Check that everything works (1 minute, no camera)

```bash
python data_abt_Armaan/time_rules/test_attention_time.py       # -> ok
python decision_Rahul/AttentionDecider/test_decider.py         # -> all 44 checks passed
```

## Run the demo

```bash
MODEL=data_abt_Armaan/models/resnet50_gaze.onnx

# A. Live webcam + live dashboard (two terminals)
python capture_Raphael/capture/live_onnx_demo.py               # window with coloured boxes, Q = stop
streamlit run dashboard_Rahul/streamlit/live_gaze_app.py       # status per student, refreshes every second

# B. A Zoom call: automatic students, no tile layout needed
python data_abt_Armaan/time_rules/live_zoom.py --screen --model $MODEL --record --out runs/zoom_live           # live from the screen
python data_abt_Armaan/time_rules/live_zoom.py --video my_zoom_recording.mp4 --model $MODEL --record --out runs/zoom_rec
python data_abt_Armaan/time_rules/live_zoom.py --camera 0 --model $MODEL                                          # webcam, same rules

# C. Full report afterwards: open the *_session.csv in the dashboard ("Run from session.csv")
streamlit run dashboard_Rahul/streamlit/app.py
```

macOS: the first `--screen` run asks to allow Terminal under System Settings > Privacy & Security > Screen Recording.
Use `--region x,y,w,h` to watch only the Zoom gallery (faces in a shared slide would otherwise count as students).
Time-rule settings are command-line options on every tool (`--on-s 15`, `--side-deg 25`, ...); defaults = the agreed rules.

## Rules for the repo

- Work on a branch from `integration` (`git checkout integration && git pull && git checkout -b <name>/<topic>`), push it, open a pull request into `integration`.
- **Never commit** videos, face crops, participant clips, raw datasets or model weights: they show real, named people or are licensed. `.gitignore` blocks the usual file types; check `git status` before every commit.
- Formats between parts: only as written in `docs/INTERFACES.md`.

## Status (10 December)

| Part | Status |
|---|---|
| Data, ABTs, time rules (+ DIPSER evidence for 10 s) | done, tested |
| Decision layer, dashboards | done, 44 checks pass |
| Live webcam demo with time rules (ONNX) | done, tested on a recording; to be tried on each laptop camera |
| Zoom: automatic students (`live_zoom.py`) | done, tested on recordings; `--screen` still to try on a real call |
| Original L2CS path (`capture/live.py`) | works with the optional L2CS packages; the demo uses ONNX (one model everywhere) |
| Scripted session, direction labels, lighting results | **Tamara: open** (`experiments_Tamara/README.md`) |
| Known limits | IDs follow screen positions (a reshuffled gallery can swap IDs); looking down cannot tell writing from a phone |
