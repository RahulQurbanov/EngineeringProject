# decision_Rahul

The decision layer: session CSV in, decisions + episodes + summary out. Formats: `docs/INTERFACES.md` (examples in `AttentionDecider/demo_data/`).

## Files and what is inside

| file | contains | task |
|---|---|---|
| `AttentionDecider/attention_time.py` | pointer to the project's single time-rules module (`data_abt_Armaan/time_rules/attention_time.py`, final E5 rules): `TimeRules`, `AttentionTracker.update(row)` (direction per second, episodes), `run_session`, `summarize` | time rules |
| `AttentionDecider/attention_decider.py` | `AttentionDecider` with `calibrate()`, `decide()`, `correct_gaze()`, `process_session()`, `close()`; zone = nearest calibration direction with a 2.5 s no-flicker rule; `face_lost`; no calibration -> zone `unknown` | prototype, stable decisions, time rules |
| `AttentionDecider/run_demo.py` | the one command: `load_frames_function` (finds Raphael's `live.py`), `calibrate_live`, `run_session` (writes the 4 CSV files), `replay_frames`, command-line options (`--source`, `--calib`, `--side-deg`, `--on-s`, `--pitch-sign`, `--correct-gaze`, ...) | prototype |
| `AttentionDecider/session_summary.py` | `load_decisions`, `with_dt`, `overview` (used by the dashboard) | dashboard |
| `AttentionDecider/check_capture.py` | checks Raphael's `frames()` against the contract; `--directions` = guided 30 s that prints the pitch sign | gaze check, PR review |
| `AttentionDecider/make_samples.py` | writes the synthetic demo files in `AttentionDecider/demo_data/` (session, calibration, and the decision / episodes / summary they produce) | formats |
| `AttentionDecider/test_decider.py` | 44 checks (time rules, stability, contract, live calibration, gaze-check logic) | all |
| `gaze_correction/gaze_check.py` | compares the ABT model with the live model (sign, units, offset, scale, swapped axes) | gaze check |
| `gaze_correction/gaze_check_abt_model.py` | runs `resnet50_gaze.onnx` on a video (needs the `.onnx`, not tested here) | gaze check |
| `models/train_models.py` | all experiments and model training on Armaan's ABTs: `part1`, `live`, `part2`, `gaze`, `all` | experiments |
| `models/evaluate_time_rules.py` | how the time rules agree with the experts on DIPSER, plus a settings sweep | time rules |
| `models/*.joblib` | `gaze_correction.joblib` (optional correction); `attention_rule*.joblib` = the retired threshold rules, kept for comparison | |
| `models/results/` | result tables and plots | |

## Install and run (from the repo root)

```bash
pip install -r decision_Rahul/requirements.txt
python decision_Rahul/AttentionDecider/test_decider.py                       # 44 checks, about 5 s
python decision_Rahul/AttentionDecider/run_demo.py --source replay --session decision_Rahul/AttentionDecider/demo_data/session_example.csv --calib decision_Rahul/AttentionDecider/demo_data/calibration_example.csv --out decision_Rahul/runs/demo
python decision_Rahul/AttentionDecider/run_demo.py --source replay --session decision_Rahul/AttentionDecider/demo_data/session_example.csv --out decision_Rahul/runs/nocal     # online-video mode: zone unknown
python decision_Rahul/AttentionDecider/run_demo.py --source live --student S01 --duration 120                                  # needs capture_Raphael/capture/live.py
python decision_Rahul/AttentionDecider/check_capture.py --directions                                                           # check Raphael's capture
python decision_Rahul/models/evaluate_time_rules.py                                                                            # time rules vs experts (needs data_abt_Armaan)
```
Every run writes `session.csv`, `decision.csv`, `episodes.csv`, `summary.csv` into `decision_Rahul/runs/<name>/` (git-ignored by `decision_Rahul/.gitignore`).
The code finds the repo root (the folder that contains `decision_Rahul/`) and Armaan's data (the folder with `abt_dipser.csv` under `data_abt_Armaan/`) by itself. Override with the environment variables `REPO_ROOT` and `ABT_DIR`.

## How to check each task

| task | command | expected |
|---|---|---|
| formats (contract) | `test_decider.py` | the lines "sample has the contract columns", "decision.csv written by run_demo" are `ok`; end: `all 44 checks passed` |
| time rules | `test_decider.py` | `ok` for: 5 s glance ignored, 25 s and 20 s lapses found, looking down is attentive, camera off never an episode, turned away found, works at 1.3 s per row |
| stable decisions | `test_decider.py` | `ok` for: face_present=0 -> face_lost, 2 s glance at the phone does not change the zone, no calibration -> zone unknown |
| prototype (replay) | `run_demo.py --source replay ...` | 4 CSV files in `decision_Rahul/runs/demo/`; summary shows S01 1 episode (25 s), S02 1 (20 s), S03 1 (30 s) and 40 s not visible |
| prototype (live) | `run_demo.py --source live ...` | after Raphael's code is in: asks you to look at each zone, then writes the 4 files |
| gaze check | `check_capture.py --directions` | `CONTRACT OK` and `PITCH OK` (or the instruction to use `--pitch-sign -1`) |
| dashboard | see `dashboard_Rahul/streamlit/README.md` | |

## Problems

- `Could not find the repo root`: run from inside the repo, or set `REPO_ROOT`.
- `Could not find Armaan's ABT files`: set `ABT_DIR=<folder that contains abt_dipser.csv>`.
- `No capture/live.py found`: Hicham's capture is in `capture_Raphael/capture/live.py` (needs the optional L2CS packages); otherwise use `--source replay`, or the ONNX live demo `capture_Raphael/capture/live_onnx_demo.py`.
