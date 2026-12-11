# Tamara file changes

- `experiments_Tamara/attention_time_demo_tamara.py` — Tamara's variant of the attention rules (no personal baseline by default, yaw_sign).
- `experiments_Tamara/live_zoom_demo_tamara.py` — Tamara's variant of live_zoom.py (fixed webcam layout, optional joblib models).
- `experiments_Tamara/end_to_end/evaluate_session.py` -> `experiments_Tamara/end_to_end/evaluate_session_tamara.py`
- `experiments_Tamara/end_to_end/test_scenario.csv` -> `experiments_Tamara/end_to_end/test_scenario_tamara.csv`
- `experiments_Tamara/end_to_end/test_time_rules.py` -> `experiments_Tamara/end_to_end/test_time_rules_tamara.py`
- `experiments_Tamara/lighting/lighting_experiment.py` -> `experiments_Tamara/lighting/lighting_experiment_tamara.py`
- `experiments_Tamara/models/attention_model.joblib` -> `experiments_Tamara/models/attention_model_tamara.joblib`
- `experiments_Tamara/zoom_eval/compare_gaze_head.py` -> `experiments_Tamara/zoom_eval/compare_gaze_head_tamara.py`
- `experiments_Tamara/zoom_eval/comparison.csv` -> `experiments_Tamara/zoom_eval/comparison_tamara.csv`
- `experiments_Tamara/zoom_eval/optimize_thresholds.py` -> `experiments_Tamara/zoom_eval/optimize_thresholds_tamara.py`
- `experiments_Tamara/zoom_eval/threshold_experiment.py` -> `experiments_Tamara/zoom_eval/threshold_experiment_tamara.py`
- `experiments_Tamara/zoom_eval/train_binary_attention.py` -> `experiments_Tamara/zoom_eval/train_binary_attention_tamara.py`

Original team code preserved. Duplicate nested experiment archive, caches, virtual environment, raw videos, individual logs and raw ABTs excluded. Original synthetic examples retained for compatibility.


## Merge into integration (Armaan, 11 Dec)
- `results/zoom_runs/` keeps the original names and the results with the agreed 10 s rule (the `*_tamara.csv` copies were the older 15 s run and were removed).
- `DECISIONS_excluded_crops.csv` restored (needed by `run_all_videos.py` and `compare_labels.py`).
- `test_time_rules_tamara.py` found a bug in `attention_time.py` (looking away before and after a camera-off gap was added into one episode); fixed in both copies, all tests pass. The 7-video results did not change.
- The demo uses `data_abt_Armaan/time_rules/live_zoom.py`; the `*_demo_tamara.py` variants are kept for her experiments.
