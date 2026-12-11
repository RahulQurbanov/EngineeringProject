# Tamara — clean integration handoff

Run commands from the repository root in PowerShell with Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_tamara.txt
python data_abt_Armaan/download_gaze_model.py
python data_abt_Armaan/time_rules/test_time_rules_tamara.py
```

Copy the authorized local model files into their original paths:
- `decision_Rahul/models/gaze_correction.joblib`
- `experiments_Tamara/models/attention_model_tamara.joblib` (renamed from attention_model.joblib).
The demo currently loads both even though direction rules control attention. Do not load untrusted joblib files. Model redistribution rights are not verified; weights are excluded from the public archive.

```powershell
New-Item -ItemType Directory -Force runs
python data_abt_Armaan/time_rules/live_zoom_demo_tamara.py --camera 0 --model data_abt_Armaan/models/resnet50_gaze.onnx --attention-model experiments_Tamara/models/attention_model_tamara.joblib --layout-file experiments_Tamara/results/integration_test/webcam_layout_tamara.json --layout-name webcam --duration 90 --baseline-s 0 --side-deg 20 --up-deg 15 --down-deg 15 --record --out runs/webcam_demo
```

For authorized prerecorded input, replace `--camera 0` with `--video PATH`, remove `--duration 90`, and use `--layout-file experiments_Tamara/dataset/config/layouts_tamara.json --layout-name online_004.mp4` (only for that exact layout). Keep generated outputs local.

Dataset scripts are in `experiments_Tamara/dataset/src/`. Place authorized recordings in `experiments_Tamara/dataset/data/videos/`. Run `python experiments_Tamara/dataset/src/dataset_tamara.py --help`. Runtime data filenames are unchanged. Existing team documentation remains intact; its original commands may require local datasets or models excluded from this package.

## Versions
- improved: fixed gallery layout and display
- corrected: calibration and missing-data temporal rules
- final: experimental ML integration
- demo: direction-based attention, separate immediate distraction and sustained episodes
Earlier versions retained for reproducibility. Original team source files remain unchanged. Baseline evaluation utilities already present in the earlier integration archive retain original names.

## Validation
Ten corrected-rule unit tests passed after renaming; all Python files compile. This does not establish live-camera or dashboard compatibility after packaging. Independent video validation, licensing and controlled T17 recording remain pending.
