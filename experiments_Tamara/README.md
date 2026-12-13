# experiments_Tamara

Tamara's experiments. Everything else (capture, decision layer, dashboards, time rules) is ready on the `integration`
branch, so these steps only use existing commands. Results (CSV tables and .png figures) go into the `results/` folders here.
**Never commit videos, face crops or participant clips** (real, named people): keep them in a `data/` or `videos/`
folder here, which Git ignores.

## 0. Set up (once, about 10 minutes)

```bash
git clone https://github.com/RahulQurbanov/EngineeringProject.git     # or: git fetch && git pull, if you already have it
cd EngineeringProject
git checkout integration
git checkout -b tamara/experiments
python3 -m venv .venv && source .venv/bin/activate                    # Windows: .venv\Scripts\activate
pip install -r capture_Raphael/requirements.txt -r decision_Rahul/requirements.txt
python data_abt_Armaan/download_gaze_model.py
python data_abt_Armaan/time_rules/test_attention_time.py              # must print: ok
```

## 1. Scripted session (Trello T17), most important, the demo depends on it

**Goal:** show that the 10-second rule catches real look-aways, ignores short glances, and does not punish writing.

1. **Record** a Zoom call with 3-4 of us: gallery view, **no screen share**, normal speed, 4-5 minutes.
   Zoom > Record (on this computer). Keep the video in `experiments_Tamara/end_to_end_tests/videos/` (ignored by Git).
2. **Everyone follows the script**, each person at slightly different times so the tiles do not all change at once:

   | Seconds | Action | Expected |
   |---|---|---|
   | 0-60 | look at the screen | green (this sets each person's "straight ahead") |
   | 60-90 | write in a notebook | green (down = attentive) |
   | 90-95 | quick glance to the side | stays green / amber, no episode |
   | 95-115 | screen | green |
   | 115-140 | look to the side (phone, window) | red after 10 s |
   | 140-160 | screen | green again |
   | 160-180 | look up | red after 10 s |
   | 180-200 | screen | green |
   | 200-210 | camera off | grey, never red |
   | 210-240 | screen | green |

   Write down the real start and end seconds of each action per person (a stopwatch or the recording's time).
3. **Run the system** on the recording (writes the CSVs and an overlay video with the student IDs):
   ```bash
   python data_abt_Armaan/time_rules/live_zoom.py --video experiments_Tamara/end_to_end_tests/videos/scripted.mp4 \
     --model data_abt_Armaan/models/resnet50_gaze.onnx --record --no-window --out experiments_Tamara/end_to_end_tests/results/scripted
   ```
   Open `results/scripted_overlay.mp4` and note which ID (S01, S02, ...) each person got.
4. **Fill the script CSV** with those IDs and your times: copy `end_to_end_tests/script_template.csv` to
   `end_to_end_tests/script_scripted.csv`; actions: `forward, down, glance, side, up, away, camera_off`.
5. **Score it:**
   ```bash
   python experiments_Tamara/end_to_end_tests/evaluate_scripted_session.py \
     --script experiments_Tamara/end_to_end_tests/script_scripted.csv \
     --decisions experiments_Tamara/end_to_end_tests/results/scripted_decisions.csv \
     --episodes experiments_Tamara/end_to_end_tests/results/scripted_episodes.csv \
     --out experiments_Tamara/end_to_end_tests/results/scripted_eval
   ```
   It prints found / missed episodes, false alarms and after how many seconds the system turned red.
   Optional: try `--on-s 15` in step 3 and compare.
6. Open `results/scripted_session.csv` in `streamlit run dashboard_Rahul/streamlit/app.py` ("Run from session.csv")
   and take a screenshot of the per-student summary for the slides.

## 2. Lighting (Trello T16)

Done. The script is `lighting/lighting_experiment_tamara.py`; the results with the final time rules (Table 5.5 of the report) are in `results/E4_final_rules/` and are produced by `zoom_eval/e4_final_rules.py`.
If you need to (re)measure: record 1 minute each with normal light, dim light and a window behind you, then for each:
```bash
python data_abt_Armaan/time_rules/live_zoom.py --video experiments_Tamara/lighting/videos/dim.mp4 \
  --model data_abt_Armaan/models/resnet50_gaze.onnx --no-window --out experiments_Tamara/lighting/results/dim
python -c "import pandas as pd; d=pd.read_csv('experiments_Tamara/lighting/results/dim_session.csv'); print('face found', round(d.face_present.mean()*100,1), '%')"
```
Table: condition | face found % | % attentive while looking at the screen.

## 3. Direction labels (Trello T15)

Pre-labels from the gaze model for all 1,188 crops: `data_abt_Armaan/ABTs/zoom_prelabels.csv` (column `pre_label`).
1. Use **one convention: Left / Right = the student's own left / right** (on the screen that is mirrored: own left = image right).
2. Copy the file to `experiments_Tamara/labels/zoom_labels_reviewed.csv`, add a column `reviewed`, and fill it while looking
   at the crops (Forward, Down, Left, Right, Up, Unknown). Skip rows with `excluded = 1`. 150-200 rows across all videos is enough.
3. Accuracy:
   ```bash
   python -c "import pandas as pd; d=pd.read_csv('experiments_Tamara/labels/zoom_labels_reviewed.csv').dropna(subset=['reviewed']); \
   att={'Forward':1,'Down':1}; print('direction accuracy', round((d.pre_label==d.reviewed).mean(),3)); \
   print('attentive vs not accuracy', round((d.pre_label.map(att).fillna(0)==d.reviewed.map(att).fillna(0)).mean(),3)); \
   print(pd.crosstab(d.reviewed, d.pre_label))"
   ```
   Note: the model's left/right may be mirrored against your convention; the attentive-vs-not accuracy is what matters for the system.

## 4. Video licences (Trello T9)

Fill the licence table in `experiments_Tamara/DECISIONS.md` (link + licence per video). Only Creative Commons videos
may appear in the slides or the demo.

## 5. Commit and send

```bash
git status                                   # check: no .mp4 / .mov / .jpg files listed
git add experiments_Tamara
git commit -m "Tamara: scripted session, lighting, labels"
git push -u origin tamara/experiments
```
Then open a pull request into `integration` (not `main`) and tell Armaan.
