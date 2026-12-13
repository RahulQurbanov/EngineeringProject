# Time rules for the attention decision

`attention_time.py` turns the per-second gaze of each student into what the professor sees.
One code path for live use (`AttentionTracker.update(row)`) and offline evaluation (`run_session`, `summarize`).

| Step | Rule (default, all settable) |
|---|---|
| Baseline | default: raw angles (camera on top of the screen). Option `--baseline-s 60`: each student's straight-ahead = median gaze of the first 60 visible seconds (camera off to the side). Raw angles matched the human labels better (T15: 64.7 % vs 42.0 %) |
| Direction | forward: within 20° sideways and ±15° up/down · **down** (more than 15° down, up to 35° sideways) · left / right: more than 20° sideways · up: more than 15° up · away: more than 60° sideways · not_visible: no face (camera off, empty tile, face out of view) |
| Attentive | forward and down = attentive (down = notebook, writing); left, right, up, away = not attentive; not_visible = neither, reported separately |
| Per second | status and episodes use the direction of each second; the majority of the last 5 s is used only for % attentive in the summary |
| Episode | starts after **10 s** of continuous inattention, ends after 5 s of attention again; a lost face or a gap > 3 s closes it |
| Summary | per student: visible time, % attentive, episodes, longest episode, episode times, time not visible |

Angles: pitch < 0 = looking down (checked on MPIIFaceGaze for `resnet50_gaze.onnx`); for another model check the sign
first (Trello T4) or pass `--pitch-sign -1`. Durations use the real timestamps (capture runs at ~1 row per 1–1.5 s).
Thresholds are about twice the measured gaze error (7–10°), so noise alone does not flag a student.

```bash
python time_rules/test_attention_time.py                       # scripted session: 5 s glance ignored, 25 s and 20 s episodes found
python time_rules/attention_time.py session.csv --out-prefix out/run1 --on-s 15   # decisions, episodes, summary CSVs
python time_rules/dipser_time_window.py                         # evaluation below
```

Input: the session CSV from `docs/INTERFACES.md` (optional extra column `person_present` = the Zoom tile shows a person).
Output: `*_decisions.csv` (timestamp, student_id, direction, attentive_raw, attentive_smoothed, in_episode, status),
`*_episodes.csv` (student_id, start, end, duration_s), `*_summary.csv` (one row per student).
`status` is what the dashboard colours: attentive (green), looking_away (amber, shorter than on_s), inattentive (red), not_visible (grey).

## Why 10 seconds (DIPSER, real lecture, 5 students, 1,395 labelled seconds)

**How long are real lapses?** The experts marked 74 "less attentive" spells (388 s). Most are short: median 2 s,
75 % last 6 s or less, longest 54 s.

| Minimum episode length | Spells caught | Share of less-attentive time caught |
|---|---|---|
| 5 s | 22 of 74 | 76.8 % |
| **10 s** | **14 of 74** | **62.6 %** |
| 15 s | 5 of 74 | 35.8 % |
| 30 s | 2 of 74 | 23.2 % |

A 30 s rule would miss three quarters of the less-attentive time; 5 s would report many glances.
10 s ignores 60 short lapses (normal glances while thinking) but still covers about two thirds of the less-attentive time,
so it is the default; the dashboard keeps 10 / 15 / 30 s as a setting.

**How well does gaze direction match the expert label?** (`ABTs/time_window_dipser.csv`)

| Method | Balanced accuracy |
|---|---|
| raw direction per second | 0.578 |
| majority smoothing 5 s / 15 s / 60 s | 0.547 / 0.520 / 0.485 |
| episodes, 10 s | 0.527 |

- Looking sideways, up or away is a strong but incomplete signal: in those seconds the student is "less attentive" 57 % of the time,
  twice the base rate (28 %). But 65 % of the less-attentive seconds (253 of 388) have the student facing forward:
  the experts also judged posture and expression, which gaze cannot see.
- Smoothing lowers the per-second score here because the expert lapses are mostly 1–6 s long.
  The per-second score is therefore not the right test for the time rules: their job is to report the
  longer lapses (≥ 10 s) without false alarms, which is what the scripted session (Trello T17) measures.
- Desk cameras in DIPSER stand to the side of each student; the per-student baseline handles this
  (no camera-placement shortcut, unlike the random forest with face position, 0.354).

## End-to-end demo on a real Zoom recording (`demo/`, first version of the rules)

> Historical example made with the first version of the rules (60 s baseline, 5 s smoothing). The current results for all
> seven recordings, with the final rules and Tamara's corrected layouts, are in `experiments_Tamara/zoom_eval/README.md`.

`zoom_session.py` on Tamara's `online_005.mp4` (9 tiles, 120 s) → `demo/session_online_005.csv` (one row per tile per second,
INTERFACES.md format + `person_present`, `tile_id`) → `attention_time.py` → decisions, episodes, summary:

| Student (tile) | % attentive | Episodes (≥ 10 s) | Times |
|---|---|---|---|
| S01 | 79.0 | 1 | 109–119 s |
| S02 | 51.3 | 1 | 52–101 s |
| S03 | 81.5 | 1 | 56–74 s |
| S04 | 95.0 | 0 | |
| S05 | 97.5 | 0 | |
| S06 | 84.0 | 1 | 31–42 s |
| S07 | 71.4 | 1 | 72–84 s |
| S08 | 77.3 | 0 | |
| S09 | 100.0 | 0 | |

Not validated yet (no per-second labels for this video). Known artefact: S07 is tile r3c1, where Zoom shows a
different person at 50–90 s (DECISIONS.md); his episode at 72–84 s may come from the other person's baseline.
This is why the capture must flag tile changes (Trello T35).

```bash
python time_rules/zoom_session.py online_005.mp4 --layouts config/layouts.json --out demo/session_online_005.csv --model ../models/resnet50_gaze.onnx
python time_rules/attention_time.py demo/session_online_005.csv --out-prefix demo/online_005
```
