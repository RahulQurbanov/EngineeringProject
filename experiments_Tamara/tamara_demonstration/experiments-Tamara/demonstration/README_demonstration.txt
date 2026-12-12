# Final Demonstration – Tamara

## Overview

The final demonstration evaluates the Smart Classroom Attention Analyzer using a controlled four-participant recording lasting 293 seconds.

## New contributions

- Evaluation of independent eye and head movements.
- Comparison of raw gaze, corrected gaze and head-pose estimation.
- Comparison of the original and modified temporal attention rules.
- Integration of the final attention pipeline with the existing Streamlit dashboard.
- Updated gallery configuration for four participants.
- Reusable evaluation and dashboard compatibility scripts.

## Experimental results

| Metric | Result |
|---|---:|
| Participants | 4 |
| Recording duration | 293 seconds |
| Processed observations | 1,172 |
| Face detection coverage | 97.87% |
| Head-direction agreement | 77.03% |
| Direction-derived binary attention agreement | 83.11% |
| Raw gaze direction agreement | 95.03% |
| Corrected gaze direction agreement | 97.45% |
| Head-pose agreement with overall gaze direction | 75.97% |
| Final temporal episode F1-score | 55.00% |
| Final temporal sample accuracy | 86.58% |
| Automated temporal tests | 10/10 passed |

## Final demonstration configuration

- Face detection: RetinaFace
- Gaze estimation: L2CS-Net
- Gallery layout: 2 × 2
- Personal baseline: disabled
- Side threshold: 20°
- Up/down thresholds: 15°
- Away threshold: 60°
- Down-side threshold: 35°
- Inattention threshold: 10 seconds
- Recovery threshold: 5 seconds
- Final attention classification: rule-based
- Dashboard: Streamlit

## New scripts

- `evaluate_gaze_tamara.py` – gaze and head-pose evaluation.
- `evaluate_temporal_tamara.py` – temporal episode evaluation.
- `dashboard_adapter_tamara.py` – conversion of final pipeline outputs to the existing dashboard interface.

## Limitations

The evaluation is based on one controlled four-participant recording and AI-assisted visual gaze annotations. The results represent agreement with reference annotations rather than independently measured eye-tracking accuracy. Gaze direction is an approximate indicator of attention and cannot establish cognitive engagement or understanding.

## Privacy and data protection

Participant recordings, facial crops, individual annotations and detailed attention histories are excluded from the repository. Only implementation files, configuration files and aggregate experimental results are shared.

The processed demonstration video and dashboard input files are retained locally.