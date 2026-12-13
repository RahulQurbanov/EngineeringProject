# E1 and E2 results (MPIIFaceGaze, 2,728 images, 15 people)

Produced by `python -m data_abt_Armaan.src.gaze_eval` (E1) and the head-as-gaze baseline of the EDA step (E2)
from the extracted L2CS-Net predictions; only these summary tables are kept in the repository.

| File | Report |
|---|---|
| `summary.csv` | E1: raw error 9.98° mean; per-person offset 8.03° mean / 6.95° median |
| `by_head_yaw_bin.csv`, `gaze_error.png` | Table 5.2 and Figure 5.1 |
| `by_person.csv` | per-person errors |
| `mpii_head_as_gaze_baselines.csv` | Table 5.3 (head direction 22.1° / 16.5° / 13.9° median) |
