# Gaze model on MPIIFaceGaze (cross-dataset)

Model: L2CS-Net architecture, ResNet-50, trained on Gaze360 only (yakhyo/gaze-estimation ONNX). Faces: RetinaFace.
Faces found: 2728/2728.

|                                  |   images |   mean_error_deg |   median_error_deg |
|:---------------------------------|---------:|-----------------:|-------------------:|
| no calibration (all images)      |  2728.00 |             9.98 |               8.61 |
| per-person offset (held-out 80%) |  2173.00 |             8.03 |               6.95 |

Mean bias (true - predicted): pitch -0.83 deg, yaw -0.10 deg.

## By |head yaw| bin (held-out images)

| abs_head_yaw_bin   |   images |   people |   raw_mean |   calibrated_mean |   calibrated_median |
|:-------------------|---------:|---------:|-----------:|------------------:|--------------------:|
| 0-10               |   712.00 |    15.00 |       9.58 |              7.74 |                6.90 |
| 10-20              |   698.00 |    15.00 |       9.45 |              7.82 |                6.77 |
| 20-30              |   536.00 |    15.00 |      10.48 |              8.13 |                6.72 |
| >30                |   227.00 |    10.00 |      12.00 |              9.38 |                7.71 |

## By person (held-out images)

| participant   |   raw_mean |   calibrated_mean |
|:--------------|-----------:|------------------:|
| p00           |       7.19 |              7.10 |
| p01           |       7.93 |              6.77 |
| p02           |       7.02 |              6.96 |
| p03           |      17.62 |             12.62 |
| p04           |       6.58 |              6.53 |
| p05           |       6.70 |              5.17 |
| p06           |       6.40 |              6.25 |
| p07           |      12.21 |             11.30 |
| p08           |      12.05 |             11.30 |
| p09           |      10.78 |              9.00 |
| p10           |      15.64 |              9.26 |
| p11           |      12.77 |              7.72 |
| p12           |       8.53 |              8.52 |
| p13           |      12.71 |              8.48 |
| p14           |       7.58 |              5.39 |

Correlation predicted vs true: yaw 0.76, pitch 0.34.
For reference: L2CS-Net paper 3.92 deg (trained and tested on MPIIFaceGaze, leave-one-person-out).
