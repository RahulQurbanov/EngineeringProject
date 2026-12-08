# abt_zoom

## abt_zoom

Rows 1,188; features 15; target direction, attentive; group column video_name, tile_uid.

- 1,188 tile crops from 7 recordings, 99 tiles, one crop per tile every 10 s; 109 excluded by the tile check (use `excluded == 0`).
- Face found by our pipeline in 94.0% of crops (Tamara's Haar screen: 57.2%).
- Human-reviewed direction labels so far: 23; pre-labels for all crops in zoom_prelabels.csv (T8). Attentive/inattentive agreement of pre-label and review on 22 crops: 55%.
- Split by `video_name` (never at random: the 12 crops of one tile are one person).
- Left/right: the reviewed labels use both conventions; only attentive (forward/down) vs not is reliable so far.

Continuous features:

| Feature         |   Count |   % Miss |   Card. |      Min |      Q1 |     Mean |   Median |       Q3 |       Max |   Std. Dev. |
|:----------------|--------:|---------:|--------:|---------:|--------:|---------:|---------:|---------:|----------:|------------:|
| face_conf       |    1117 |    5.980 |      61 |    0.508 |   1.000 |    0.996 |    1.000 |    1.000 |     1.000 |       0.035 |
| face_w_rel      |    1117 |    5.980 |     244 |    0.050 |   0.154 |    0.182 |    0.177 |    0.206 |     0.424 |       0.043 |
| face_cx_rel     |    1117 |    5.980 |     530 |    0.159 |   0.487 |    0.532 |    0.530 |    0.576 |     0.810 |       0.087 |
| face_cy_rel     |    1117 |    5.980 |     442 |    0.108 |   0.435 |    0.533 |    0.528 |    0.619 |     0.932 |       0.133 |
| pred_gaze_yaw   |    1117 |    5.980 |    1106 |  -76.616 | -12.384 |   -0.986 |   -0.684 |   12.089 |    72.566 |      21.713 |
| pred_gaze_pitch |    1117 |    5.980 |    1098 |  -69.959 | -15.583 |   -8.705 |   -7.537 |    0.824 |    34.205 |      13.982 |
| d_gaze_yaw      |    1043 |   12.210 |    1010 |  -70.826 |  -6.216 |    0.800 |    0.000 |    7.677 |    74.524 |      16.323 |
| d_gaze_pitch    |    1043 |   12.210 |    1004 |  -47.331 |  -4.574 |   -0.160 |    0.000 |    4.493 |    42.616 |       9.655 |
| head_yaw        |    1117 |    5.980 |    1106 |  -85.733 |  -7.180 |    0.357 |   -0.463 |    7.585 |    78.534 |      18.973 |
| head_pitch      |    1117 |    5.980 |    1094 |  -82.086 |  -5.668 |    0.798 |    1.422 |    7.832 |    60.114 |      12.702 |
| head_roll       |    1117 |    5.980 |    1093 | -162.375 |  -3.154 |    0.610 |    0.366 |    4.079 |    59.695 |      10.672 |
| brightness_gray |    1188 |    0.000 |    1089 |   34.750 | 106.528 |  122.579 |  122.480 |  143.107 |   199.370 |      26.867 |
| blur_score      |    1188 |    0.000 |    1173 |   11.670 |  69.168 | 1078.109 |  392.475 | 1181.568 | 13209.850 |    1793.196 |

Categorical features:

| Feature      |   Count |   % Miss |   Card. | Mode    |   Mode Freq |   Mode % | 2nd Mode   |   2nd Mode Freq |   2nd Mode % |
|:-------------|--------:|---------:|--------:|:--------|------------:|---------:|:-----------|----------------:|-------------:|
| face_present |    1188 |     0.00 |       2 | 1       |        1117 |    94.02 | 0          |              71 |         5.98 |
| crop_w       |    1188 |     0.00 |       7 | 384     |         600 |    50.51 | 320        |             312 |        26.26 |
| direction    |      23 |    98.06 |       5 | Forward |           7 |    30.43 | Left       |               7 |        30.43 |
| attentive    |      22 |    98.15 |       2 | 0.0     |          12 |    54.55 | 1.0        |              10 |        45.45 |
