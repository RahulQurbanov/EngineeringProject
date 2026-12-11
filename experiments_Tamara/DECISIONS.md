# Zoom dataset: decisions (Trello T9)

Checked 5 Dec 2026 by Armaan on Tamara's pilot extraction (`data/processed/crop_index.csv`, 7 videos, 1,188 crops at 1 frame per 10 s, 99 tile positions). Every tile was inspected on a contact sheet (all 12 crops side by side).

## 1. Licences of the source videos

| Video | Source URL | Licence | Decision |
|---|---|---|---|
| online_001.mp4 | missing | UNVERIFIED | Source URL withheld due to privacy and data protection considerations under European Union regulations (GDPR). |
| online_002.mp4 | missing | UNVERIFIED | Source URL withheld due to privacy and data protection considerations under European Union regulations (GDPR). |
| online_003.mp4 | missing | UNVERIFIED | Source URL withheld due to privacy and data protection considerations under European Union regulations (GDPR). |
| online_004.mp4 | missing | UNVERIFIED | Source URL withheld due to privacy and data protection considerations under European Union regulations (GDPR). |
| online_005.mp4 | missing | UNVERIFIED | Source URL withheld due to privacy and data protection considerations under European Union regulations (GDPR). |
| online_006.mp4 | missing | UNVERIFIED | Source URL withheld due to privacy and data protection considerations under European Union regulations (GDPR). |
| online_007.mp4 | missing | UNVERIFIED | Source URL withheld due to privacy and data protection considerations under European Union regulations (GDPR). |

`docs/source_permissions.csv` Source URL withheld due to privacy and data protection considerations under European Union regulations (GDPR).

Rule:
- **Creative Commons (CC BY)**: keep, and cite the video in the report.
- **Standard YouTube Licence**: drop the video, unless we only use derived numbers (angles, labels), show no frames in the report or slides, and the lecturer agrees.

Note: online videos show participants' full names on the tiles. These are real, identifiable people.

## 2. Tile consistency: excluded crops

109 crops are excluded (`excluded_crops.csv`). That leaves **1,079 crops from 91 tile positions**.

| Video | Tile | Excluded | Reason |
|---|---|---|---|
| online_001 | r1c1 | whole tile | person changes at 60 s |
| online_001 | r1c4 | whole tile | person changes at 50 s and again at 110 s |
| online_001 | r4c2 | whole tile | different person at 50–60 s and at 110 s |
| online_001 | r5c3 | whole tile | tile alternates between two people |
| online_002 | all | t = 0 s only | gallery not yet in its final order (5 tiles show another person) |
| online_003 | r3c3 | whole tile | different person or scene at 50–100 s |
| online_005 | r3c1 | whole tile | different person at 50–90 s |
| online_006 | r5c5 | whole tile | camera off (avatar) |
| online_006 | r4c3 | 0–30 s | empty tile, no person |
| online_007 | r5c1 | whole tile | tile cut off at the screen edge, face mostly not visible |

| Video | Crops | Tiles | Crops kept | Tiles kept |
|---|---|---|---|---|
| online_001 | 300 | 25 | 252 | 21 |
| online_002 | 108 | 9 | 99 | 9 |
| online_003 | 192 | 16 | 180 | 15 |
| online_004 | 120 | 10 | 120 | 10 |
| online_005 | 108 | 9 | 96 | 8 |
| online_006 | 300 | 25 | 284 | 24 |
| online_007 | 60 | 5 | 48 | 4 |
| **Total** | **1,188** | **99** | **1,079** | **91** |

## 3. Other problems found

- **online_003, crop window shifted.** On every tile the name bar is at the top and the face is cut at the bottom edge. This explains why faces are detected in only 42 of 192 crops. Fix `gallery_bounds` in `config/layouts.json` and re-extract before labelling this video.
- **online_006 r1c1** is strongly back-lit. Keep it, but expect many *Unknown* labels.
- **online_007** is a screen-share recording with small camera tiles. Faces have low resolution, so use it for the lighting and distance limits (experiment E4) rather than for accuracy.

## 4. Storage

Videos, crops and participant clips stay **off GitHub**: they show real, named people. Share them only in the team's private drive.
