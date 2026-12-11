# Tamara — Smart Classroom Online-Video Dataset

**Version:** 2026-12-04 | Python 3.11 | All seven user-provided Zoom recordings included.

This package carries out video inspection, per-tile extraction, quality checks, draft annotations, interactive head-direction labeling, CSV exports, quality summaries, and integration with Raphael's head-pose CSV. It does **not** invent true gaze targets or mental-attention labels. All automated labels are `Unknown` and `PENDING`; nine observed head orientations from one frame of `online_004` are `PROPOSED` and must be approved.

## 1. Open in Visual Studio Code

Open the folder `SMART_CLASSROOM_TAMARA_COMPLETE`, not its parent. In Terminal → New Terminal, check:

```powershell
py -V:3.11 --version
py -V:3.11 -m pip install -r requirements_tamara.txt
py -V:3.11 src\dataset_tamara.py inspect
py -V:3.11 src\dataset_tamara.py validate
```

The included sampling is **one frame every 10 seconds** (0.1 FPS) for manageable review. The seven full MP4s remain in `data/videos/`.

## 2. Check gallery coordinates

```powershell
py -V:3.11 src\dataset_tamara.py preview --video online_004.mp4 --seconds 2 55 110
```

Look at `data/previews/`. The `config/layouts_tamara.json` file defines tile rectangles for all seven videos. **Tile IDs are not biometric identities**: if Zoom rearranges participants, the same tile can show different people. Check preview and segment/correct changed layouts before labeling.

## 3. Start labeling one participant

```powershell
py -V:3.11 src\dataset_tamara.py review --video online_004.mp4 --participant r1c2
```

Click inside the OpenCV image window. Press **one key per image**:

| Key | Observable head direction |
| --- | --- |
| 1 or F | Forward |
| 2 or L | Left |
| 3 or R | Right |
| 4 or D | Down |
| 5 or A | Up |
| 6 or X | Unknown / ambiguous |
| S | Skip image without reviewing |
| Q | Save and quit |

**Forward** means head orientation approximately toward the camera, not proof of watching lecture slides. Left/right are the directions visible **in the displayed crop**, not necessarily the subject's own left/right. Down can reflect note-taking, not confirmed distraction. Choose Unknown when unclear.

After completing r1c2, label other tiles such as r1c1, r1c3, r1c4, r2c1 ... listed in `data/processed/crop_index.csv`. To review an already approved image again, add `--all`.

## 4. Extract more frames (optional)

The package includes 1,188 crops from 7 videos sampled at 0.1 FPS. Once the interface is working, you can increase the sampling frequency, but **do not overwrite human annotations**:

```powershell
py -V:3.11 src\dataset_tamara.py extract --video online_004.mp4 --fps 1
```

The script merges new crops and annotations without deleting existing reviewed labels. To process every video at 1 FPS (more images and processing time):

```powershell
py -V:3.11 src\dataset_tamara.py extract --fps 1
```

## 5. Generate dataset statistics

```powershell
py -V:3.11 src\dataset_tamara.py validate
py -V:3.11 src\dataset_tamara.py summary
```

Check `results/dataset_statistics.csv`, `results/per_video_statistics.csv`, `results/direction_distribution.csv`, and `results/direction_distribution.png`.

The plot counts **only human-reviewed** labels; `PENDING` and `PROPOSED` are not treated as verified.

## 6. Send participant clips to Raphael

This command exports one tile as a standalone MP4 at the original frame rate:

```powershell
py -V:3.11 src\dataset_tamara.py export-clip --video online_004.mp4 --participant r1c2
```

Output: `data/processed/participant_clips/online_004__r1c2.mp4`. Verify the person stays in that tile. Raphael should process this **single-person crop** rather than a full gallery if his script extracts only one face.

If Raphael gives a CSV generated from exactly that participant clip, join by timestamp:

```powershell
py -V:3.11 src\dataset_tamara.py import-pose --csv "C:\PATH\TO\raphael.csv" --video online_004.mp4 --participant r1c2
```

This produces `data/processed/online_004__r1c2_raphael_join.csv`. Check coordinate conventions and timestamp alignment. Alternatively, if Rahul/Armaan already supply a feature CSV containing `video_name`, `participant_id`, and `frame_number`, run:

```powershell
py -V:3.11 src\dataset_tamara.py merge --features "C:\PATH\TO\features.csv"
```

The program rejects unsafe multi-person joins that are missing `participant_id`.

## 7. Files and tasks

- `data/videos/` — all seven original submitted MP4s
- `config/layouts_tamara.json` — gallery crop configurations
- `data/previews/` — layout previews and a participant contact sheet
- `data/crops/` — 1,188 sampled tile images, at 0.1 FPS
- `data/processed/video_inventory.csv` — seven videos, FPS and resolution
- `data/processed/crop_index.csv` — 1,188 rows with quality signals
- `data/annotations/direction_labels.csv` — corresponding draft labels and review statuses
- `results/` — summary CSVs and graph
- `docs/DATA_COLLECTION_REPORT.md` — report-ready methods and limitations
- `docs/source_permissions_tamara.csv` — permission verification **not completed** by the code
- `src/dataset_tamara.py` — main CLI for all processing stages

## Privacy and research integrity

Uploaded Zoom recordings show identifiable adults. Keep the unredacted videos and face crops in a restricted local folder, verify the copyright/license and participant consent before any redistribution, and do not push them to public GitHub. The software does not establish whether subjects were interested or distracted; the report should use *observable head orientation* or *screen-facing proxy* only.

The included 9 PROPOSED labels were inferred from a **single still frame**, and are not confirmed ground truth. Review them. `Unknown`/`PENDING` does not count as a validated direction label.
