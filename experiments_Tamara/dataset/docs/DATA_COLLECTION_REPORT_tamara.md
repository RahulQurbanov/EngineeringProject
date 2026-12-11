# Data collection and preprocessing — report draft

## Objective and data sources
The data preparation component supports the Smart Classroom Attention Analyzer prototype by converting existing online video-conference recordings into participant-level visual observations and timestamped annotations. The provided corpus contains seven MP4 recordings, each lasting approximately 120 seconds (14 minutes of original footage in total). Video dimensions differ: four recordings are 1920×1080, two are 1280×720, and one is 1280×672 (see `data/processed/video_inventory.csv`).

The recordings depict adults in online meetings, not necessarily enrolled students in formal online classes. This limits generalizability to classroom engagement. The files were provided for processing; copyright/reuse permissions require independent confirmation.

## Preprocessing and participant extraction
OpenCV was used to sample frames and crop fixed rectangular video-conference gallery tiles. Separate configurations were prepared for each of the seven layouts. Each crop is indexed by `video_name`, `participant_id` (video-specific tile identifier), original `frame_number` and `timestamp_seconds`. The identifiers represent video tile positions, not person recognition. When Zoom changes tile order, manual segmentation or correction is required.

The initial dataset was extracted at 0.1 FPS (one frame every ten seconds) to provide a manageable review sample. OpenCV's Haar frontal-face detector was applied as a **quality screening signal only**. Blurriness was estimated from the variance of the Laplacian, and mean grayscale intensity was recorded for image brightness. No face detection result was treated as ground-truth identity, and a negative detection does not prove that no person is present.

## Current pilot results (2026-12-04)
- Source recordings: **7**
- Initial sampled participant-frame crops: **1,188**
- Unique source-video tile identifiers: **99** (not verified unique human participants)
- Crops with frontal-face detector response: **680**
- Crops flagged for quality/manual review: **586**
- Human-approved head-direction annotations: **0 at creation time**
- Provisional annotations on `online_004` at 0 seconds: **9**, requiring user confirmation

These are extraction/quality-control statistics, **not gaze-estimation accuracy or attention-recognition performance**. Some video tiles may be empty, obscured or show more than one person; inspect those before further use.

## Annotation protocol
The project switched from object-of-interest labels to six **observable head-direction categories**: Forward, Left, Right, Down, Up, Unknown. A reviewer labels one crop at a time. Unknown should be used when orientation cannot confidently be judged. Every annotation has `label_origin` and `review_status` to distinguish machine-generated placeholders, provisional proposals, and manually reviewed rows. When reporting direction counts or training a model, include only human-reviewed data with known directions (unless handling Unknown explicitly as an uncertainty class).

Looking away/down is **not a validated measurement of distraction, interest or learning**. It may reflect note-taking, thought or an off-screen display. Forward-facing head pose also does not establish gaze fixated on a presentation.

## Integration
The data integration tool accepts participant-level feature exports with matching `video_name`, `participant_id`, and original frame number. Raphael's single-face head-pose module can instead analyze a separate participant crop video; its timestamped output can be joined using nearest timestamps within a declared tolerance. Gaze features, if available, may be added after aligning angle conventions and timestamps. Unknown/unreviewed labels must not be used as if they were confirmed ground truth.

## Future evaluation
After manual annotation, compute direction-classification accuracy, per-class precision/recall/F1 and confusion matrices on **held-out source videos**. Because adjacent images from one recording are highly correlated, do not randomly split individual crops between training and testing. Screen-oriented duration should be labeled as a viewing-direction proxy and accompanied by unknown/unobserved time. Confirm source usage rights, keep face videos securely stored and restrict access to identifiable recordings.
