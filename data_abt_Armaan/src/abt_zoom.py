"""
abt_zoom: one row per Zoom tile crop (one student tile every 10 s) from our own online-meeting recordings.

Inputs (not in Git: real, named people):
  data/zoom/crop_index.csv, data/zoom/direction_labels.csv   Tamara's crop index and head-direction labels
  data/zoom/excluded_crops.csv                               tile check (Trello T9, docs DECISIONS.md)
  results/extracted/zoom_tile_features.csv                   python src/zoom_features.py (RetinaFace + L2CS, our pipeline)
Run:  python -m src.abt_zoom   ->  ABTs/abt_zoom.csv (+ columns, DQRs, abt_zoom_summary.md)

Also writes the gaze-model PRE-LABELS for Tamara's review (Trello T8):  ABTs/zoom_prelabels.csv
Pre-label rule = the time rules' direction step (time_rules/attention_time.py): angles relative to the tile's own
median gaze; > 20 deg sideways = left/right, > 15 deg up = up, > 15 deg down = down, no face = Unknown.
Left/right: yaw < 0 is called "Right" here; Tamara's reviewed labels use both conventions, so agree one (T15).
"""
import numpy as np
import pandas as pd

from . import config
from .abt import save_abt

Z = config.DATA / "zoom"
FEAT = config.RESULTS / "extracted" / "zoom_tile_features.csv"
KEYS = ["video_name", "tile_id", "frame_number"]


def prelabel(d, side=20.0, up=15.0, down=15.0, down_side=35.0):
    dy, dp = d.d_gaze_yaw, d.d_gaze_pitch
    lab = np.select([d.face_present != 1, (dp < -down) & (dy.abs() <= down_side), dp > up, dy.abs() > side],
                    ["Unknown", "Down", "Up", np.where(dy < 0, "Right", "Left")], "Forward")
    return pd.Series(lab, index=d.index)


def main():
    idx = pd.read_csv(Z / "crop_index.csv")
    lab = pd.read_csv(Z / "direction_labels.csv")
    exc = pd.read_csv(Z / "excluded_crops.csv")
    f = pd.read_csv(FEAT)
    d = idx.merge(f, on="crop_path", how="left").merge(
        lab[KEYS + ["head_direction", "label_origin", "review_status"]], on=KEYS, how="left")
    d = d.merge(exc[KEYS + ["exclusion_reason"]], on=KEYS, how="left")
    d["excluded"] = d.exclusion_reason.notna().astype(int)
    d["tile_uid"] = d.video_name.str.replace(".mp4", "", regex=False) + "/" + d.tile_id
    d["row_id"] = d.tile_uid + "/" + d.timestamp_seconds.astype(int).astype(str)
    ok = (d.face_present == 1) & (d.excluded == 0)
    for a in ("yaw", "pitch"):
        base = d[ok].groupby("tile_uid")[f"pred_gaze_{a}"].median()
        d[f"d_gaze_{a}"] = (d[f"pred_gaze_{a}"] - d.tile_uid.map(base)).round(3)
    d["pre_label"] = prelabel(d)
    rev = d.review_status.eq("REVIEWED")
    d["direction"] = d.head_direction.where(rev)                          # target only where a human reviewed it
    att = {"Forward": 1, "Down": 1, "Left": 0, "Right": 0, "Up": 0}
    d["attentive"] = d.direction.map(att)
    d["pre_attentive"] = d.pre_label.map(att)
    d = d.sort_values(["video_name", "tile_id", "timestamp_seconds"])

    roles = {"row_id": "id", "crop_path": "id", "video_name": "group", "tile_uid": "group", "tile_id": "id",
             "timestamp_seconds": "id", "face_present": "feature", "face_conf": "feature", "face_w_rel": "feature",
             "face_cx_rel": "feature", "face_cy_rel": "feature", "pred_gaze_yaw": "feature", "pred_gaze_pitch": "feature",
             "d_gaze_yaw": "feature", "d_gaze_pitch": "feature", "head_yaw": "feature", "head_pitch": "feature",
             "head_roll": "feature", "brightness_gray": "feature", "blur_score": "feature", "crop_w": "feature",
             "direction": "target", "attentive": "target", "pre_label": "reference", "pre_attentive": "reference",
             "review_status": "reference", "excluded": "reference", "exclusion_reason": "reference",
             "face_detected": "reference"}
    n_rev = int(rev.sum())
    both = d[rev & d.attentive.notna() & d.pre_attentive.notna()]
    agree = (both.attentive == both.pre_attentive).mean() if len(both) else np.nan
    md = ["# abt_zoom", ""]
    notes = [f"{len(d):,} tile crops from 7 recordings, {d.tile_uid.nunique()} tiles, one crop per tile every 10 s; "
             f"{int(d.excluded.sum())} excluded by the tile check (use `excluded == 0`).",
             f"Face found by our pipeline in {d.face_present.mean():.1%} of crops (Tamara's Haar screen: {d.face_detected.mean():.1%}).",
             f"Human-reviewed direction labels so far: {n_rev}; pre-labels for all crops in zoom_prelabels.csv (T8). "
             f"Attentive/inattentive agreement of pre-label and review on {len(both)} crops: {agree:.0%}.",
             "Split by `video_name` (never at random: the 12 crops of one tile are one person).",
             "Left/right: the reviewed labels use both conventions; only attentive (forward/down) vs not is reliable so far."]
    save_abt("abt_zoom", d, roles, notes, md)
    (config.ABT_DIR / "abt_zoom_summary.md").write_text("\n".join(md))
    pre = d[["video_name", "tile_id", "frame_number", "timestamp_seconds", "crop_path", "excluded", "face_present",
             "d_gaze_yaw", "d_gaze_pitch", "pre_label", "head_direction", "review_status"]]
    pre.to_csv(config.ABT_DIR / "zoom_prelabels.csv", index=False)
    print("\n".join(notes))
    print(d[d.excluded == 0].pre_label.value_counts().to_string())


if __name__ == "__main__":
    main()
