"""
T15: compare the system's direction with Tamara's human labels on her Zoom recordings.

For every labelled crop (video, tile, second) it looks up the system's direction for the same tile
at the same second (nearest decision within --tol-s) and reports accuracy and a confusion table.

  python compare_labels.py --labels data/annotations/direction_labels.csv \
      --runs results/zoom_runs --excluded DECISIONS_excluded_crops.csv --out results/t15

Inputs
  --labels    Tamara's direction_labels.csv (video_name, tile_id, timestamp_seconds, head_direction, label_origin)
  --runs      folder with <video>_session.csv and <video>_decisions.csv (from run_all_videos.py)
  --excluded  optional excluded_crops.csv from the T9 tile check (video_name, tile_id, timestamp_seconds)
  --swap-lr   swap Left/Right in the human labels (use if the labels are from the viewer's point of view
              and the system's are from the student's, or the other way round). Run both ways once to check.
  --all       also use labels that are not human_review (default: human-reviewed labels only)

Directions are compared as: forward, down, left, right, up, away.  The system's direction is measured
against each student's own "straight ahead" (median of the first 60 visible seconds), so "Forward" in the
labels should mean "looking at the screen", not "looking into the camera".
"""
import argparse
from pathlib import Path

import pandas as pd

MAP = {"forward": "forward", "front": "forward", "screen": "forward", "down": "down", "left": "left",
       "right": "right", "up": "up", "away": "away", "back": "away", "turned_away": "away",
       "not_visible": "not_visible", "no_face": "not_visible", "camera_off": "not_visible"}
ORDER = ["forward", "down", "left", "right", "up", "away", "not_visible"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--excluded", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol-s", type=float, default=0.6)
    ap.add_argument("--swap-lr", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()

    lab = pd.read_csv(a.labels)
    lab["human"] = lab["head_direction"].astype(str).str.strip().str.lower().map(MAP)
    if not a.all and "label_origin" in lab:
        lab = lab[lab["label_origin"] == "human_review"]
    lab = lab[lab["human"].notna()].copy()
    if a.swap_lr:
        lab["human"] = lab["human"].replace({"left": "right", "right": "left"})
    lab["video"] = lab["video_name"].str.replace(r"\.mp4$", "", regex=True)

    if a.excluded and Path(a.excluded).exists():
        ex = pd.read_csv(a.excluded)
        ex["video"] = ex["video_name"].str.replace(r"\.mp4$", "", regex=True)
        key = ["video", "tile_id", "timestamp_seconds"]
        n0 = len(lab)
        lab = lab.merge(ex[key].assign(_x=1), on=key, how="left")
        lab = lab[lab["_x"].isna()].drop(columns="_x")
        print(f"excluded crops dropped: {n0 - len(lab)}")

    rows = []
    for v, g in lab.groupby("video"):
        sp, dp = Path(a.runs) / f"{v}_session.csv", Path(a.runs) / f"{v}_decisions.csv"
        if not (sp.exists() and dp.exists()):
            print(f"{v}: no run found, skipped ({len(g)} labels)")
            continue
        tiles = pd.read_csv(sp)[["student_id", "tile_id"]].drop_duplicates()
        dec = pd.read_csv(dp).merge(tiles, on="student_id")
        for r in g.itertuples():
            d = dec[dec["tile_id"] == r.tile_id]
            if d.empty:
                continue
            i = (d["timestamp"] - r.timestamp_seconds).abs().idxmin()
            if abs(d.at[i, "timestamp"] - r.timestamp_seconds) > a.tol_s:
                continue
            rows.append(dict(video=v, tile_id=r.tile_id, t=r.timestamp_seconds,
                             human=r.human, system=d.at[i, "direction"]))
    m = pd.DataFrame(rows)
    if m.empty:
        print("no labelled crops matched a decision — are the labels filled in?")
        return
    m["correct"] = (m["human"] == m["system"]).astype(int)
    m["att_human"] = m["human"].isin(["forward", "down"])
    m["att_system"] = m["system"].isin(["forward", "down"])

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(f"{out}_matched.csv", index=False)
    conf = pd.crosstab(m["human"], m["system"]).reindex(index=ORDER, columns=ORDER, fill_value=0)
    conf = conf.loc[(conf.sum(axis=1) > 0), (conf.sum(axis=0) > 0)]
    conf.to_csv(f"{out}_confusion.csv")
    per_dir = m.groupby("human")["correct"].agg(["count", "mean"]).rename(columns={"mean": "accuracy"})
    per_vid = m.groupby("video")["correct"].agg(["count", "mean"]).rename(columns={"mean": "accuracy"})
    att_acc = (m["att_human"] == m["att_system"]).mean()
    summary = pd.DataFrame([dict(labels_matched=len(m), direction_accuracy=round(m["correct"].mean(), 3),
                                 attentive_vs_not_accuracy=round(att_acc, 3), swap_lr=a.swap_lr)])
    summary.to_csv(f"{out}_scores.csv", index=False)
    per_dir.round(3).to_csv(f"{out}_per_direction.csv")
    per_vid.round(3).to_csv(f"{out}_per_video.csv")

    print(summary.to_string(index=False))
    print("\nper direction:\n" + per_dir.round(3).to_string())
    print("\nconfusion (rows = human, columns = system):\n" + conf.to_string())


if __name__ == "__main__":
    main()
