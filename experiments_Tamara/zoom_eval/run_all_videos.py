"""
Run the whole pipeline on every Zoom recording and make one results table.

  python run_all_videos.py --videos data/videos --layouts experiments_Tamara/dataset/config/layouts_tamara.json \
      --model data_abt_Armaan/models/resnet50_gaze.onnx --out experiments_Tamara/results/zoom_runs

The tiles come from Tamara's corrected layouts (95 tiles; tiles whose person changes or whose camera is always off
are already omitted there), so --excluded (the older T9 crop list) is no longer needed.

Step 1 (slow, skipped if <video>_session.csv already exists): zoom_session.py, one student per tile
       (student_id S01.., tile name kept in tile_id so the result can be joined with the labels).
Step 2: the time rules (attention_time.py) -> <video>_decisions / _episodes / _summary.csv
Step 3: one table, all_videos_summary.csv, one row per video:
       tiles, tiles_used (= tiles unless --excluded is given),
       % of seconds with a face found, % attentive, episodes, median baseline offset.

Only CSV files are written; videos and crops are never copied.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TR = next((p / "data_abt_Armaan" / "time_rules" for p in [HERE, *HERE.parents]
           if (p / "data_abt_Armaan" / "time_rules").exists()), HERE)   # repo: data_abt_Armaan/time_rules
sys.path.insert(0, str(TR))
from attention_time import run_session, summarize  # noqa: E402

UNRELIABLE = {}   # online_003: crop window corrected in Tamara's layouts_tamara.json (12 Dec)


def dropped_tiles(excluded_csv, video, max_share=0.5, crops_per_tile=12):
    """Tiles where more than half of the labelled crops were excluded in the T9 tile check."""
    if not excluded_csv or not Path(excluded_csv).exists():
        return set()
    ex = pd.read_csv(excluded_csv)
    ex = ex[ex["video_name"].str.replace(r"\.mp4$", "", regex=True) == video]
    n = ex.groupby("tile_id").size()
    return set(n[n > max_share * crops_per_tile].index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--layouts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--excluded", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="video names (without .mp4)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for vp in sorted(Path(a.videos).glob("*.mp4")):
        v = vp.stem
        if a.only and v not in a.only:
            continue
        sess = out / f"{v}_session.csv"
        if not sess.exists():
            print(f"{v}: face + gaze per tile (slow) ...", flush=True)
            subprocess.run([sys.executable, str(TR / "zoom_session.py"), str(vp), "--layouts", a.layouts,
                            "--model", a.model, "--out", str(sess)], check=True)
        s = pd.read_csv(sess)
        drop = dropped_tiles(a.excluded, v)
        s_used = s[~s["tile_id"].isin(drop)]
        dec, eps = run_session(s_used)
        summ = summarize(dec, eps)
        dec.drop(columns="dt").to_csv(out / f"{v}_decisions.csv", index=False)
        eps.to_csv(out / f"{v}_episodes.csv", index=False)
        summ.to_csv(out / f"{v}_summary.csv", index=False)

        vis = dec[dec["status"] != "not_visible"]
        rows.append(dict(
            video=v,
            tiles=s["tile_id"].nunique(),
            tiles_used=s_used["tile_id"].nunique(),
            tiles_dropped=",".join(sorted(drop)),
            seconds=int(s["timestamp"].max() + 1),
            face_found_pct=round(100 * s_used["face_present"].mean(), 1),
            attentive_pct=round(100 * (vis["status"].isin(["attentive"])).mean(), 1) if len(vis) else None,
            forward_or_down_pct=round(100 * vis["direction"].isin(["forward", "down"]).mean(), 1) if len(vis) else None,
            students_with_episode=int(eps["student_id"].nunique()),
            episodes=len(eps),
            note=UNRELIABLE.get(v, ""),
        ))
        print(f"{v}: done", flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(out / "all_videos_summary.csv", index=False)
    print("\n" + t.to_string(index=False))


if __name__ == "__main__":
    main()
