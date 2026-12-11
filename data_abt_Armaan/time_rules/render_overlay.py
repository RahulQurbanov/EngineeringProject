"""
Draw the time-rule decisions on the Zoom recording so you can check them by eye.

  python time_rules/render_overlay.py VIDEO --layouts layouts.json --decisions demo/online_005_decisions.csv --out check.mp4

Each tile gets a coloured border + label for the current second:
  green = attentive, amber = looking away (< 10 s so far), red = inattentive episode, grey = not visible.
The label shows the student, the direction and how long the current away-run has lasted.
The output video stays on your computer: it shows real people, never commit it.
"""
import argparse
import json
from pathlib import Path

import cv2
import pandas as pd

COLOURS = {"attentive": (60, 180, 60), "looking_away": (0, 170, 255), "inattentive": (40, 40, 220), "not_visible": (150, 150, 150)}


def tiles(lay):
    b, rows, cols, omit = lay["gallery_bounds"], lay["rows"], lay["cols"], set(lay.get("omit", []))
    rects = {}
    for r in range(rows):
        for c in range(cols):
            tag = f"r{r + 1}c{c + 1}"
            if tag not in omit:
                rects[tag] = [b[0] + (b[2] - b[0]) * c / cols, b[1] + (b[3] - b[1]) * r / rows,
                              b[0] + (b[2] - b[0]) * (c + 1) / cols, b[1] + (b[3] - b[1]) * (r + 1) / rows]
    rects.update(lay.get("extra_tiles", {}))
    return dict(sorted(rects.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--layouts", required=True)
    ap.add_argument("--layout-name", default=None)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rects = tiles(json.loads(Path(a.layouts).read_text())[a.layout_name or Path(a.video).name])
    sid = {f"S{i + 1:02d}": t for i, t in enumerate(rects)}          # same numbering as zoom_session.py
    dec = pd.read_csv(a.decisions).sort_values("timestamp")
    if "attentive_smoothed" not in dec:                              # decision.csv from decision_Rahul/run_demo.py
        dec["attentive_smoothed"] = dec["attentive"]
    # seconds the student has been away so far (for the label)
    dec["away_run"] = 0.0
    for s, g in dec.groupby("student_id"):
        run, last, vals = 0.0, None, []
        for t, att in zip(g.timestamp, g.attentive_smoothed):
            run = run + (t - last if last is not None else 0) if str(att) == "0" else 0.0
            last = t
            vals.append(run)
        dec.loc[g.index, "away_run"] = vals
    by_t = {t: g for t, g in dec.groupby("timestamp")}
    times = sorted(by_t)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n, k = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = n / fps
        while k + 1 < len(times) and times[k + 1] <= t + 1e-6:
            k += 1
        if times and times[k] <= t + 1e-6 and t - times[k] <= 2.0:      # no decision for this part of the video: draw nothing
            for r in by_t[times[k]].itertuples():
                if r.student_id not in sid:
                    continue
                x0, y0, x1, y1 = rects[sid[r.student_id]]
                p0, p1 = (int(x0 * W) + 3, int(y0 * H) + 3), (int(x1 * W) - 3, int(y1 * H) - 3)
                col = COLOURS.get(r.status, (255, 255, 255))
                cv2.rectangle(frame, p0, p1, col, 6)
                txt = f"{r.student_id} {r.direction}" + (f" {r.away_run:.0f}s" if r.away_run else "")
                (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (p0[0], p0[1]), (p0[0] + tw + 10, p0[1] + th + 12), col, -1)
                cv2.putText(frame, txt, (p0[0] + 5, p0[1] + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"t = {t:5.1f} s", (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        out.write(frame)
        n += 1
    cap.release()
    out.release()
    print("saved", a.out)


if __name__ == "__main__":
    main()
