"""
Gaze check (task T4): do the ABT model (resnet50_gaze.onnx) and Raphael's live L2CS give the same yaw/pitch?

    python decision_Rahul/gaze_correction/gaze_check.py --abt abt_model.csv --live live_l2cs.csv [--out docs/gaze_check_generated.md]

Both CSVs: one row per frame, columns  timestamp (s from the start of the recording)  and  pred_gaze_yaw, pred_gaze_pitch
(or yaw, pitch), degrees expected. If both have a `frame` column the rows are matched on it, else on the nearest timestamp (0.5 s).
Recording protocol (30 s, look to YOUR OWN left/right): centre 0-6 s, left 6-12, right 12-18, up 18-24, down 24-30.
"""
import argparse
import numpy as np
import pandas as pd

SCHEDULE = [("centre", 0, 6), ("left", 6, 12), ("right", 12, 18), ("up", 18, 24), ("down", 24, 30)]


def _cols(d, tag):
    for y, p in [("pred_gaze_yaw", "pred_gaze_pitch"), ("yaw", "pitch")]:
        if y in d.columns and p in d.columns:
            return d.rename(columns={y: f"yaw_{tag}", p: f"pitch_{tag}"})
    raise ValueError(f"{tag}: need columns pred_gaze_yaw/pred_gaze_pitch or yaw/pitch, found {list(d.columns)}")


def match(a, b):
    a, b = _cols(a, "a"), _cols(b, "b")
    if "frame" in a.columns and "frame" in b.columns:
        m = a.merge(b, on="frame", suffixes=("", "_b"))
        m["t"] = m["timestamp"] if "timestamp" in m else m["frame"]
    else:
        m = pd.merge_asof(a.sort_values("timestamp"), b.sort_values("timestamp"), on="timestamp", direction="nearest",
                          tolerance=0.5, suffixes=("", "_b")).dropna(subset=["yaw_b"])
        m["t"] = m["timestamp"]
    return m.dropna(subset=["yaw_a", "pitch_a", "yaw_b", "pitch_b"]).reset_index(drop=True)


def analyse(m):
    out = {}
    for ax in ("yaw", "pitch"):
        a, b = m[f"{ax}_a"].values, m[f"{ax}_b"].values
        k, c = np.polyfit(a, b, 1) if np.std(a) > 0 else (np.nan, np.nan)
        out[ax] = dict(r=float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan"),
                       slope=float(k), offset=float(c), range_a=float(np.ptp(a)), range_b=float(np.ptp(b)))
    out["cross_yaw_a_pitch_b"] = float(np.corrcoef(m.yaw_a, m.pitch_b)[0, 1])
    out["cross_pitch_a_yaw_b"] = float(np.corrcoef(m.pitch_a, m.yaw_b)[0, 1])
    return out


def verdict(res):
    """Plain-language findings. 'a' = ABT model, 'b' = live L2CS."""
    issues = []
    for ax in ("yaw", "pitch"):
        r, k, c = res[ax]["r"], res[ax]["slope"], res[ax]["offset"]
        unit = (0.010 < abs(k) < 0.030) or (40 < abs(k) < 80) or (res[ax]["range_b"] < 2 and res[ax]["range_a"] > 10)
        if unit:
            issues.append(f"{ax}: UNITS differ (slope {k:.3f}: radians vs degrees?)")
        elif k < -0.5 and abs(r) > 0.7:
            issues.append(f"{ax}: SIGN is flipped (slope {k:.2f}, r {r:.2f}) - mirrored image or opposite convention")
        elif r < 0.7:
            issues.append(f"{ax}: models DISAGREE (r {r:.2f}) - check face crop / detector / preprocessing")
        else:
            if not 0.8 <= k <= 1.2:
                issues.append(f"{ax}: SCALE differs (slope {k:.2f})")
            if abs(c) > 5:
                issues.append(f"{ax}: OFFSET of {c:.1f} degrees")
    if res["cross_yaw_a_pitch_b"] > max(res["yaw"]["r"], 0) and res["cross_pitch_a_yaw_b"] > max(res["pitch"]["r"], 0):
        issues.append("axes look SWAPPED (yaw of one model matches pitch of the other)")
    return issues


def by_direction(m, schedule=SCHEDULE):
    rows = []
    t0 = m.t.min()
    for name, s, e in schedule:
        x = m[(m.t - t0 >= s) & (m.t - t0 < e)]
        if len(x):
            rows.append(dict(direction=name, n=len(x), abt_yaw=x.yaw_a.mean(), abt_pitch=x.pitch_a.mean(),
                             live_yaw=x.yaw_b.mean(), live_pitch=x.pitch_b.mean()))
    return pd.DataFrame(rows).round(1)


def sign_convention(tab):
    """Which sign does each model give for 'my left' and 'up'? (answers: same sign?)"""
    g = tab.set_index("direction")
    if not {"left", "right", "up", "down"} <= set(g.index):
        return {}
    f = lambda col, hi, lo: "positive" if g.loc[hi, col] - g.loc[lo, col] > 0 else "negative"
    return {"ABT model: looking LEFT gives yaw": f("abt_yaw", "left", "right"), "live L2CS: looking LEFT gives yaw": f("live_yaw", "left", "right"),
            "ABT model: looking UP gives pitch": f("abt_pitch", "up", "down"), "live L2CS: looking UP gives pitch": f("live_pitch", "up", "down")}


def report(abt_path, live_path, out=None):
    m = match(pd.read_csv(abt_path), pd.read_csv(live_path))
    res = analyse(m); iss = verdict(res); tab = by_direction(m); sc = sign_convention(tab)
    L = ["# Gaze check (generated)", "", f"{len(m)} matched frames.", "", "## Mean angle per direction (degrees)", "",
         tab.to_markdown(index=False) if len(tab) else "(schedule did not match the timestamps)", "", "## Agreement ABT model vs live L2CS", "",
         "| axis | correlation | slope (live = k * abt + c) | offset c (deg) |", "|---|---|---|---|"]
    for ax in ("yaw", "pitch"):
        L.append(f"| {ax} | {res[ax]['r']:.2f} | {res[ax]['slope']:.2f} | {res[ax]['offset']:.1f} |")
    if sc:
        L += ["", "## Sign convention", ""] + [f"- {k}: **{v}**" for k, v in sc.items()]
    L += ["", "## Verdict", ""]
    if iss:
        L += [f"- {i}" for i in iss] + ["", "**Decision: use ONE model everywhere.** Use the ABT model (`resnet50_gaze.onnx`): the decision rule, "
                                         "the thresholds and the gaze correction were all trained on its output."]
    else:
        L += ["- Same sign, same units, no relevant offset or scale difference.", "",
              "**Decision: the two models can be mixed.** (Gaze correction stays off unless the guard in `attention_decider.py` is satisfied.)"]
    text = "\n".join(L)
    if out:
        open(out, "w").write(text + "\n")
    return text, res, iss


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--abt", required=True); ap.add_argument("--live", required=True)
    ap.add_argument("--out", default=None); a = ap.parse_args()
    print(report(a.abt, a.live, a.out)[0])
