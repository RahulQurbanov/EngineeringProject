"""
Time rules of the attention decision - the ONE implementation used by the whole project
(live_zoom.py, zoom_session.py, Rahul's AttentionDecider and dashboard, Tamara's experiments).
These are the final rules evaluated in E5 (configuration C); they replaced the earlier 5 s-smoothing version.

Per student and per sample (about 1 per second):
  1. direction  - gaze yaw/pitch (raw angles by default; optional personal baseline = median of the first
                  `baseline_s` visible seconds, for a camera placed to the side): forward, down, left, right, up,
                  away; no face = not_visible
  2. attentive  - forward and down count as attentive (down = notebook / writing); left, right, up and away do not;
                  not_visible (camera off, empty tile, face out of view) is neither and is reported separately
  3. episodes   - decided on the direction of each second: an inattention episode starts after `on_s` seconds of
                  continuous inattention and ends after `off_s` seconds of attention again (hysteresis), so one
                  glance back does not end it. A lost face or a gap longer than `max_gap_s` closes an open episode
                  at the last visible second and resets the timers
  4. status     - attentive (green), looking_away (amber, inattentive for less than on_s), inattentive (red,
                  episode running), not_visible (grey), calibrating (only while a baseline is being learned)
  5. summary    - per student: visible time, % attentive (majority of the last `smooth_s` seconds), number of
                  episodes, longest episode, time not visible
Angle convention (checked on MPIIFaceGaze with resnet50_gaze.onnx): pitch < 0 = looking DOWN, pitch > 0 = up.
If another gaze model is used, check its sign first or pass `pitch_sign=-1` / `yaw_sign=-1`.
Durations use the real timestamps, not row counts.
Usage, live:      tr = AttentionTracker(); out = tr.update(row)            # row = dict from the session CSV
Usage, offline:   decisions, episodes = run_session(df); summary = summarize(decisions, episodes)
                  python attention_time.py session.csv [--out-prefix results/run1]
"""
from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

ATTENTIVE_DIRECTIONS = {"forward", "down"}
INATTENTIVE_DIRECTIONS = {"left", "right", "up", "away"}


@dataclass
class TimeRules:
    side_deg: float = 20.0        # |yaw - baseline| above this = looking to the side (gaze error is ~7-10 deg)
    up_deg: float = 15.0          # pitch above baseline by more than this = looking up
    down_deg: float = 15.0        # pitch below baseline by more than this = looking down (notebook)
    down_side_deg: float = 35.0   # while looking down, sideways is allowed up to this (writing beside the laptop)
    away_deg: float = 60.0        # |yaw - baseline| above this = turned away
    baseline_s: float = 0.0       # 0 = raw angles (camera on top of the screen); e.g. 60 = straight-ahead learned from the first 60 visible s (side camera)
    smooth_s: float = 5.0         # majority window, used only for % attentive in the summary
    on_s: float = 10.0            # continuous inattention needed to start an episode (DIPSER: see README)
    off_s: float = 5.0            # continuous attention needed to end an episode
    max_gap_s: float = 3.0        # a gap longer than this between two samples counts only this much
    yaw_sign: float = 1.0
    pitch_sign: float = 1.0       # -1 if the gaze model reports looking down as positive pitch


@dataclass
class _State:
    base: list = field(default_factory=list)       # (yaw, pitch) samples for the baseline
    base_time: float = 0.0
    ready: bool = False
    previous_valid: bool = False
    window: deque = field(default_factory=deque)   # (t, attentive) of the last smooth_s seconds
    last_t: float | None = None
    run_value: bool | None = None                  # smoothed attentive value of the current run
    run_start: float | None = None
    in_episode: bool = False
    episode_start: float | None = None


def _num(x):
    try:
        v = float(x)
        return None if not math.isfinite(v) else v
    except (TypeError, ValueError):
        return None


class AttentionTracker:
    """Keeps one state per student. `update(row)` returns the decision for that row."""

    def __init__(self, rules: TimeRules | None = None):
        self.r = rules or TimeRules()
        self.s: dict[str, _State] = {}
        self.episodes: list[dict] = []             # finished episodes

    # -------------------------------------------------------------- direction of one sample
    def direction(self, st: _State, yaw, pitch, face_present, person_present=None):
        r = self.r
        if not face_present or yaw is None or pitch is None:
            # no face (camera off, empty tile, face out of view): not visible, never inattentive
            return "not_visible"
        pitch = pitch * r.pitch_sign
        if len(st.base) < 3:                       # not enough baseline yet: use the raw angles
            by, bp = 0.0, 0.0
        else:
            arr = np.array(st.base)
            by, bp = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
        dy, dp = (yaw - by) * r.yaw_sign, pitch - bp
        if abs(dy) > r.away_deg:
            return "away"
        if dp < -r.down_deg and abs(dy) <= r.down_side_deg:
            return "down"
        if dp > r.up_deg:
            return "up"
        if abs(dy) > r.side_deg:
            return "left" if dy > 0 else "right"   # left/right naming depends on the model's yaw sign
        return "forward"

    # -------------------------------------------------------------- one row
    def update(self, row: dict) -> dict:
        r = self.r
        sid = str(row["student_id"])
        st = self.s.setdefault(sid, _State())
        t = float(row["timestamp"])
        yaw, pitch = _num(row.get("pred_gaze_yaw")), _num(row.get("pred_gaze_pitch"))
        face = int(_num(row.get("face_present")) or 0) == 1
        person = row.get("person_present")
        person = None if person in (None, "") or _num(person) is None else bool(int(_num(person)))
        gap = 0.0 if st.last_t is None else t - st.last_t
        if gap < 0:
            raise ValueError("timestamps must be monotonic per student")
        valid = face and yaw is not None and pitch is not None
        dt = gap if gap <= r.max_gap_s else 0.0
        if not valid or gap > r.max_gap_s:
            if st.in_episode:
                end = st.last_t
                self.episodes.append(dict(student_id=sid, start=st.episode_start, end=end,
                                          duration_s=round(end-st.episode_start, 3)))
            st.in_episode, st.episode_start = False, None
            st.run_value, st.run_start = None, None
            st.window.clear()
        if not st.ready and r.baseline_s > 0:
            if valid:
                st.base.append((yaw, pitch*r.pitch_sign))
                if st.previous_valid:
                    st.base_time += dt
                st.ready = st.base_time >= r.baseline_s and len(st.base) >= 3
            st.last_t, st.previous_valid = t, valid
            return dict(timestamp=t, student_id=sid, direction="calibrating" if valid else "not_visible",
                        attentive_raw="", attentive_smoothed="", in_episode=0,
                        status="calibrating" if valid else "not_visible", dt=dt, away_s=0.0)
        st.ready = True
        st.previous_valid = valid
        d = self.direction(st, yaw, pitch, face, person)

        raw = d in ATTENTIVE_DIRECTIONS if valid else None
        # smoothing: majority of the visible samples in the last smooth_s seconds
        if raw is not None:
            st.window.append((t, raw))
        while st.window and st.window[0][0] < t - r.smooth_s + 1e-9:
            st.window.popleft()
        if raw is not None and st.window:              # a sample that is not visible is reported as such
            votes = [a for _, a in st.window]
            smoothed = sum(votes) * 2 >= len(votes)          # ties count as attentive (benefit of the doubt)
        else:
            smoothed = None

        # episode state machine on the direction of each second
        if raw is not None:
            if st.run_value is None or raw != st.run_value:
                st.run_value, st.run_start = raw, t
            run_len = t - st.run_start
            if not st.in_episode and raw is False and run_len >= r.on_s:
                st.in_episode, st.episode_start = True, st.run_start
            elif st.in_episode and raw is True and run_len >= r.off_s:
                self.episodes.append(dict(student_id=sid, start=st.episode_start, end=st.run_start,
                                          duration_s=round(st.run_start - st.episode_start, 3)))
                st.in_episode, st.episode_start = False, None
        st.last_t = t

        if smoothed is None:
            status = "not_visible"
        elif st.in_episode:
            status = "inattentive"                    # red: in an episode
        elif raw is False:
            status = "looking_away"                   # amber: away, but shorter than on_s so far
        else:
            status = "attentive"                      # green
        return dict(timestamp=t, student_id=sid, direction=d,
                    attentive_raw="" if raw is None else int(raw),
                    attentive_smoothed="" if smoothed is None else int(smoothed),
                    in_episode=int(st.in_episode), status=status, dt=dt, away_s=round(t-st.run_start, 3) if raw is False else 0.0)

    def close(self, end_time: float | None = None):
        """Close episodes still open at the end of the session."""
        for sid, st in self.s.items():
            if st.in_episode:
                end = st.last_t if end_time is None else end_time
                self.episodes.append(dict(student_id=sid, start=st.episode_start, end=end,
                                          duration_s=round(end - st.episode_start, 3)))
                st.in_episode = False
        return self.episodes


def run_session(df: pd.DataFrame, rules: TimeRules | None = None):
    """Offline: apply the tracker to a session table. Returns (decisions, episodes)."""
    tr = AttentionTracker(rules)
    rows = [tr.update(rw) for rw in df.sort_values(["timestamp"]).to_dict("records")]
    eps = pd.DataFrame(tr.close(), columns=["student_id", "start", "end", "duration_s"])
    return pd.DataFrame(rows), eps


def summarize(decisions: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    """Per student: what the professor sees after class."""
    out = []
    for sid, g in decisions.groupby("student_id"):
        vis = g[~g.status.isin(["not_visible", "calibrating"])]
        e = episodes[episodes.student_id == sid]
        out.append(dict(
            student_id=sid,
            visible_s=round(vis.dt.sum(), 1),
            not_visible_s=round(g[g.status == "not_visible"].dt.sum(), 1),
            attentive_pct=round(100 * vis[vis.attentive_smoothed == 1].dt.sum() / vis.dt.sum(), 1) if vis.dt.sum() else float("nan"),
            calibration_s=round(g[g.status == "calibrating"].dt.sum(), 1),
            n_episodes=len(e),
            longest_episode_s=round(e.duration_s.max(), 1) if len(e) else 0.0,
            episode_time_s=round(e.duration_s.sum(), 1),
            episode_times="; ".join(f"{a:.0f}-{b:.0f}s" for a, b in zip(e.start, e.end))))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session_csv")
    ap.add_argument("--out-prefix", default=None)
    for k, v in asdict(TimeRules()).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v)
    a = ap.parse_args()
    rules = TimeRules(**{k: getattr(a, k) for k in asdict(TimeRules())})
    dec, eps = run_session(pd.read_csv(a.session_csv), rules)
    summ = summarize(dec, eps)
    print(summ.to_string(index=False))
    if a.out_prefix:
        dec.drop(columns="dt").to_csv(a.out_prefix + "_decisions.csv", index=False)
        eps.to_csv(a.out_prefix + "_episodes.csv", index=False)
        summ.to_csv(a.out_prefix + "_summary.csv", index=False)


if __name__ == "__main__":
    main()
