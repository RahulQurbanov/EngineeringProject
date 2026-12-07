"""Scripted-session test of the time rules (python -m pytest test_attention_time.py, or python test_attention_time.py)."""
import numpy as np
import pandas as pd
from attention_time import run_session, summarize, TimeRules

# script: (seconds, yaw, pitch, face_present)
SCRIPT = [(60, 0, 0, 1),        # calibrate straight ahead
          (30, 5, -30, 1),      # writing in the notebook   -> attentive
          (5, 35, 0, 1),        # short glance left          -> NOT an episode
          (20, 0, 0, 1),
          (25, -35, 0, 1),      # looking right for 25 s     -> episode
          (20, 0, 0, 1),
          (20, 0, 30, 1),       # looking up for 20 s        -> episode
          (20, 0, 0, 1),
          (10, 0, 0, 0),        # camera off                 -> not visible, not inattentive
          (20, 0, 0, 1)]


def make(seed=0, step=1.0):
    rng = np.random.default_rng(seed); rows, t = [], 0.0
    for dur, y, p, f in SCRIPT:
        end = t + dur
        while t < end - 1e-9:
            rows.append(dict(timestamp=round(t, 3), student_id="S01", face_present=f,
                             pred_gaze_yaw=y + rng.normal(0, 6) if f else "", pred_gaze_pitch=p + rng.normal(0, 6) if f else ""))
            t += step
    return pd.DataFrame(rows)


def test_script():
    for step in (1.0, 1.3):                                  # also at the real capture rate (~1.3 s)
        dec, eps = run_session(make(step=step))
        s = summarize(dec, eps).iloc[0]
        assert s.n_episodes == 2, (step, eps)
        starts = sorted(eps.start)
        assert 115 <= starts[0] <= 123 and 160 <= starts[1] <= 168, starts   # right at 115 s, up at 160 s (+ smoothing delay)
        assert 9 <= s.not_visible_s <= 12, s.not_visible_s
        down = dec[(dec.timestamp >= 62) & (dec.timestamp < 88)]
        assert (down.direction == "down").mean() > 0.8 and (down.status == "attentive").all()


if __name__ == "__main__":
    test_script()
    dec, eps = run_session(make())
    print(eps); print(summarize(dec, eps).T)
    print("ok")
