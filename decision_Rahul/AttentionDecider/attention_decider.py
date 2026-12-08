"""
Decision layer (Rahul).  Turns the session CSV of capture/ into decisions, episodes and a per-student summary.
Contract: docs/INTERFACES.md

    dec = AttentionDecider()                         # loads decision_Rahul/models/*.joblib (only needed for gaze correction)
    dec.calibrate(calibration_df)                    # optional (zones); columns: student_id, zone, pred_gaze_yaw, pred_gaze_pitch
    row_out = dec.decide(row)                        # live: one session row -> dict (state, zone, attentive, direction, status, ...)
    decisions, episodes, summary = dec.process_session(session_df, calibration_df)    # offline / replay

Two independent parts per row:
  ZONE       where the student looks (slides, teacher, notebook, phone, other) = nearest calibration direction of THIS
             student, switched only after `min_zone_switch_s` (no flicker). No calibration -> "unknown".
  ATTENTION  attention_time.AttentionTracker (Armaan's time rules): direction relative to the student's own straight-ahead
             (forward / down / left / right / up / away / not_visible), forward and down = attentive, majority over 5 s,
             episode after 10 s of continuous inattention (ends after 5 s of attention), camera off = not_visible (never inattentive).
             This REPLACES the old symmetric threshold rule, which counted looking down (notebook) as inattentive.

face_present = 0 -> state "face_lost", zone "unknown". Without the optional column `person_present` this is "not_visible"
(attentive empty, not counted). With person_present = 1 the student is still in the picture but turned away -> direction "away".
Gaze correction is OFF by default; when on it is applied identically to calibration and session data, inside its trained range only.
"""
import os
import numpy as np
import pandas as pd
import joblib

from attention_time import AttentionTracker, TimeRules, summarize as _summarize

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")   # decision_Rahul/models
ZONES = ["slides", "teacher", "notebook", "phone", "other"]
FACE_COLS = ["face_w_rel", "face_cx_rel", "face_cy_rel"]
DECISION_COLS = ["timestamp", "student_id", "state", "zone", "attentive", "direction", "status", "in_episode"]
EPISODE_COLS = ["student_id", "start", "end", "duration_s"]


class _Zone:
    def __init__(self):
        self.centers = {}; self.cur = None; self.cand = None; self.cand_since = None; self.correct = False


class AttentionDecider:
    def __init__(self, models_dir=MODELS, correct_gaze=False, min_zone_switch_s=2.5, rules=None):
        self.tracker = AttentionTracker(rules or TimeRules())
        self.min_zone_switch_s = float(min_zone_switch_s)
        self.use_correction = bool(correct_gaze); self.corr = None
        if correct_gaze:
            self.corr = joblib.load(os.path.join(models_dir, "gaze_correction.joblib"))
        self.zones = {}

    def _z(self, sid):
        return self.zones.setdefault(str(sid), _Zone())

    # ---------------- gaze correction (optional, guarded) ----------------
    def _correct(self, yaw, pitch, face):
        r = self.corr["valid_range"]
        if not (r["yaw"][0] <= yaw <= r["yaw"][1] and r["pitch"][0] <= pitch <= r["pitch"][1]):
            return yaw, pitch                               # outside the range the correction was trained on: do not trust it
        x = pd.DataFrame([dict(pred_gaze_yaw=yaw, pred_gaze_pitch=pitch, **face)])[self.corr["features"]].values
        dy, dp = self.corr["model"].predict(x)[0]
        return yaw + dy, pitch + dp

    def correct_gaze(self, yaw, pitch, face):
        """Public name used in the task list: the corrected (yaw, pitch). Unchanged when the correction is off or outside its trained range."""
        if not self.use_correction or self.corr is None:
            return yaw, pitch
        return self._correct(yaw, pitch, face)

    # ---------------- zone calibration ----------------
    def calibrate(self, calib):
        calib = pd.DataFrame(calib)
        bad = sorted(set(calib.zone) - set(ZONES))
        if bad:
            raise ValueError(f"unknown zone(s) {bad}; zones must be exactly {ZONES}")
        for sid, g in calib.groupby("student_id"):
            z = self._z(sid)
            has_face = all(c in g.columns for c in FACE_COLS) and g[FACE_COLS].notna().all().all()
            z.correct = bool(self.use_correction and has_face)
            if self.use_correction and not has_face:
                print(f"[decider] student {sid}: calibration has no face columns -> gaze correction off for this student")
            for zone, gz in g.groupby("zone"):
                pts = []
                for _, r in gz.iterrows():
                    if pd.isna(r.pred_gaze_yaw) or pd.isna(r.pred_gaze_pitch):
                        continue
                    y, p = r.pred_gaze_yaw, r.pred_gaze_pitch
                    if z.correct:
                        y, p = self._correct(y, p, {c: r[c] for c in FACE_COLS})
                    pts.append((y, p))
                if pts:
                    z.centers[zone] = tuple(np.median(np.asarray(pts, float), axis=0))

    # ---------------- one row ----------------
    def decide(self, row):
        sid = str(row["student_id"]); ts = float(row["timestamp"]); z = self._z(sid)
        yaw, pitch = row.get("pred_gaze_yaw"), row.get("pred_gaze_pitch")
        present = int(row.get("face_present", 1) or 0) == 1 and pd.notna(yaw) and pd.notna(pitch)
        row = dict(row)
        if present:
            yaw, pitch = float(yaw), float(pitch)
            if z.correct:
                face = {c: row.get(c) for c in FACE_COLS}
                if all(pd.notna(v) for v in face.values()):
                    yaw, pitch = self._correct(yaw, pitch, face)
            row["pred_gaze_yaw"], row["pred_gaze_pitch"] = yaw, pitch

        # ZONE (debounced nearest calibration direction)
        zone = "unknown"
        if not present:
            z.cand = None; z.cand_since = None              # a lost face cancels a pending switch
        elif z.centers:
            raw = min(z.centers, key=lambda k: np.hypot(yaw - z.centers[k][0], pitch - z.centers[k][1]))
            if z.cur is None:
                z.cur = raw
            elif raw == z.cur:
                z.cand = None; z.cand_since = None
            elif raw != z.cand:
                z.cand, z.cand_since = raw, ts
            elif ts - z.cand_since >= self.min_zone_switch_s:
                z.cur = raw; z.cand = None; z.cand_since = None
            zone = z.cur

        # ATTENTION (Armaan's time rules)
        a = self.tracker.update(row)
        att = np.nan if a["attentive_smoothed"] == "" else float(a["attentive_smoothed"])
        return dict(timestamp=ts, student_id=sid, state="visible" if present else "face_lost", zone=zone, attentive=att,
                    direction=a["direction"], status=a["status"], in_episode=a["in_episode"],
                    attentive_raw=a["attentive_raw"], attentive_smoothed=a["attentive_smoothed"], dt=a["dt"])

    def close(self):
        """End of session: close episodes that are still open. Returns the episodes table."""
        return pd.DataFrame(self.tracker.close(), columns=EPISODE_COLS)

    def process_session(self, session, calib=None):
        """Whole session table -> (decisions, episodes, summary). Decisions have DECISION_COLS plus dt and the raw/smoothed columns."""
        if calib is not None:
            self.calibrate(calib)
        session = pd.DataFrame(session).sort_values("timestamp")
        dec = pd.DataFrame([self.decide(r) for r in session.to_dict("records")])
        eps = self.close()
        return dec, eps, _summarize(dec, eps)


def read_session(path):
    d = pd.read_csv(path)
    need = ["timestamp", "student_id", "face_present", "pred_gaze_yaw", "pred_gaze_pitch"]
    miss = [c for c in need if c not in d.columns]
    if miss:
        raise ValueError(f"session CSV is missing columns {miss}")
    return d
