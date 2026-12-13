"""Live Streamlit dashboard for the webcam demo (Hicham's live view + the time rules).

  terminal 1:  python capture_Raphael/capture/live_onnx_demo.py
  terminal 2:  streamlit run dashboard_Rahul/streamlit/live_gaze_app.py

Reads the newest live_decisions_*.csv and live_gaze_stream_*.csv in data_abt_Armaan/results/ every second.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data_abt_Armaan" / "results"
ICON = {"attentive": "🟢 attentive", "looking_away": "🟠 looking away", "inattentive": "🔴 inattentive",
        "not_visible": "⚪ not visible"}

st.set_page_config(page_title="Live Attention Dashboard", layout="wide")
st.title("Live Classroom Attention")
st.caption("Forward or down (notebook) = attentive · sideways, up or away = inattentive only after the episode "
           "length (default 10 s) · no face (camera off, out of view) = not visible, never inattentive.")


def newest(pattern):
    files = sorted(RESULTS.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def read(path):
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


@st.fragment(run_every="1s")
def show_live_results():
    dpath = newest("live_decisions_*.csv")
    if dpath is None:
        st.info("Waiting for a live run to start: python data_abt_Armaan/time_rules/live_zoom.py --screen (Zoom) or --camera 0, or python capture_Raphael/capture/live_onnx_demo.py (webcam) ...")
        return
    dec = read(dpath)
    st.caption(f"Session: {dpath.name}")
    if dec.empty:
        st.info("Waiting for the first second of data ...")
        return

    # ---- attention now, per student
    dec = dec.sort_values("timestamp")
    dec["dt"] = dec.groupby("student_id")["timestamp"].diff().fillna(0).clip(upper=3)
    last = dec.groupby("student_id").timestamp.max()
    current = last[last >= dec.timestamp.max() - 5].index          # still on screen (seen in the last 5 s)
    now = dec.groupby("student_id").tail(1).set_index("student_id").loc[current]
    vis = dec[dec.status != "not_visible"]
    att = vis[vis.attentive_smoothed == 1].groupby("student_id").dt.sum()
    tot = vis.groupby("student_id").dt.sum()
    eps = (dec.in_episode.diff().fillna(dec.in_episode) == 1).groupby(dec.student_id).sum()
    table = pd.DataFrame({
        "status now": now.status.map(ICON),
        "direction": now.direction,
        "attentive so far": (100 * att / tot).reindex(now.index).fillna(0).round(0).astype(int).astype(str) + " %",
        "inattention episodes": eps.reindex(now.index).fillna(0).astype(int),
        "seen for (s)": dec.groupby("student_id").dt.sum().reindex(now.index).round(0).astype(int),
    })
    c1, c2, c3 = st.columns(3)
    c1.metric("Students on screen now", len(now), help="Students seen in the last 5 seconds")
    c2.metric("Attentive now", int((now.status == "attentive").sum()))
    c3.metric("In an inattention episode", int((now.status == "inattentive").sum()))
    st.subheader("Attention now")
    st.dataframe(table, width="stretch")

    # ---- class attention over time
    v = dec[dec.status != "not_visible"].copy()
    if len(v):
        v["second"] = v.timestamp.round(0)
        st.subheader("Share of students attentive")
        st.line_chart(v.groupby("second").attentive_smoothed.mean().mul(100), height=220)

    # ---- raw gaze and head angles (Hicham's live view)
    spath = newest("live_gaze_stream_*.csv")
    df = read(spath) if spath is not None else pd.DataFrame()
    if len(df):
        det = df[pd.to_numeric(df.face_present, errors="coerce") == 1].copy()
        for col in ["gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch", "head_roll", "frame"]:
            det[col] = pd.to_numeric(det[col], errors="coerce")
        if len(det):
            with st.expander("Raw gaze and head angles (largest face)", expanded=False):
                main = det[det.face_id == 0].sort_values("frame").tail(600)
                st.line_chart(main.set_index("frame")[["gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch"]], height=300)
                st.dataframe(det[["frame", "student_id", "face_conf", "gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch"]]
                             .tail(10).iloc[::-1], width="stretch", hide_index=True)
    st.caption("Refreshes every second. After the session, open live_session_*.csv in dashboard_Rahul/streamlit/app.py "
               "('Run from session.csv') for the full per-student report.")


show_live_results()
