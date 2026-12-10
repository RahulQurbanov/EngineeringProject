"""Live Streamlit dashboard for the ONNX gaze demonstration."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data_abt_Armaan" / "results"

st.set_page_config(page_title="Live Gaze Dashboard", layout="wide")
st.title("Live Classroom Gaze Monitoring")
st.caption("Live ONNX gaze estimation and head-pose measurements")


@st.fragment(run_every="1s")
def show_live_results():
    files = sorted(
        RESULTS.glob("live_gaze_stream_*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    if not files:
        st.info("Waiting for the webcam demo to start...")
        return

    try:
        df = pd.read_csv(files[0])
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        st.info("Waiting for the first complete prediction...")
        return

    if df.empty:
        st.info("Waiting for live predictions...")
        return

    st.caption(f"Session: {files[0].name}")

    df["frame"] = pd.to_numeric(df["frame"], errors="coerce")
    df["face_present"] = pd.to_numeric(
        df["face_present"], errors="coerce"
    ).fillna(0)

    latest_frame = int(df["frame"].max())
    current = df[df["frame"] == latest_frame]
    face_count = int(current["face_present"].sum())

    detected = df[df["face_present"] == 1].copy()

    if detected.empty:
        st.metric("Faces in latest frame", face_count)
        st.info("No face detected in the latest frame.")
        return

    numeric_columns = [
        "gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch", "head_roll"
    ]
    for col in numeric_columns:
        detected[col] = pd.to_numeric(detected[col], errors="coerce")

    latest = detected.sort_values(["frame", "face_id"]).iloc[-1]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Faces detected now", face_count)
    c2.metric("Gaze yaw", f"{latest['gaze_yaw']:.2f}°")
    c3.metric("Gaze pitch", f"{latest['gaze_pitch']:.2f}°")
    c4.metric("Head yaw", f"{latest['head_yaw']:.2f}°")
    c5.metric("Head pitch", f"{latest['head_pitch']:.2f}°")

    st.subheader("Live gaze and head movement")

    main_face = detected[detected["face_id"] == 0].sort_values("frame")
    chart_columns = [
        "gaze_yaw", "gaze_pitch", "head_yaw", "head_pitch"
    ]

    if not main_face.empty:
        chart = main_face.set_index("frame")[chart_columns]
        st.line_chart(chart, height=350)

    st.subheader("Recent face predictions")
    display_columns = [
        "frame", "face_id", "face_conf",
        "gaze_yaw", "gaze_pitch",
        "head_yaw", "head_pitch", "head_roll"
    ]
    st.dataframe(
        detected[display_columns].tail(10).iloc[::-1],
        use_container_width=True,
        hide_index=True
    )

    st.caption("Dashboard refreshes automatically every second.")


show_live_results()
