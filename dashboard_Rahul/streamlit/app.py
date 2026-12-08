"""
Streamlit dashboard.    Run:  streamlit run dashboard_Rahul/streamlit/app.py

HOW STREAMLIT WORKS (in one minute): this file is an ordinary Python script. Streamlit runs it from top to bottom, and every
st.something(...) call draws something on the web page. When the user touches a widget (a slider, an upload), Streamlit simply
runs the whole script again with the new value. So: 1. read the inputs  2. compute  3. draw. That is all this file does.

Three sources (left sidebar):
  * Sample session            the synthetic demo from decision_Rahul/AttentionDecider/demo_data/
  * Run from session.csv      upload a session.csv (+ optional calibration.csv): the app runs the decision layer itself
  * Open a finished run       upload decision.csv + episodes.csv + summary.csv written earlier by run_demo.py
"""
import os, sys
import pandas as pd
import streamlit as st


def repo_root(start):
    """The repo root = the nearest parent folder that contains decision_Rahul/ (or set the environment variable REPO_ROOT)."""
    if os.environ.get("REPO_ROOT"):
        return os.path.abspath(os.environ["REPO_ROOT"])
    p = os.path.abspath(start)
    while True:
        if os.path.isdir(os.path.join(p, "decision_Rahul")):
            return p
        if os.path.dirname(p) == p:
            raise SystemExit("Could not find the repo root (the folder that contains decision_Rahul/). Run from inside the repo, or set REPO_ROOT.")
        p = os.path.dirname(p)


HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = repo_root(HERE)
sys.path.insert(0, os.path.join(ROOT, "decision_Rahul", "AttentionDecider")); sys.path.insert(0, HERE)
from attention_decider import AttentionDecider, read_session  # noqa: E402
from attention_time import TimeRules  # noqa: E402
from session_summary import load_decisions, overview, with_dt  # noqa: E402
from charts import attentive_bar, timeline, zone_bar  # noqa: E402

SAMPLES = os.path.join(ROOT, "decision_Rahul", "AttentionDecider", "demo_data")

# ------------------------------------------------------------------ 1. page
st.set_page_config(page_title="Smart Classroom Attention Analyzer", layout="wide")
st.title("Smart Classroom Attention Analyzer")
st.caption("Approximate, gaze-based estimate. Looking forward or down (notebook) counts as attentive; looking left, right, up or turning away does not. "
           "A camera that is off is 'not visible', never 'inattentive'. Looking away is not necessarily distraction, and gaze cannot show "
           "understanding. Use only with informed consent and show aggregated, anonymised results.")

# ------------------------------------------------------------------ 2. sidebar: where do the data come from?
source = st.sidebar.radio("Data", ["Sample session", "Run from session.csv", "Open a finished run"])
rules = None
if source != "Open a finished run":
    st.sidebar.markdown("**Rules** (defaults = the agreed time rules)")
    d = TimeRules()
    side = st.sidebar.slider("Looking to the side above (degrees)", 5, 45, int(d.side_deg))
    on_s = st.sidebar.slider("Episode starts after (seconds of inattention)", 3, 30, int(d.on_s))
    base_s = st.sidebar.slider("Straight-ahead = median of the first (seconds)", 10, 120, int(d.baseline_s))
    pitch_sign = st.sidebar.selectbox("Pitch sign (looking down is...)", ["negative (ABT model)", "positive"])
    rules = TimeRules(side_deg=side, on_s=on_s, baseline_s=base_s, pitch_sign=1.0 if pitch_sign.startswith("negative") else -1.0)

# ------------------------------------------------------------------ 3. get the data: decisions, episodes, summary
if source == "Sample session":
    st.info("Showing the SAMPLE session (synthetic students; zone calibration also synthetic). Choose another source in the sidebar.")
    sess = pd.read_csv(os.path.join(SAMPLES, "session_example.csv")); cal = pd.read_csv(os.path.join(SAMPLES, "calibration_example.csv"))
    dec, eps, summ = AttentionDecider(rules=rules).process_session(sess, cal)
elif source == "Run from session.csv":
    up_s = st.sidebar.file_uploader("session.csv", type="csv"); up_c = st.sidebar.file_uploader("calibration.csv (optional)", type="csv")
    if up_s is None:
        st.warning("Upload a session.csv (columns: timestamp, student_id, face_present, pred_gaze_yaw, pred_gaze_pitch, ...)."); st.stop()
    try:
        sess = read_session(up_s)
    except ValueError as e:
        st.error(str(e)); st.stop()
    dec, eps, summ = AttentionDecider(rules=rules).process_session(sess, pd.read_csv(up_c) if up_c is not None else None)
else:
    up = [st.sidebar.file_uploader(n, type="csv") for n in ("decision.csv", "episodes.csv", "summary.csv")]
    if any(u is None for u in up):
        st.warning("Upload decision.csv, episodes.csv and summary.csv from the same run."); st.stop()
    dec, eps, summ = load_decisions(up[0]), pd.read_csv(up[1]), pd.read_csv(up[2])
dec = dec.assign(attentive=pd.to_numeric(dec["attentive"], errors="coerce"), student_id=dec["student_id"].astype(str))
dec = with_dt(dec)                    # seconds each row stands for (real timestamps)
summ["student_id"] = summ["student_id"].astype(str); eps["student_id"] = eps["student_id"].astype(str)

students = sorted(dec.student_id.unique())
chosen = st.sidebar.multiselect("Students", students, default=students) or students
dec_c = dec[dec.student_id.isin(chosen)]; summ_c = summ[summ.student_id.isin(chosen)]; eps_c = eps[eps.student_id.isin(chosen)]

# ------------------------------------------------------------------ 4. the numbers on top
ov = overview(dec_c)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Attentive (of visible time)", "n/a" if pd.isna(ov["attentive_pct"]) else f"{ov['attentive_pct']:.0f}%",
          help="Face-lost / camera-off seconds are not counted. Looking down counts as attentive.")
c2.metric("Not visible", f"{ov['not_visible_share']:.0%}", help="Camera off or empty tile. Never counted as inattentive.")
c3.metric("Inattention episodes", int(len(eps_c)), help="Continuous inattention of at least the chosen number of seconds.")
top = ov["zone_seconds"].drop("unknown", errors="ignore")
c4.metric("Most-viewed zone", top.index[0] if len(top) else "unknown (no calibration)")

# ------------------------------------------------------------------ 5. the charts
st.pyplot(timeline(dec_c, chosen))
left, right = st.columns(2)
with left:
    st.pyplot(attentive_bar(summ_c))
with right:
    st.pyplot(zone_bar(ov["zone_seconds"]))

# ------------------------------------------------------------------ 6. the tables and the downloads
st.subheader("Per-student summary"); st.dataframe(summ_c, use_container_width=True)
st.subheader("Inattention episodes"); st.dataframe(eps_c if len(eps_c) else pd.DataFrame({"info": ["no episode found"]}), use_container_width=True)
cols = ["timestamp", "student_id", "state", "zone", "attentive", "direction", "status", "in_episode"]
b1, b2, b3 = st.columns(3)
b1.download_button("Download decision.csv", dec_c[cols].to_csv(index=False), "decision.csv", "text/csv")
b2.download_button("Download episodes.csv", eps_c.to_csv(index=False), "episodes.csv", "text/csv")
b3.download_button("Download summary.csv", summ_c.to_csv(index=False), "summary.csv", "text/csv")
