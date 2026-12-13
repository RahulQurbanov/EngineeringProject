# dashboard_Rahul/streamlit

The demo dashboard. It shows, per student: attention over time (coloured strip), % attentive, inattention episodes, time per zone, not-visible share, and the summary tables.

## Files

| file | contains |
|---|---|
| `app.py` | the page, in 6 commented blocks: 1 page setup, 2 sidebar (where the data come from + rule sliders), 3 get the data (decisions, episodes, summary), 4 the numbers on top, 5 the charts, 6 the tables and downloads |
| `charts.py` | three functions that return matplotlib figures: `timeline` (green attentive, amber looking away, red inattentive episode, grey not visible), `attentive_bar`, `zone_bar` |

The dashboard imports `session_summary.py`, `attention_decider.py` and `attention_time.py` from `decision_Rahul/AttentionDecider/`, so both folders must be in the repo.

## What Streamlit is (one minute)

`app.py` is an ordinary Python script. Streamlit runs it from top to bottom and every `st.something(...)` call draws something on the page (`st.title`, `st.metric`, `st.pyplot`, `st.dataframe`, ...). When the user moves a slider or uploads a file, Streamlit runs the whole script again with the new value. So a dashboard is always: read the inputs, compute, draw.

## Run

```bash
pip install streamlit pandas matplotlib scikit-learn joblib
streamlit run dashboard_Rahul/streamlit/app.py
```
A browser tab opens (http://localhost:8501). Stop with Ctrl+C in the terminal.

## What to click

1. **Sample session** (default): 3 synthetic students. You should see 3 episodes (S01 25 s, S02 20 s, S03 30 s), S03 grey for 40 s (camera off), about 88 percent attentive, 6 percent not visible.
2. **Run from session.csv**: upload a session CSV (for example `decision_Rahul/AttentionDecider/demo_data/session_example.csv`, with `decision_Rahul/AttentionDecider/demo_data/calibration_example.csv` for the zones). The app runs the decision layer itself. Move "Episode starts after" to 5 and watch the episodes change.
3. **Open a finished run**: upload `decision.csv`, `episodes.csv`, `summary.csv` from a `decision_Rahul/runs/<name>/` folder written by `run_demo.py`.

## How to check

- The three numbers must match `decision_Rahul/AttentionDecider/demo_data/summary_example.csv` for the sample session.
- A grey stretch must never be counted as inattentive: S03's attentive percent is computed from the visible time only.
- If the page shows a red error about missing columns, the uploaded session CSV does not follow `docs/INTERFACES.md` section 1.
