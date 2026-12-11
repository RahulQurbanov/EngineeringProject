"""Charts of the dashboard (matplotlib). Each function takes data and returns a figure; app.py only shows it."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COLORS = {"attentive": "#2a9d8f", "looking_away": "#f4a261", "inattentive": "#d1495b", "not_visible": "#c8ccd0"}
LABELS = {"attentive": "attentive", "looking_away": "looking away (short)", "inattentive": "inattentive episode", "not_visible": "not visible"}
BLUE, GREY = "#3b6ea5", "#9aa5b1"


def timeline(dec, students):
    """One coloured strip per student: green attentive, amber looking away (< 10 s so far), red inattentive episode, grey not visible."""
    fig, ax = plt.subplots(figsize=(8.5, 0.9 + 0.7 * max(1, len(students))))
    t0 = dec.timestamp.min() if len(dec) else 0
    for i, sid in enumerate(students):
        g = dec[dec.student_id == sid].sort_values("timestamp")
        if g.empty:
            continue
        run = (g.status != g.status.shift()).cumsum()
        for _, r in g.groupby(run):
            start = (r.timestamp.iloc[0] - t0) / 60; end = (min(r.timestamp.iloc[-1] + r.dt.iloc[-1], r.timestamp.iloc[-1] + 3) - t0) / 60
            ax.barh(i, max(end - start, 0.004), left=start, color=COLORS[r.status.iloc[0]], height=0.7, lw=0)
    ax.set_yticks(range(len(students)), students); ax.invert_yaxis(); ax.set_xlabel("minutes")
    ax.set_title("Attention over time")
    ax.legend(handles=[Patch(color=COLORS[k], label=LABELS[k]) for k in COLORS], ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    fig.tight_layout(); return fig


def zone_bar(zone_seconds):
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    if len(zone_seconds) == 0:
        ax.text(0.5, 0.5, "no visible time", ha="center"); ax.axis("off"); return fig
    names = ["unknown\n(no calibration)" if k == "unknown" else k for k in zone_seconds.index]
    ax.bar(names, zone_seconds.values, color=[GREY if k == "unknown" else BLUE for k in zone_seconds.index])
    ax.set_ylabel("seconds (face visible)"); ax.set_title("Time per zone"); fig.tight_layout(); return fig


def attentive_bar(summary):
    """Per student: % of visible time attentive, with the number of inattention episodes."""
    fig, ax = plt.subplots(figsize=(4.6, 0.9 + 0.5 * max(1, len(summary))))
    ax.barh(summary.student_id.astype(str), summary.attentive_pct, color=COLORS["attentive"])
    for i, (v, n) in enumerate(zip(summary.attentive_pct, summary.n_episodes)):
        ax.text(2, i, f"{v:.0f}%   {int(n)} episode{'s' if n != 1 else ''}", va="center", fontsize=8, color="white", fontweight="bold")
    ax.set_xlim(0, 100); ax.invert_yaxis(); ax.set_xlabel("% of visible time attentive"); ax.set_title("Attentive time per student")
    fig.tight_layout(); return fig
