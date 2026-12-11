"""Helpers for the dashboard: read a finished run (decision.csv, episodes.csv, summary.csv) and compute what the charts need."""
import numpy as np
import pandas as pd

STATUS_ORDER = ["attentive", "looking_away", "inattentive", "not_visible"]


def load_decisions(path_or_file):
    d = pd.read_csv(path_or_file)
    d["attentive"] = pd.to_numeric(d["attentive"], errors="coerce")           # empty = no decision
    d["student_id"] = d["student_id"].astype(str)
    return d.sort_values(["student_id", "timestamp"]).reset_index(drop=True)


def with_dt(d, max_gap_s=3.0):
    """Seconds each row stands for, from the real timestamps (gaps longer than max_gap_s count max_gap_s only)."""
    d = d.copy()
    nxt = d.groupby("student_id").timestamp.diff().shift(-1)
    typical = d.groupby("student_id").timestamp.diff().median()
    d["dt"] = nxt.fillna(typical if pd.notna(typical) else 1.0).clip(upper=max_gap_s)
    return d


def overview(dec, student_id=None):
    """dict: attentive_pct, not_visible_share, visible_s, total_s, zone_seconds, status_seconds (for one student or all)."""
    d = with_dt(dec if student_id is None else dec[dec.student_id == str(student_id)])
    total = d.dt.sum(); vis = d[d.status != "not_visible"]
    known = vis[vis.attentive.notna()]
    return dict(
        attentive_pct=float(100 * known[known.attentive == 1].dt.sum() / known.dt.sum()) if len(known) and known.dt.sum() else float("nan"),
        not_visible_share=float(d[d.status == "not_visible"].dt.sum() / total) if total else float("nan"),
        visible_s=float(vis.dt.sum()), total_s=float(total),
        zone_seconds=vis.groupby("zone").dt.sum().sort_values(ascending=False),
        status_seconds=d.groupby("status").dt.sum().reindex(STATUS_ORDER).fillna(0))
