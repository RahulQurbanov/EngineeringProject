
import argparse
import shutil
from pathlib import Path

import pandas as pd
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--prefix", default="demo_baseline_off")
    args = parser.parse_args()

    source = Path(args.runs)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    decisions = pd.read_csv(
        source / f"{args.prefix}_decisions.csv"
    )

    session = pd.read_csv(
        source / f"{args.prefix}_session.csv"
    )

    # Match actual face detection information.
    keys = ["student_id", "timestamp"]

    decisions = decisions.merge(
        session[keys + ["face_present"]],
        on=keys,
        how="left",
        validate="one_to_one"
    )

    if decisions["face_present"].isna().any():
        raise ValueError("Missing face visibility records.")

    # Convert attention to Rahul's numeric format.
    decisions["attentive"] = (
        decisions["attentive_smoothed"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0,
            "1.0": 1,
            "0.0": 0
        })
    )

    # Face visibility state.
    decisions["state"] = np.where(
        decisions["face_present"].eq(1),
        "visible",
        "face_lost"
    )

    # Missing visibility is not inattention.
    decisions.loc[
        decisions["status"].eq("not_visible")
        | decisions["face_present"].eq(0),
        "attentive"
    ] = np.nan

    # No object-zone calibration was performed.
    decisions["zone"] = "unknown"

    decisions = decisions.sort_values(
        ["student_id", "timestamp"]
    ).reset_index(drop=True)

    # Required dashboard interface.
    required = [
        "timestamp",
        "student_id",
        "state",
        "zone",
        "attentive",
        "direction",
        "status",
        "in_episode"
    ]

    missing = [
        c for c in required
        if c not in decisions.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    decisions.to_csv(
        output / "decision.csv",
        index=False
    )

    shutil.copy2(
        source / f"{args.prefix}_episodes.csv",
        output / "episodes.csv"
    )

    shutil.copy2(
        source / f"{args.prefix}_summary.csv",
        output / "summary.csv"
    )

    episodes = pd.read_csv(output / "episodes.csv")

    print("Dashboard conversion completed.")
    print("Decision records:", len(decisions))
    print("Participants:", decisions["student_id"].nunique())
    print("Episodes:", len(episodes))

    print("\nVisibility states:")
    print(decisions["state"].value_counts())

    print("\nAttention states:")
    print(decisions["attentive"].value_counts(dropna=False))

    print("\nRequired columns verified:", required)
    print("\nOutput folder:", output)


if __name__ == "__main__":
    main()
