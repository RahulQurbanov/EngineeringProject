import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Load participant stability configuration
with open(
    ROOT / "config" / "participant_stability_tamara.json",
    encoding="utf-8"
) as f:
    stability = json.load(f)

# Load existing crop index
df = pd.read_csv(
    ROOT / "data" / "processed" / "crop_index.csv"
)

def check_stability_tamara(row):
    config = stability.get(row["video_name"], {})
    mixed = config.get("mixed_tiles", [])
    status = config.get("review_status", "pending")

    if row["tile_id"] in mixed:
        if status == "unconfirmed":
            return "suspected_mixed"
        return "mixed"

    if status == "sampled":
        return "stable_in_samples"

    return "unverified"

# Add participant stability information
df["participant_stability"] = df.apply(
    check_stability_tamara, axis=1
)

# Save a separate dataset
output = (
    ROOT / "data" / "processed" /
    "crop_index_with_stability.csv"
)

df.to_csv(output, index=False)

# Generate statistics
summary = pd.crosstab(
    df["video_name"],
    df["participant_stability"]
)

summary.to_csv(
    ROOT / "results" / "participant_stability_summary.csv"
)

print("\nPARTICIPANT STABILITY SUMMARY\n")
print(summary.to_string())

print("\nTOTAL:")
print(df["participant_stability"].value_counts())

print("\nSaved:", output)