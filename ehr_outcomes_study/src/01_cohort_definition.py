"""
01_cohort_definition.py

Defines a retrospective cohort:
- Age >= configured minimum
- Index date in window (already generated that way)
- Exposure groups: Treatment_A, Treatment_B, None
Creates an analytic cohort table at patient level.
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    cfg = json.loads((repo / "config" / "study_parameters.json").read_text())
    raw = repo / "data" / "raw"
    out = repo / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)

    patients = pd.read_csv(raw / "patients.csv", parse_dates=["dob", "index_date"])
    meds = pd.read_csv(raw / "medications.csv", parse_dates=["med_start_date"])
    outcomes = pd.read_csv(raw / "outcomes.csv")

    # Inclusion: adult cohort
    cohort = patients.loc[patients["age"] >= int(cfg["age_min"])].copy()

    # Merge exposure + outcomes
    cohort = cohort.merge(meds, on="patient_id", how="left")
    cohort = cohort.merge(outcomes, on="patient_id", how="left")

    # Simple sanity: keep only those with outcomes present
    cohort = cohort.dropna(subset=["hospitalized", "tte_days", "event"])

    # Create exposure flags for modeling convenience
    cohort["treat_A"] = (cohort["drug"] == "Treatment_A").astype(int)
    cohort["treat_B"] = (cohort["drug"] == "Treatment_B").astype(int)
    cohort["treat_any"] = ((cohort["drug"] != "None") & cohort["drug"].notna()).astype(int)

    cohort.to_csv(out / "cohort.csv", index=False)
    print("✅ Cohort saved:", out / "cohort.csv", "rows=", len(cohort))

if __name__ == "__main__":
    main()
