"""
03_feature_engineering.py

Creates a modeling-ready analytic file:
- one-hot encoding for categorical fields (sex, race, drug)
- optional simple imputation for missing labs
- standardize continuous variables
Outputs: data/processed/analytic.csv
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std(ddof=0) + 1e-9)

def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    raw = repo / "data" / "raw"
    proc = repo / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)

    cohort = pd.read_csv(proc / "cohort.csv", parse_dates=["dob", "index_date", "med_start_date"])
    labs = pd.read_csv(raw / "labs.csv")

    df = cohort.merge(labs, on="patient_id", how="left")

    # Simple imputation for labs: median within diabetes/hypertension strata
    for col in ["hba1c", "egfr", "sbp"]:
        df[col] = df.groupby(["diabetes", "hypertension"])[col].transform(lambda x: x.fillna(x.median()))
        df[col] = df[col].fillna(df[col].median())

    # One-hot encode categoricals
    cat = pd.get_dummies(df[["sex", "race", "drug"]], drop_first=True)
    df_model = pd.concat([df.drop(columns=["sex", "race", "drug"]), cat], axis=1)

    # Standardize continuous vars
    for col in ["age", "hba1c", "egfr", "sbp", "charlson_like"]:
        df_model[col + "_z"] = zscore(df_model[col])

    # Keep a clean column set
    keep = [
        "patient_id", "index_date",
        "hospitalized", "tte_days", "event",
        "diabetes", "hypertension", "ckd", "copd",
        "treat_A", "treat_B", "treat_any",
        "age_z", "hba1c_z", "egfr_z", "sbp_z", "charlson_like_z",
    ] + [c for c in df_model.columns if c.startswith(("sex_", "race_", "drug_"))]

    analytic = df_model[keep].copy()
    analytic.to_csv(proc / "analytic.csv", index=False)
    print("✅ Analytic file saved:", proc / "analytic.csv", "cols=", analytic.shape[1])

if __name__ == "__main__":
    main()
