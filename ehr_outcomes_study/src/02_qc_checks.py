"""
02_qc_checks.py

Basic QC:
- missingness summary
- range checks (age, labs)
- duplicates
Outputs QC tables to outputs/tables and a short report to report/qc_summary.md
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    proc = repo / "data" / "processed"
    out_tables = repo / "outputs" / "tables"
    out_report = repo / "report"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_report.mkdir(parents=True, exist_ok=True)

    cohort = pd.read_csv(proc / "cohort.csv", parse_dates=["dob", "index_date", "med_start_date"])

    # Missingness
    miss = cohort.isna().mean().sort_values(ascending=False).reset_index()
    miss.columns = ["field", "missing_rate"]
    miss.to_csv(out_tables / "qc_missingness.csv", index=False)

    # Duplicates
    dup_pat = cohort["patient_id"].duplicated().sum()

    # Range checks
    range_issues = []
    if (cohort["age"].min() < 0) or (cohort["age"].max() > 120):
        range_issues.append("Age out of expected bounds.")
    # labs are not in cohort; just check charlson_like
    if cohort["charlson_like"].min() < 0:
        range_issues.append("Charlson-like score has negative values.")

    # Summaries
    summary = pd.DataFrame({
        "n_rows": [len(cohort)],
        "n_patients_unique": [cohort["patient_id"].nunique()],
        "dup_patient_ids": [int(dup_pat)],
        "age_min": [float(cohort["age"].min())],
        "age_max": [float(cohort["age"].max())],
        "hospitalization_rate": [float(cohort["hospitalized"].mean())],
    })
    summary.to_csv(out_tables / "qc_summary.csv", index=False)

    md = []
    md.append("# QC Summary\n")
    md.append(f"- Rows: **{len(cohort):,}**\n")
    md.append(f"- Unique patients: **{cohort['patient_id'].nunique():,}**\n")
    md.append(f"- Duplicate patient_id rows: **{dup_pat:,}**\n")
    md.append(f"- Age range: **{cohort['age'].min()}–{cohort['age'].max()}**\n")
    md.append(f"- Hospitalization rate (follow-up): **{cohort['hospitalized'].mean():.3f}**\n")
    if range_issues:
        md.append("\n## Range issues\n")
        for x in range_issues:
            md.append(f"- {x}\n")
    md.append("\n## Missingness (top 10)\n")
    md.append(miss.head(10).to_markdown(index=False))
    (out_report / "qc_summary.md").write_text("\n".join(md))

    print("✅ QC outputs written to outputs/tables and report/qc_summary.md")

if __name__ == "__main__":
    main()
