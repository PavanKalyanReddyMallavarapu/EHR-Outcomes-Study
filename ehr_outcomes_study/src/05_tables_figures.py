"""
05_tables_figures.py

Creates:
- baseline characteristics table by treatment group
- simple cohort flow table (for demo)
- a forest plot of odds ratios from logistic regression

Outputs:
- outputs/tables/table1_baseline_by_treat_any.csv
- outputs/tables/cohort_flow.csv
- outputs/figures/forest_plot_logit.png
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    proc = repo / "data" / "processed"
    out_tables = repo / "outputs" / "tables"
    out_fig = repo / "outputs" / "figures"
    raw = repo / "data" / "raw"

    out_tables.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    cohort = pd.read_csv(proc / "cohort.csv", parse_dates=["dob", "index_date", "med_start_date"])
    labs = pd.read_csv(raw / "labs.csv")
    df = cohort.merge(labs, on="patient_id", how="left")

    # Table 1 by treat_any
    grp = df.groupby("treat_any")
    table1 = pd.DataFrame({
        "n": grp.size(),
        "age_mean": grp["age"].mean(),
        "female_%": grp.apply(lambda x: (x["sex"]=="F").mean()*100),
        "diabetes_%": grp["diabetes"].mean()*100,
        "hypertension_%": grp["hypertension"].mean()*100,
        "ckd_%": grp["ckd"].mean()*100,
        "copd_%": grp["copd"].mean()*100,
        "hba1c_mean": grp["hba1c"].mean(),
        "egfr_mean": grp["egfr"].mean(),
        "sbp_mean": grp["sbp"].mean(),
        "hosp_%": grp["hospitalized"].mean()*100,
    }).reset_index().rename(columns={"treat_any": "any_treatment"})
    table1.to_csv(out_tables / "table1_baseline_by_treat_any.csv", index=False)

    # Cohort flow (demo)
    flow = pd.DataFrame([
        ["Raw synthetic patients", len(pd.read_csv(raw / "patients.csv"))],
        ["Included: age >= 18", len(cohort)],
        ["With outcomes present", len(cohort)],  # already filtered
    ], columns=["step", "n"])
    flow.to_csv(out_tables / "cohort_flow.csv", index=False)

    # Forest plot from logit_summary.csv
    logit = pd.read_csv(out_tables / "logit_summary.csv")
    # Drop intercept, keep key terms
    keep_terms = ["treat_A", "treat_B", "age_z", "charlson_like_z", "diabetes", "ckd", "copd", "hypertension"]
    plot_df = logit[logit["term"].isin(keep_terms)].copy()
    plot_df = plot_df.sort_values("OR")

    import matplotlib.pyplot as plt
    fig = plt.figure()
    y = np.arange(len(plot_df))
    plt.errorbar(plot_df["OR"], y,
                 xerr=[plot_df["OR"]-plot_df["OR_2.5%"], plot_df["OR_97.5%"]-plot_df["OR"]],
                 fmt="o")
    plt.axvline(1.0, linestyle="--")
    plt.yticks(y, plot_df["term"])
    plt.xlabel("Odds Ratio (95% CI)")
    plt.title("Logistic regression: hospitalization (forest plot)")
    fig.savefig(out_fig / "forest_plot_logit.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("✅ Tables + figures generated.")

if __name__ == "__main__":
    main()
