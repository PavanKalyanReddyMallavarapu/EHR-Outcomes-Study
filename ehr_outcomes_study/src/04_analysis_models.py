"""
04_analysis_models.py

Runs:
- Logistic regression for hospitalization within follow-up
- Cox proportional hazards model for time-to-hospitalization (statsmodels PHReg)

Outputs:
- outputs/tables/logit_summary.csv
- outputs/tables/cox_summary.csv
- outputs/figures/km_curve_by_treatment.png (simple Kaplan–Meier computed manually)
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg

def kaplan_meier(time: np.ndarray, event: np.ndarray):
    df = pd.DataFrame({"time": time, "event": event}).sort_values("time")
    times = np.sort(df["time"].unique())
    n_at_risk = len(df)
    surv = 1.0
    t_out = [0.0]
    s_out = [1.0]
    for t in times:
        d = df[(df["time"] == t) & (df["event"] == 1)].shape[0]
        c = df[(df["time"] == t) & (df["event"] == 0)].shape[0]
        if n_at_risk > 0 and d > 0:
            surv *= (1 - d / n_at_risk)
            t_out.append(float(t))
            s_out.append(float(surv))
        n_at_risk -= (d + c)
        if n_at_risk <= 0:
            break
    return np.array(t_out), np.array(s_out)

def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    proc = repo / "data" / "processed"
    out_tables = repo / "outputs" / "tables"
    out_fig = repo / "outputs" / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc / "analytic.csv", parse_dates=["index_date"])

    features = [
        "treat_A", "treat_B",
        "age_z", "charlson_like_z",
        "diabetes", "hypertension", "ckd", "copd",
        "hba1c_z", "egfr_z", "sbp_z",
    ]
    X = df[features].astype(float)
    y = df["hospitalized"].astype(int)

    # Logistic regression
    Xc = sm.add_constant(X, has_constant="add")
    logit = sm.Logit(y, Xc).fit(disp=False, maxiter=200)
    summ = logit.summary2().tables[1].reset_index().rename(columns={"index": "term"})
    summ["OR"] = np.exp(summ["Coef."])
    summ["OR_2.5%"] = np.exp(summ["[0.025"])
    summ["OR_97.5%"] = np.exp(summ["0.975]"])
    summ.to_csv(out_tables / "logit_summary.csv", index=False)

    # Cox PH via PHReg
    ph = PHReg(endog=df["tte_days"].astype(float), exog=X, status=df["event"].astype(int))
    ph_res = ph.fit(disp=False)
    cox = ph_res.summary().tables[1].copy().reset_index().rename(columns={"index": "term"})
    # Keep as provided by statsmodels: log HR, SE, HR, t, p, CI
    cox.to_csv(out_tables / "cox_summary.csv", index=False)

    # KM curves by treat_any
    fig = plt.figure()
    for grp, label in [(0, "No treatment"), (1, "Any treatment")]:
        m = df["treat_any"] == grp
        t, s = kaplan_meier(df.loc[m, "tte_days"].to_numpy(), df.loc[m, "event"].to_numpy())
        plt.step(t, s, where="post", label=label)
    plt.xlabel("Days since index")
    plt.ylabel("Survival probability (no hospitalization)")
    plt.title("Kaplan–Meier: Time to hospitalization by treatment status")
    plt.legend()
    fig.savefig(out_fig / "km_curve_by_treatment.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("✅ Model outputs written to outputs/tables and outputs/figures")

if __name__ == "__main__":
    main()
