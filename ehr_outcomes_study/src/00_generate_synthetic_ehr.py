"""
00_generate_synthetic_ehr.py

Creates a realistic(ish) synthetic EHR-style dataset:
- patients
- encounters
- diagnoses
- medications (exposure)
- labs
- outcomes (hospitalization within follow-up + time-to-event)

The dataset is *synthetic* (no PHI) and suitable for demonstrating:
- retrospective cohort design
- QC
- feature engineering
- logistic regression
- survival analysis (Cox PH)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

def set_seed(seed: int) -> None:
    np.random.seed(seed)

def date_range(start: str, end: str, n: int) -> pd.DatetimeIndex:
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    days = (end_dt - start_dt).days
    offsets = np.random.randint(0, days + 1, size=n)
    return start_dt + pd.to_timedelta(offsets, unit="D")

def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    cfg = json.loads((repo / "config" / "study_parameters.json").read_text())
    out_dir = repo / "data" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(int(cfg["seed"]))
    n = int(cfg["n_patients"])
    miss_labs = float(cfg["missingness_rate_labs"])

    # Patients
    patient_id = np.arange(1, n + 1)
    sex = np.random.choice(["F", "M"], size=n, p=[0.52, 0.48])
    race = np.random.choice(["White", "Black", "Hispanic", "Asian", "Other"], size=n, p=[0.60, 0.13, 0.16, 0.08, 0.03])

    # DOB -> age distribution 18-90 (skew older)
    age = np.clip(np.random.normal(loc=55, scale=16, size=n).round().astype(int), 18, 90)
    index_date = date_range(cfg["index_date_window"]["start"], cfg["index_date_window"]["end"], n)
    index_series = pd.Series(index_date)
    dob = (index_series - pd.to_timedelta(age * 365.25, unit="D")).dt.floor("D")
    index_date = index_series

    patients = pd.DataFrame({
        "patient_id": patient_id,
        "dob": dob.astype("datetime64[ns]"),
        "sex": sex,
        "race": race,
        "age": age,
        "index_date": index_date.astype("datetime64[ns]"),
    })

    # Comorbidities (binary) with correlations
    # diabetes, hypertension, ckd, copd
    base_risk = (age - 18) / (90 - 18)
    diabetes = (np.random.rand(n) < (0.12 + 0.22 * base_risk)).astype(int)
    hypertension = (np.random.rand(n) < (0.18 + 0.40 * base_risk)).astype(int)
    ckd = (np.random.rand(n) < (0.04 + 0.12 * base_risk + 0.10 * diabetes)).astype(int)
    copd = (np.random.rand(n) < (0.03 + 0.10 * base_risk + 0.05 * (sex=="M"))).astype(int)
    charlson = (diabetes + hypertension + 2*ckd + 2*copd).astype(int)

    patients["diabetes"] = diabetes
    patients["hypertension"] = hypertension
    patients["ckd"] = ckd
    patients["copd"] = copd
    patients["charlson_like"] = charlson

    # Encounters per patient (1-8)
    n_enc = np.random.poisson(lam=2.2, size=n) + 1
    enc_rows = []
    enc_id = 1
    for pid, k, idx_dt in zip(patient_id, n_enc, index_date):
        # make some encounters before and after index
        # within lookback and followup window
        offsets = np.random.randint(-330, 365, size=k)
        dates = (idx_dt + pd.to_timedelta(offsets, unit="D")).sort_values()
        types = np.random.choice(["Outpatient", "ED", "Inpatient"], size=k, p=[0.72, 0.20, 0.08])
        for d, t in zip(dates, types):
            enc_rows.append((enc_id, pid, pd.Timestamp(d).to_pydatetime(), t))
            enc_id += 1

    encounters = pd.DataFrame(enc_rows, columns=["encounter_id", "patient_id", "encounter_date", "encounter_type"])
    encounters["encounter_date"] = pd.to_datetime(encounters["encounter_date"])

    # Diagnoses: create ICD10-ish codes based on comorbidities + noise
    diag_map = {
        "diabetes": "E11",
        "hypertension": "I10",
        "ckd": "N18",
        "copd": "J44",
    }
    diag_rows = []
    for pid in patient_id:
        # number of dx codes per patient
        k = np.random.poisson(lam=3.5) + 1
        codes = []
        # include comorbidity codes with higher probability if present
        for col, code in diag_map.items():
            if patients.loc[patients.patient_id==pid, col].iloc[0] == 1 and np.random.rand() < 0.85:
                codes.append(code)
        # add noise codes
        noise = np.random.choice(["E78", "F32", "M54", "K21", "R51", "G47"], size=max(0, k-len(codes)), replace=True)
        codes.extend(list(noise))
        codes = codes[:k]
        # attach to random encounters for that patient
        enc_ids = encounters.loc[encounters.patient_id==pid, "encounter_id"].values
        chosen_enc = np.random.choice(enc_ids, size=len(codes), replace=True)
        for e, c in zip(chosen_enc, codes):
            diag_rows.append((pid, int(e), c))
    diagnoses = pd.DataFrame(diag_rows, columns=["patient_id", "encounter_id", "icd10"])

    # Medications: exposure = Treatment A vs Treatment B vs None
    # propensity depends on comorbidity profile (confounding!)
    logit_p_A = (
        -0.6
        + 0.35 * diabetes
        + 0.25 * hypertension
        + 0.55 * ckd
        + 0.10 * (sex=="M").astype(int)
        + 0.15 * base_risk
    )
    p_A = 1 / (1 + np.exp(-logit_p_A))
    treated_A = (np.random.rand(n) < p_A).astype(int)

    # some get B among those not A
    logit_p_B = (-1.0 + 0.25*copd + 0.10*base_risk)
    p_B = 1 / (1 + np.exp(-logit_p_B))
    treated_B = ((treated_A==0) & (np.random.rand(n) < p_B)).astype(int)

    drug = np.where(treated_A==1, "Treatment_A",
           np.where(treated_B==1, "Treatment_B", "None"))

    # medication start date: within 14 days after index for treated, else NaT
    start_offsets = np.random.randint(0, 15, size=n)
    med_start = np.where(drug!="None", (index_date + pd.to_timedelta(start_offsets, unit="D")).astype("datetime64[ns]"), np.datetime64("NaT"))

    meds = pd.DataFrame({
        "patient_id": patient_id,
        "drug": drug,
        "med_start_date": pd.to_datetime(med_start),
    })

    # Labs at baseline (around index) with missingness
    # create HbA1c, eGFR, SBP
    hba1c = np.random.normal(6.0 + 1.3*diabetes, 0.8, size=n)
    egfr = np.random.normal(92 - 18*ckd - 0.25*(age-50), 12, size=n)
    sbp = np.random.normal(122 + 8*hypertension + 0.15*(age-50), 14, size=n)

    labs = pd.DataFrame({
        "patient_id": patient_id,
        "hba1c": hba1c,
        "egfr": egfr,
        "sbp": sbp,
    })

    # Apply missingness
    for col in ["hba1c", "egfr", "sbp"]:
        mask = np.random.rand(n) < miss_labs
        labs.loc[mask, col] = np.nan

    # Outcomes: hospitalization risk depends on comorbidities + age + treatment (treatment reduces risk modestly)
    # Note: this creates a realistic situation where treatment assignment is confounded, and naive models can be biased.
    baseline_hazard = (
        -3.1
        + 0.035*(age-50)
        + 0.55*ckd
        + 0.30*diabetes
        + 0.25*copd
        + 0.15*hypertension
    )
    treatment_effect = np.where(drug=="Treatment_A", -0.18, np.where(drug=="Treatment_B", -0.08, 0.0))
    logit_event = baseline_hazard + treatment_effect
    p_event = 1/(1+np.exp(-logit_event))
    event = (np.random.rand(n) < p_event).astype(int)

    followup_days = int(cfg["followup_days"])
    # time-to-event: if event, draw from a distribution skewed earlier for sicker patients
    severity = 0.6*ckd + 0.4*diabetes + 0.3*copd + 0.2*(age>70).astype(int)
    scale = np.clip(220 - 60*severity, 60, 260)
    tte = np.where(event==1, np.random.exponential(scale=scale, size=n), followup_days)
    tte = np.clip(np.round(tte).astype(int), 1, followup_days)

    outcomes = pd.DataFrame({
        "patient_id": patient_id,
        "hospitalized": event,
        "tte_days": tte,
        "event": event,
    })

    # Save raw tables
    patients.to_csv(out_dir / "patients.csv", index=False)
    encounters.to_csv(out_dir / "encounters.csv", index=False)
    diagnoses.to_csv(out_dir / "diagnoses.csv", index=False)
    meds.to_csv(out_dir / "medications.csv", index=False)
    labs.to_csv(out_dir / "labs.csv", index=False)
    outcomes.to_csv(out_dir / "outcomes.csv", index=False)

    print("✅ Synthetic raw EHR tables written to:", out_dir)

if __name__ == "__main__":
    main()
