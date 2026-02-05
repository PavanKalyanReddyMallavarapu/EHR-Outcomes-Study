# EHR-Based Outcomes Study for Chronic Disease Patients

This repository is a **Stanford-lab-ready, end-to-end** demonstration project that mirrors how you would run an
observational EHR study (retrospective cohort) with reproducible code, QC, analysis, and publication-style outputs.

✅ **All data are synthetic** (no PHI).  
✅ Designed to map directly to the Stanford Stankovic Lab Data Scientist role (EHR + epidemiology + reproducibility).

---

## What this project includes

- Synthetic EHR-style tables (patients, encounters, diagnoses, meds, labs, outcomes)
- Retrospective cohort definition + exposure groups
- QC checks + missingness summaries
- Feature engineering + analytic file creation
- Statistical models:
  - Logistic regression (hospitalization within follow-up)
  - Cox proportional hazards (time-to-hospitalization)
- Outputs:
  - Table 1 baseline characteristics
  - Cohort flow table
  - KM curve
  - Forest plot

---

## Folder structure

```
ehr_outcomes_study/
  config/
  data/
    raw/
    processed/
    data_dictionary.csv
  src/
  outputs/
    tables/
    figures/
  report/
```

---

## How to run (end-to-end)

### 1) Create an environment
Install Python 3.10+ and then:

```bash
pip install -r requirements.txt
```

### 2) Generate data + run the pipeline
From the repo root:

```bash
python src/00_generate_synthetic_ehr.py
python src/01_cohort_definition.py
python src/02_qc_checks.py
python src/03_feature_engineering.py
python src/04_analysis_models.py
python src/05_tables_figures.py
```

### 3) View outputs
- `outputs/tables/` → CSV tables (Table 1, model summaries, QC)
- `outputs/figures/` → KM curve + forest plot
- `report/qc_summary.md` → quick QC narrative

---

## Notes (how to talk about it in an interview)

- “I designed the cohort with clear eligibility + index date + follow-up.”
- “I built QC checks and documented assumptions.”
- “I used regression + survival analysis to estimate risk and time-to-event outcomes.”
- “I generated publication-ready tables/figures for clinicians.”
