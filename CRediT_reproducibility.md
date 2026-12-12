# Model Card, Governance, and Reproducibility Guide

**Repository:** [https://github.com/StRavary/EXSU500_Team_25](https://github.com/StRavary/EXSU500_Team_25)  
**Live Interactive Interface:** [https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/](https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/)  
**Course:** EXSU 500: Fundamentals of Artificial Intelligence in Medicine (Fall 2026)  
**Institution:** Department of Surgery, McGill University

---

## 1. Model Card Summary (Primary Unsupervised Model: Full-Covariance GMM, $k = 2$)

* **Model Role & Honest Benchmark Context:** Full-covariance `GMM (k = 2)` is the most stable unsupervised model benchmarked (`100%` of 100 bootstrap resamples $\ge 0.75$ Hennig Jaccard threshold; mean `0.9349 ± 0.0384`; high-risk `C1` cluster `0.8964`, `98%` of resamples $\ge 0.75$). However, on the held-out test set ($n = 1,055$), it **ties rather than outperforms** the single-feature ADA cutoff `HbA1c ≥ 6.5%` on Ambient 6D Silhouette (`0.2566` vs. `0.2606`, paired $p = 0.7508$; `ARI = 0.5044`), and its continuous posterior $P(C_1 \mid x)$ trails targeted single biomarkers (`HbA1c`, `BMI`, `Systolic BP`) on individual disease AUROCs (`paired p ≤ 0.044`). It is therefore best understood as an unsupervised rediscovery of a glycemic–hypertriglyceridemic risk tail rather than a superior diagnostic classifier.
* **Intended Use:** Population-level epidemiological phenotyping, risk-profile characterization, and sociodemographic fairness auditing in U.S. adults.
* **Out-of-Scope / Non-Clinical Use:** Course research prototype only. Not a cleared medical device or clinical decision-support tool; must not be used for individual patient diagnosis, triage, prognosis, or treatment selection.
* **Populations on Which It Should Not Be Used:**
  * Children and adolescents aged $< 20$ years (excluded from adult education eligibility and training domain).
  * Non-fasting clinical encounters (fasting triglycerides are strictly required).
  * Pregnant individuals, acutely ill or hospitalized inpatients, and patients with acute inflammatory states.
  * Non-U.S. populations or healthcare cohorts whose biomarker distributions and demographic structures diverge from the CDC NHANES U.S. civilian non-institutionalized sampling frame.
* **Training, Validation & Evaluation Cohorts:** NHANES 2017–March 2020 adult fasting subsample ($N = 3,515$; $n = 2,460$ training + 5-fold stratified CV validation / $n = 1,055$ held-out test, stratified by age decile).
* **Primary Evaluation Metrics:**
  * *Internal & Robustness:* Out-of-fold and held-out Ambient 6D Silhouette & Davies–Bouldin (with 300-bootstrap 95% CIs and paired bootstrap differences against `HbA1c ≥ 6.5%`, `BMI ≥ 30`, and `NCEP ATP III MetS` baselines), BIC ($k=1$ vs. $k=2$ raw and log-transformed sensitivity), 100-bootstrap Hungarian-matched Jaccard stability (overall and per cluster), and 100-iteration column-permutation nulls.
  * *External Clinical Validity & Interpretability:* Held-out AUROC/AUPRC (500-bootstrap 95% CIs) and operating-point Sensitivity/Specificity (Wilson 95% CIs) and Odds Ratios (Woolf 95% CIs, MAP $P \ge 0.50$) on unseen NHANES clinical diagnoses (`DIQ010`, `BPQ020`, `MCQ160B–F`) and elevated `hs-CRP ≥ 3 mg/L`; paired AUROC diffs against single continuous biomarkers; age/BMI-adjusted regressions on unseen `eGFR` and `log1p(hs-CRP)`; model-native GMM $\Delta P(C_1)$ attribution and outcome rates by GMM posterior band (Wilson 95% CIs); medication-naive sensitivity ($n = 608$).
  * *Confounding & Survey Design:* Train-fitted demographics-only logistic regression (held-out AUROC/AUPRC & McFadden pseudo-$R^2$), unified variance-explained effect sizes ($\epsilon^2$ vs. $V^2$), BH-FDR disparity tests, and full-domain NHANES complex survey-weighted prevalence (`WTSAFPRP` / `SDMVSTRA` / `SDMVPSU`).
* **Key Limitations:** Cross-sectional observational design precludes causal inference or longitudinal clinical endpoint validation (e.g., incident MACE, CKD progression, or mortality); unadjusted `eGFR` differences are explained by chronological age ($p = 0.923$ age-adjusted); heavy right-skewness in raw `Triglycerides` and `HbA1c` confounds Euclidean Silhouette null testing (though a $k=2$ component survives log transformation); complete-case morning fasting selection restricts generalizability to non-fasting outpatient encounters. While a medication-naive sensitivity analysis ($n = 608$, excluding diabetes, BP, and cholesterol medications) confirms cluster separation persists in unmedicated adults (unseen `hs-CRP` $6.95$ vs. $3.38\text{ mg/L}$, $p = 1.6 \times 10^{-7}$), explicit pharmacotherapy dose/duration adjustment was not modeled.

---

## 2. CRediT Author Contribution Statement

* **Krisen Jean Julien (Data Lead & Presentation Coordinator):** Conceptualization, Data Curation, Software (`src/data_curation_pipeline.R`), Validation (`metadata_data_curation_manifest.txt`), Project Administration (Presentation Planning & Scheduling), Video Production (Presentation Slides, Script Draft, Video Editing), Writing – Original Draft (Data Engineering Summary, `Team_Contributions/Data_Curation/`), Writing – Review & Editing.
* **Steven Ravary (Modelling Lead & Interface Lead):** Methodology (Leakage-Free Partitioning, 5-Fold CV, Baselines, Stability, Interpretability & Disparity Protocol), Software (`src/project_cluster/*.py`, CLI packaging, Interactive Streamlit Prototype), Formal Analysis (Clinical Baselines, k-Means, GMM, Autoencoder Benchmarking), Visualization, Deployment, Writing – Review & Editing.
* **Saada Hussein (Co-Writing Lead):** Project Administration, Investigation (Literature Synthesis), Writing – Original Draft & IEEE Manuscript Assembly, Writing – Review & Editing.
* **Fatemeh Bahmani (Co-Writing Lead):** Project Administration, Investigation (Literature Synthesis), Writing – Original Draft & IEEE Manuscript Assembly, Writing – Review & Editing.

*Repository Commit Attribution Note:* During initial technical prototyping and pipeline integration, code authored across the team—including Krisen Jean Julien's R data curation script (`src/data_curation_pipeline.R`) and validation manifest (`metadata_data_curation_manifest.txt`)—was consolidated and committed from Steven Ravary's GitHub account. Historical commits were not rewritten. Krisen Jean Julien has since committed his curation deliverables (the R script, manifest, README and Data Engineering Methodology Summary in `Team_Contributions/Data_Curation/`) and his CRediT update under his own account; `src/data_curation_pipeline.R` remains the copy the pipeline instructions run, and differs from his only in two comment lines. Per the instructor's guidance, not every member was required to commit to the repository; Saada Hussein and Fatemeh Bahmani's manuscript work was done outside it.

---

## 3. Generative AI Disclosure Statement

In compliance with McGill University and EXSU 500 academic integrity policies, generative AI tools (**Google Gemini** and **Anthropic Claude**) were used during software development, methodological auditing, and technical documentation preparation: Google Gemini assisted with code scaffolding, environment/Git debugging, CDC NHANES schema mapping, Streamlit UI implementation, and figure/documentation formatting; Anthropic Claude was used for critical peer review of statistical methodology, baseline selection, and manuscript framing, and drafted code and documentation revisions submitted as pull requests #1–#3 (marked `Co-Authored-By: Claude` in the commit history), which the authors reviewed, re-ran locally and merged. For the R data-curation script specifically, Google Gemini 1.5 Pro mapped CDC variable codes to descriptive headers, helped debug table merges, wrote the eGFR and blood-pressure code and drafted the metadata profiling, and Anthropic Claude (Sonnet 5.5) reviewed the script; see `Team_Contributions/Data_Curation/README_data_curation.md`. All data curation scripts, statistical formulas, neural network architectures, cross-validation runs, sensitivity checks, and empirical outputs were independently executed, verified, and audited locally by the authors, who retain full responsibility for all scientific claims, citations, and code in this repository.

---

## 4. License

This codebase is distributed under the **MIT License** (see [`LICENSE`](LICENSE)). Underlying NHANES survey datasets are public-domain works of the U.S. Federal Government (CDC/NCHS).

---

## 5. Reproducing the End-to-End Pipeline

### Prerequisites
* **R Environment:** R $\ge 4.4$ with package `nhanesA`; the reported curation run used R 4.6.1 and `nhanesA` 1.4.1 (logged in `metadata_data_curation_manifest.txt`).
* **Python Environment:** Python $\ge 3.11$ with [`uv`](https://docs.astral.sh/uv/) (recommended) or `venv` + `pip`.

### Step 1: Clone the Repository
```bash
git clone https://github.com/StRavary/EXSU500_Team_25.git
cd EXSU500_Team_25
```

### Step 2: Data Ingestion and Curation (R Environment)
Download the NHANES 2017–March 2020 components via `nhanesA`, compute 2021 CKD-EPI race-free eGFR and multi-reading blood pressure averages, and place the resulting matrix inside `data/`:
```bash
Rscript src/data_curation_pipeline.R
mkdir -p data && mv nhanes_phenotype_analytical_matrix.csv nhanes_phenotype_analytical_matrix.rds data/
```

### Step 3: Python Environment Setup
Using `uv` (recommended, reads `pyproject.toml` and `uv.lock`) or standard `venv` + `pip`:
```bash
# Option A: uv (recommended)
uv sync

# Option B: standard venv + pip
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Step 4: Execute the Modeling, Evaluation & Figure Pipeline
Run all stages together via the packaged CLI or individually from the repository root:
```bash
# Run the full 5-stage pipeline (prepare -> tune -> stability -> evaluate -> figures)
uv run cardiometabolic-pheno all

# Or execute individual stages in order:
uv run cardiometabolic-pheno prepare    # 1. Filter N=3,515 cohort, fetch CDC weights/outcomes, 70/30 split
uv run cardiometabolic-pheno tune       # 2. 5-fold CV tuning across k=2..6 (k-Means, GMM, Autoencoder)
uv run cardiometabolic-pheno stability  # 3. 100-bootstrap Jaccard & permutation null audits
uv run cardiometabolic-pheno evaluate   # 4. Clinical baselines, held-out CIs, confounding logreg & external validation
uv run cardiometabolic-pheno figures    # 5. Export 300-DPI IEEE publication figures into figures/
```

### Step 5: Run Unit Tests & Launch the Interactive Dashboard
```bash
# Verify statistical helpers, baselines, attribution, input validation & CLI
uv run pytest

# Launch the interactive Streamlit phenotyping & fairness dashboard locally
uv run cardiometabolic-pheno ui
```
*(If using a standard virtual environment instead of `uv`, omit `uv run` and invoke `cardiometabolic-pheno ...` or `pytest` directly.)*
