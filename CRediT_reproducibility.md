# Model Card, Governance, and Reproducibility Guide

**Repository:** [https://github.com/StRavary/EXSU500_Team_25](https://github.com/StRavary/EXSU500_Team_25)  
**Live Interactive Interface:** [https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/](https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/)  
**Course:** EXSU 500: Fundamentals of Artificial Intelligence in Medicine (Fall 2026)  
**Institution:** Department of Surgery, McGill University | Mila (Quebec AI Institute)

---

## 1. Model Card Summary (Best Model: Full-Covariance GMM, $k = 2$)

* **Intended Use:** Population-level epidemiological phenotyping, risk-profile characterization, and fairness auditing of unsupervised cardiometabolic endotypes in U.S. adults.
* **Out-of-Scope / Non-Clinical Use:** Course research prototype only. Not a cleared medical device or clinical decision-support tool; must not be used for individual patient diagnosis, triage, prognosis, or treatment selection.
* **Populations on Which It Should Not Be Used:**
  * Children and adolescents aged $< 20$ years (excluded from adult education eligibility and training domain).
  * Non-fasting clinical encounters (fasting triglycerides are strictly required).
  * Pregnant individuals, acutely ill or hospitalized inpatients, and patients with acute inflammatory states.
  * Non-U.S. populations or healthcare cohorts whose biomarker distributions and demographic structures diverge from the CDC NHANES U.S. civilian non-institutionalized sampling frame.
* **Training & Evaluation Cohorts:** NHANES 2017–March 2020 adult fasting subsample ($N = 3,515$; $n = 2,460$ training / $n = 1,055$ held-out test, stratified by age decile).
* **Primary Evaluation Metrics:** Out-of-fold and held-out Silhouette Coefficient (with 95% bootstrap CIs), Davies–Bouldin Index (with 95% bootstrap CIs), Bayesian Information Criterion (BIC), 100-bootstrap Hungarian-matched Jaccard stability, 100-iteration column-permutation null $p$-values, GMM posterior certainty/calibration against unseen clinical markers (`hs-CRP`, `eGFR`), Cramér's $V$, BH-FDR adjusted disparity tests, and NHANES complex survey-weighted prevalence (`WTSAFPRP` / `SDMVSTRA` / `SDMVPSU`).
* **Key Limitations:** Cross-sectional observational design precludes causal inference or longitudinal clinical endpoint validation (e.g., incident MACE or mortality); complete-case morning fasting selection introduces subsample selection effects relative to random outpatient encounters; medication use (e.g., statins, antihypertensives, insulin) is not explicitly conditioned out.

---

## 2. CRediT Author Contribution Statement

* **Krisen Jean Julien (Data Lead & Presentation Coordinator):** Conceptualization, Data Curation, Software (`src/data_curation_pipeline.R`), Validation (`metadata_data_curation_manifest.txt`), Project Administration (Presentation Planning & Scheduling), Writing – Original Draft (Data Engineering Summary).
* **Steven Ravary (Modelling Lead & Interface Lead):** Methodology (Leakage-Free Partitioning, 5-Fold CV, Stability, Interpretability & Disparity Protocol), Software (`src/project_cluster/*.py`, CLI packaging, Interactive Streamlit Prototype), Formal Analysis (k-Means, GMM, Autoencoder Benchmarking), Visualization, Deployment Planning, Writing – Review & Editing.
* **Saada Hussein (Co-Writing Lead):** Project Administration, Investigation (Literature Synthesis), Writing – Original Draft & IEEE Manuscript Assembly, Writing – Review & Editing.
* **Fatemeh Bahmani (Co-Writing Lead):** Project Administration, Investigation (Literature Synthesis), Writing – Original Draft & IEEE Manuscript Assembly, Writing – Review & Editing.

---

## 3. Generative AI Disclosure Statement

In compliance with McGill University and EXSU 500 academic integrity policies, generative AI tools (Google Gemini) were used during software development and manuscript preparation for code scaffolding, debugging environment and Git workflows, mapping CDC NHANES variable schemas, and refining technical documentation. All data curation scripts, statistical formulas, neural network architectures, cross-validation runs, interpretability diagnostics, and empirical outputs were independently executed, verified, and audited locally by the authors, who retain full responsibility for all scientific claims, citations, and code in this repository.

---

## 4. License

This codebase is distributed under the **MIT License** (see [`LICENSE`](LICENSE)). Underlying NHANES survey datasets are public-domain works of the U.S. Federal Government (CDC/NCHS).

---

## 5. Reproducing the End-to-End Pipeline

### Prerequisites
* **R Environment:** R $\ge 4.4$ with package `nhanesA` (v1.4.1 logged in `metadata_data_curation_manifest.txt`).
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
Run all stages together via the packaged CLI or individually:
```bash
# Run the full 5-stage pipeline (prepare -> tune -> stability -> evaluate -> figures)
uv run cardiometabolic-pheno all

# Or execute individual stages in order:
uv run cardiometabolic-pheno prepare    # 1. Filter N=3,515 cohort, fetch CDC survey weights, 70/30 split
uv run cardiometabolic-pheno tune       # 2. 5-fold CV tuning across k=2..6 (k-Means, GMM, Autoencoder)
uv run cardiometabolic-pheno stability  # 3. 100-bootstrap Jaccard stability & 100-permutation null audit
uv run cardiometabolic-pheno evaluate   # 4. Held-out test evaluation (n=1,055), interpretability & FDR disparities
uv run cardiometabolic-pheno figures    # 5. Export 300-DPI IEEE publication figures into figures/
```

### Step 5: Run Unit Tests & Launch the Interactive Dashboard
```bash
# Verify statistical helpers, interpretability attribution, input validation & CLI
uv run pytest

# Launch the interactive Streamlit phenotyping & fairness dashboard
uv run cardiometabolic-pheno ui
```
*(If using a standard virtual environment instead of `uv`, omit `uv run` and invoke `cardiometabolic-pheno ...` or `pytest` directly.)*
