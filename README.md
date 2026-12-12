# Data-Driven Cardiometabolic Phenotyping vs. Sociodemographic Confounding

**Repository:** [https://github.com/StRavary/EXSU500_Team_25](https://github.com/StRavary/EXSU500_Team_25)  
**Problem Class:** Unsupervised Clustering & Clinical Phenotyping  
**Dataset:** CDC NHANES (2017–March 2020 Pre-Pandemic Cycle)  
**Course:** EXSU 500: Fundamentals of Artificial Intelligence in Medicine (Fall 2026)  
**Institution:** Department of Surgery, McGill University  
**Repository Access:** Graded academic repository (Read access granted to course staff `@AHooshiar` and teaching assistants)  
**Live Interactive Interface:** [https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/](https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/) *(publicly accessible without login; also runnable locally via `uv run cardiometabolic-pheno ui`)*

> **Research Question:** *Do data-driven cardiometabolic phenotypes discovered in NHANES capture distinct physiological endotypes beyond simple clinical threshold rules, or do they primarily reproduce demographic and socioeconomic stratification?*

---

## 1. Project Overview and Task Definition

Cardiometabolic diseases—including type 2 diabetes mellitus, dyslipidemia, and arterial hypertension—are routinely evaluated using isolated clinical cutoffs (such as `HbA1c ≥ 6.5%` or `BMI ≥ 30 kg/m²`) or composite rule sets (such as NCEP ATP III Metabolic Syndrome). This project benchmarks unsupervised clustering models (`k-Means`, full-covariance `GMM`, and a PyTorch `Autoencoder`) against **clinical threshold baselines** and **single continuous biomarkers** on six continuous physiological biomarkers, audits model stability, skewness sensitivity, interpretability, and external clinical validity on unseen NHANES diagnoses and biomarkers, and tests demographic confounding directly via train-fitted demographics-only logistic regression and Benjamini–Hochberg FDR-corrected disparity tests.

### Problem Formulation
* **Task Type:** Unsupervised clustering and clinical phenotyping.
* **Input Feature Space (6 Biomarkers):** Glycated Hemoglobin (`HbA1c_Percent`, %), Serum Triglycerides (`Triglycerides`, mg/dL), Total Cholesterol (`Total_Cholesterol`, mg/dL), High-Density Lipoprotein Cholesterol (`HDL_Cholesterol`, mg/dL), Body Mass Index (`BMI`, kg/m²), and Mean Systolic Blood Pressure (`Systolic_BP`, mmHg).
* **Held-Out Clinical Validation Markers & Unseen Diagnoses:** `eGFR`, `Inflammation_CRP`, `Diastolic_BP`, `LDL_Cholesterol`, plus unseen CDC NHANES clinical questionnaire diagnoses (`DIQ010` doctor-diagnosed diabetes, `BPQ020` hypertension, `MCQ160B–F` CVD history) and medication flags (`DIQ050`/`DIQ070`, `BPQ050A`, `BPQ100D`).
* **Downstream Confounding & Fairness Evaluation:** Demographics-only logistic regression (held-out AUROC & McFadden pseudo-$R^2$), Pearson's $\chi^2$ / bias-corrected Cramér's $V$ ($V^2$), Kruskal–Wallis $H$ ($\epsilon^2 = H/(n-1)$), BH-FDR correction, and NHANES complex survey weighting (`WTSAFPRP`/`SDMVSTRA`/`SDMVPSU`).

---

## 2. Dataset Provenance and Analytical Domain

Data are extracted from the public-domain **CDC/NCHS NHANES 2017–March 2020 Pre-Pandemic Cycle** ($15,560$ total participants; no DUA or credentialed access required). To avoid imputation artifacts from survey eligibility rules (`DMDEDUC2` collected for adults $\ge 20$ years, $n = 9,232$; fasting lipids collected in the morning subsample, $n = 4,650$), the analytical cohort is restricted to adults aged $\ge 20$ years with complete 6-biomarker fasting panels (**$N = 3,515$**).

---

## 3. Modelling Strategy and Leakage-Free Splits

* **Non-Optional Clinical Rule Baselines (Sec. 5.1):**
  1. **Single-Feature ADA Rule:** `HbA1c ≥ 6.5%`
  2. **Single-Feature WHO Rule:** `BMI ≥ 30 kg/m²`
  3. **Composite Guideline Rule:** `NCEP ATP III Metabolic Syndrome (≥ 3 of 5 criteria)` using waist circumference, triglycerides/lipid meds, sex-specific HDL, BP/BP meds, and fasting glucose/diabetes meds.
* **Unsupervised Models Compared:**
  1. **Euclidean `k-Means`:** `k-means++`, `n_init=50`.
  2. **Classical Probabilistic `GMM`:** Full-covariance EM (`n_init=20`, `reg_covar=1e-5`), plus a log-transformed (`Triglycerides`, `HbA1c`) skewness sensitivity check and $k=1$ vs. $k=2$ BIC audit.
  3. **Deep `Undercomplete Autoencoder`:** PyTorch (`6 -> 16 -> 8 -> d -> 8 -> 16 -> 6`, `LayerNorm`, `SiLU`, `AdamW`, $d \in \{2, 3\}$, 5 seeds `42–46`) + latent k-Means.
* **Leakage-Free Train / Validation / Test Protocol:** Stratified 70/30 split by age deciles (`n = 2,460` training + **5-fold stratified CV validation** / `n = 1,055` locked held-out test). Z-score scaling, cluster label orientation (`C0` vs. `C1`), hyperparameter tuning, stability/null audits, and the demographics-only confounding logistic regression are fitted strictly inside the training partition.

---

## 4. Empirical Results Summary

*(Complete statistical tables, Wilson/Woolf 95% CIs, paired single-biomarker AUROCs, log-GMM sensitivity, and figures are in [`docs/results_and_findings.md`](docs/results_and_findings.md).)*

### A. Training/Validation Stability & Permutation Null Benchmarks (`n = 2,460`)

| Model Family | Selected Config | 5-Fold Val Silhouette | Bootstrap Jaccard (100x) | Resamples $\ge 0.75$ | High-Risk `C1` Jaccard (% $\ge 0.75$) | Perm Null $p$ (6D Sil) | Perm Null $p$ (BIC covariance check) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **k-Means** | `k = 2, n_init = 50` | $0.1764 \pm 0.0167$ | $0.8824 \pm 0.1357$ *(95% CI: `[0.29, 0.98]`)* | 94.0% | `0.8642` (95%; 2.5th pct `0.01`) | **0.0396** | — |
| **GMM** | `k = 2, cov = full` | $0.2633 \pm 0.0038$ | **$0.9349 \pm 0.0384$** *(95% CI: `[0.84, 0.99]`)* | **100.0%** | **`0.8964`** (98%; 2.5th pct `0.76`) | 0.6436 *(heavy-tail confound)* | $p \le 0.01$ (`1/101`, `35,544` vs. `37,893`) |
| **Autoencoder** | `k = 2, dim = 2` | $0.6131 \pm 0.1528$ *(latent)* | $0.3955 \pm 0.1169$ | 1.0% | `0.3348` (0%) | 0.9109 *(2D: 0.9802)* | — |

### B. Held-Out Test Benchmarks: Clinical Baselines vs. Unsupervised Models (`n = 1,055`)

| Model / Clinical Baseline (Operating Rule) | Test 6D Silhouette [95% CI] ($\uparrow$) | Test Davies–Bouldin [95% CI] ($\downarrow$) | Test Counts | Unseen Dx Diabetes OR [95% CI] | Unseen `hs-CRP ≥ 3` OR [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline: `HbA1c ≥ 6.5%` (ADA)** | **0.2606** [0.2340, 0.2931] | **1.8020** [1.6305, 1.9781] | `896 / 159` | **57.51** [36.05, 91.75] | 2.26 [1.61, 3.18] |
| **Baseline: `BMI ≥ 30` (WHO)** | 0.1398 [0.1279, 0.1539] | 2.3528 [2.2300, 2.5015] | `604 / 451` | 2.18 [1.57, 3.03] | **5.65** [4.31, 7.42] |
| **Baseline: `NCEP ATP III MetS (≥ 3/5)`** | 0.0952 [0.0812, 0.1113] | 2.7219 [2.5210, 2.9429] | `513 / 542` | 7.33 [4.72, 11.39] | 2.58 [1.99, 3.35] |
| **k-Means (`k = 2`, nearest centroid)** | 0.1770 [0.1652, 0.1925] | 1.9960 [1.9082, 2.0942] | `566 / 489` | 7.76 [5.11, 11.78] | 4.94 [3.77, 6.48] |
| **GMM (`k = 2`, MAP `P ≥ 0.50`)** | 0.2566 [0.2365, 0.2835] | 2.1993 [2.0493, 2.3452] | `832 / 223` | 11.79 [8.19, 16.99] | 2.76 [2.04, 3.73] |
| **Autoencoder (`k = 2, 2D`)** | 0.1072 [0.0965, 0.1192] | 2.6810 [2.4961, 2.8648] | `579 / 476` | — | — |

### C. Key Honest Takeaways
* **Unsupervised Models Rediscover Clinical Thresholds Rather Than Outperforming Them:** Paired bootstrap tests confirm `GMM (k=2)` ties the 1-line `HbA1c ≥ 6.5%` rule in 6D Silhouette ($\Delta = -0.0040, p = 0.7508$; `ARI = 0.5044`), and paired AUROC comparisons show **single continuous biomarkers outperform `GMM P(C1 | x)` on every individual unseen diagnosis** (`HbA1c` vs. `GMM` for `DIQ010` diabetes: `0.9264` vs. `0.8657`, paired $p = 0.004$; `BMI` vs. `GMM` for `hs-CRP ≥ 3`: `0.7664` vs. `0.7015`, $p = 0.004$; `Systolic BP` vs. `GMM` for `BPQ020` hypertension: `0.7198` vs. `0.6404`, $p = 0.004$).
* **Skewness & Log-Transform Sensitivity (post hoc):** Comparing $k=1$ vs. $k=2$ BIC on real data shows over half of raw GMM's BIC gain reflects heavy-tailed skewness (`Train ΔBIC`: `+5,149` raw vs. `+1,982` after `log(TG, HbA1c)`), yet a $k=2$ partition still survives log transformation (`Test ΔBIC = +780`, `ARI = 0.3759` with raw GMM, `DIQ010` AUROC `0.8942`, `hs-CRP` AUROC `0.7308`). This check was added after the primary results; the raw-standardized GMM selected on training CV stays the primary model, since switching on these test AUROCs would be model selection on the test set.
* **Covariate-Adjusted & Medication-Naive External Validity:** Unadjusted `eGFR` separation for GMM (`p = 0.041`) fails BH-FDR (`q = 0.0548`) and **vanishes after age adjustment (`p = 0.923`)**; conversely, **unseen `log1p(hs-CRP)` elevation persists after adjusting for BMI and Age** (`GMM` $p = 0.0136$; `k-Means` $p = 5.3 \times 10^{-5}$) and remains strongly elevated in **medication-naive adults (`n = 608`)** (`GMM`: `6.95 vs. 3.38 mg/L`, $p = 1.6 \times 10^{-7}$; `k-Means`: `5.61 vs. 2.85 mg/L`, $p = 5.5 \times 10^{-26}$).
* **Direct Confounding Audit:** Demographics-only logistic regression (SES, race, sex) achieves held-out **AUROC = `0.5992 [0.5554, 0.6387]`** (pseudo-$R^2 = 2.0\%$) for `GMM C1` and **`0.6144`** ($2.8\%$) for `k-Means C1` (`0.6316` / `0.6292` including Age). Without age, the clusters are about as demographically predictable as the clinical rules (`NCEP ATP III MetS` `0.5971`, `HbA1c ≥ 6.5%` `0.5652`); the rules' higher all-demographics AUROCs come from age. Biological clusters are **not** demographic proxies, though significant BH-FDR gradients ($q < 0.05$) persist across education ($V^2 = 2.9\%$), income ($\epsilon^2 = 1.0\%$), and race/ethnicity ($V^2 = 0.8\%$).
* **ATP III Comparison Caveat:** ATP III counts BP, lipid and diabetes medication as criteria, and NHANES asks about BP/diabetes medication only after a "yes" to the diagnosis question, so ATP III's hypertension and diabetes odds ratios are partly built in. Without medication terms, ATP III's hypertension OR falls from `8.86` to `2.94 [2.28, 3.80]` and its CVD OR from `3.53` to `2.44 [1.70, 3.52]`, overlapping `GMM C1` (`2.52`, `1.91`) and `k-Means C1` (`2.82`, `1.97`).
* **Approximate Survey-Weighted Prevalence (`N = 3,515` analytical cohort; variance from cohort rows only, no reweighting for complete-case exclusion):** **`16.14% ± 1.29%`** (`95%` CI: `13.61%–18.66%`) for `GMM C1`, **`40.19% ± 1.60%`** for `k-Means C1`, and **`43.94% ± 1.51%`** for `NCEP ATP III MetS`.

---

## 5. How to Obtain the Data & Reproduce Results

No raw NHANES datasets or large model weights ($>100\text{ MB}$) are committed to this repository.

```bash
# 1. Clone the repository
git clone https://github.com/StRavary/EXSU500_Team_25.git
cd EXSU500_Team_25

# 2. Download & curate CDC NHANES 2017–March 2020 directly from CDC via R (nhanesA)
#    (curation run logged with R 4.6.1 and nhanesA 1.4.1; author's documentation in Team_Contributions/Data_Curation/)
Rscript src/data_curation_pipeline.R
mkdir -p data && mv nhanes_phenotype_analytical_matrix.csv nhanes_phenotype_analytical_matrix.rds data/

# 3. Install pinned CPU-only Python environment (uv recommended, or pip install -r requirements.txt && pip install -e .)
uv sync

# 4. Run the full 5-stage pipeline (cohort prep -> 5-fold CV -> stability/null -> held-out test -> figures)
uv run cardiometabolic-pheno all

# 5. Run automated unit tests & launch the interactive Streamlit dashboard
uv run pytest
uv run cardiometabolic-pheno ui
```

---

## 6. Repository Structure

```text
EXSU500_Team_25/
├── README.md                                   <- Project overview, methodology, headline results & quickstart
├── CRediT_reproducibility.md                   <- Model card, CRediT author roles, AI disclosure, license & detailed guide
├── LICENSE                                     <- MIT License
├── pyproject.toml                              <- Python package & CLI metadata (`cardiometabolic-pheno`)
├── uv.lock                                     <- Deterministic lockfile for `uv sync`
├── requirements.txt                            <- Portable CPU-only pinned Python dependencies
├── metadata_data_curation_manifest.txt         <- Automated R curation log, missingness & range audit
├── docs/
│   └── results_and_findings.md                 <- Complete empirical technical report & statistical tables
├── figures/                                    <- 300-DPI IEEE publication figures (generated by stage 05)
├── deploy_bundle/                              <- Lightweight zero-PHI fitted models & aggregate CSVs for public UI
├── tests/
│   └── test_pipeline.py                        <- Automated unit & smoke tests (15 pytest tests)
├── Team_Contributions/                         <- Files committed by individual team members under their own accounts
│   ├── Instructions.md                         <- Where team members drop their contributed files
│   └── Data_Curation/                          <- Krisen Jean Julien's data-curation deliverables
│       ├── README_data_curation.md             <- What the R script does, software versions, data source, AI use
│       ├── data_curation_pipeline.R            <- Author's copy of src/data_curation_pipeline.R (same code; comments differ)
│       ├── metadata_data_curation_manifest.txt <- Curation log (identical to the root copy)
│       └── Data Engineering Methodology Summary.docx <- Full data-engineering methodology write-up
├── data/                                       <- Local data directory (git-ignored; generated by R/prepare scripts)
├── artifacts/                                  <- Local pipeline outputs (git-ignored; generated by stages 01–04)
└── src/
    ├── data_curation_pipeline.R                <- R script for CDC NHANES download, 2021 CKD-EPI eGFR & export
    └── project_cluster/
        ├── __init__.py
        ├── 01_prepare_cohort.py                <- Adult fasting filter (N=3,515), CDC weights/outcomes, 70/30 split
        ├── 02_train_and_tune.py                <- 5-fold CV tuning across k=2..6 (k-Means, GMM, Autoencoder)
        ├── 03_stability_and_null.py            <- 100-bootstrap Jaccard, Silhouette & GMM BIC permutation nulls
        ├── 04_evaluate_test_and_disparities.py <- Clinical baselines, paired AUROCs, log-GMM sensitivity & external checks
        ├── 05_generate_figures.py              <- Export 4 static 300-DPI IEEE figures into figures/
        ├── cli.py                              <- Unified CLI entry point (`cardiometabolic-pheno`)
        └── app.py                              <- Interactive Streamlit phenotyping, interpretability & fairness dashboard
```

---

## 7. Governance, Model Card & References

Full details on the **Model Card** (including excluded populations), **CRediT Author Contributions**, **Generative AI Disclosure**, and **MIT License** are documented in [`CRediT_reproducibility.md`](CRediT_reproducibility.md).

### Key References
1. Centers for Disease Control and Prevention (CDC), National Center for Health Statistics (NCHS). *National Health and Nutrition Examination Survey Data (NHANES 2017–March 2020 Pre-Pandemic Cycle)*. Hyattsville, MD: U.S. Department of Health and Human Services, 2021.
2. L. A. Inker et al., "New Creatinine- and Cystatin C–Based Equations to Estimate GFR without Race," *New England Journal of Medicine*, vol. 385, no. 19, pp. 1737–1749, 2021.
3. S. M. Grundy et al., "Diagnosis and Management of the Metabolic Syndrome (NCEP ATP III)," *Circulation*, vol. 112, no. 17, pp. 2735–2752, 2005.
4. C. Hennig, "Cluster-wise assessment of cluster stability," *Computational Statistics & Data Analysis*, vol. 52, no. 1, pp. 258–271, 2007.
5. Y. Benjamini and Y. Hochberg, "Controlling the False Discovery Rate," *Journal of the Royal Statistical Society: Series B*, vol. 57, no. 1, pp. 289–300, 1995.
