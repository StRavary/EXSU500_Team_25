# Data-Driven Cardiometabolic Phenotyping vs. Sociodemographic Confounding

**Repository:** [https://github.com/StRavary/EXSU500_Team_25](https://github.com/StRavary/EXSU500_Team_25)  
**Problem Class:** Unsupervised Clustering & Clinical Phenotyping  
**Dataset:** CDC NHANES (2017–March 2020 Pre-Pandemic Cycle)  
**Course:** EXSU 500: Fundamentals of Artificial Intelligence in Medicine (Fall 2026)  
**Institution:** Department of Surgery, McGill University | Mila (Quebec AI Institute)  
**Repository Access:** Graded academic repository (Read access granted to course staff `@AHooshiar` and teaching assistants)  
**Live Interactive Interface:** [https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/](https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/) *(publicly accessible without login; also runnable locally via `uv run cardiometabolic-pheno ui`)*

> **Research Question:** *Do data-driven cardiometabolic phenotypes discovered in NHANES capture distinct physiological endotypes, or do they primarily reproduce demographic and socioeconomic stratification?*

---

## 1. Project Overview and Task Definition

Cardiometabolic diseases—including type 2 diabetes mellitus, dyslipidemia, and arterial hypertension—are routinely evaluated using isolated clinical cutoffs (such as single fasting glucose or systolic blood pressure thresholds). While convenient, univariate thresholds obscure multi-system physiological interactions across glycemic, lipid, adiposity, and hemodynamic pathways.

This project formulates an unsupervised machine learning pipeline to identify latent cardiometabolic risk endotypes from six continuous physiological biomarkers, quantifies model stability and interpretability, validates phenotypes against unseen clinical biomarkers, and tests whether cluster membership diverges across social determinants of health (race/ethnicity, adult educational attainment, and family income-to-poverty ratio).

### Problem Formulation
* **Task Type:** Unsupervised clustering and clinical phenotyping.
* **Input Feature Space (6 Biomarkers):** Glycated Hemoglobin (`HbA1c_Percent`, %), Serum Triglycerides (`Triglycerides`, mg/dL), Total Cholesterol (`Total_Cholesterol`, mg/dL), High-Density Lipoprotein Cholesterol (`HDL_Cholesterol`, mg/dL), Body Mass Index (`BMI`, kg/m²), and Mean Systolic Blood Pressure (`Systolic_BP`, mmHg).
* **Held-Out Clinical Reference Markers:** Estimated Glomerular Filtration Rate (`eGFR`, mL/min/1.73m²), High-Sensitivity C-Reactive Protein (`Inflammation_CRP`, mg/L), Mean Diastolic Blood Pressure (`Diastolic_BP`, mmHg), and LDL Cholesterol (`LDL_Cholesterol`, mg/dL).
* **Downstream Hypothesis Testing:** Statistical evaluation of demographic and socioeconomic divergence across phenotypes using Pearson's $\chi^2$ tests, bias-corrected Cramér's $V$, Kruskal–Wallis tests, and Benjamini–Hochberg False Discovery Rate (FDR) correction, complemented by NHANES complex survey-weighted sensitivity analyses.

---

## 2. Dataset Provenance and Analytical Domain

### Source Dataset
Data are extracted from the National Health and Nutrition Examination Survey (NHANES) 2017 to March 2020 pre-pandemic release, administered by the National Center for Health Statistics (NCHS) at the Centers for Disease Control and Prevention (CDC). The raw cycle encompasses 15,560 participants across Demographics, Examination, and Laboratory modules.

* **NHANES Source Cycle:** 2017 to March 2020 Pre-Pandemic Examination Data
* **Data Custodian:** CDC / NCHS (Hyattsville, MD, USA)
* **License & Access:** Open-access public domain data; no credentialed access or data use agreement required.

### Analytical Domain & Missingness Handling
Clustering directly across all 15,560 records introduces severe structural distortion due to NHANES survey eligibility rules:
1. **Educational Attainment (`DMDEDUC2`):** Collected strictly for adults aged $\ge 20$ years ($n = 9,232$). Missingness in younger participants reflects survey eligibility rather than nonresponse.
2. **Fasting Lipid Panel (`LBXTR`, `LBDLDL`):** Collected strictly in the morning fasting subsample ($n = 4,650$), representing planned subsample missingness by design.

To prevent synthetic cluster artifacts from whole-table imputation, the analytical cohort is restricted to adults aged $\ge 20$ years with complete observations across all six clustering biomarkers, yielding an uncompromised cohort of **$N = 3,515$** participants. Non-informative survey codes (`"Don't Know"`, `"Refused"`) in `Education_Level` are recoded to `NaN` for downstream disparity testing.

### Feature Schema and Transformation Dictionary

| Variable Name | Concept / Measurement | NHANES Source / Code | Analytical Role |
| :--- | :--- | :--- | :--- |
| **`ID`** | Participant Sequence Token | `SEQN` | Relational primary key |
| **`HbA1c_Percent`** | Glycohemoglobin (%) | `P_GHB` (`LBXGH`) | Clustering feature |
| **`Triglycerides`** | Serum Triglycerides (mg/dL) | `P_TRIGLY` (`LBXTR`) | Clustering feature |
| **`Total_Cholesterol`** | Total Serum Cholesterol (mg/dL) | `P_TCHOL` (`LBXTC`) | Clustering feature |
| **`HDL_Cholesterol`** | High-Density Lipoprotein (mg/dL) | `P_HDL` (`LBDHDD`) | Clustering feature |
| **`BMI`** | Body Mass Index (kg/m²) | `P_BMX` (`BMXBMI`) | Clustering feature |
| **`Systolic_BP`** | Mean Systolic Blood Pressure (mmHg) | Engineered from `P_BPXO` | Clustering feature |
| **`Diastolic_BP`** | Mean Diastolic Blood Pressure (mmHg) | Engineered from `P_BPXO` | Clinical validation reference |
| **`eGFR`** | Renal Function (mL/min/1.73m²) | Engineered via 2021 CKD-EPI | Clinical validation reference |
| **`Inflammation_CRP`** | High-Sensitivity CRP (mg/L) | `P_HSCRP` (`LBXHSCRP`) | Clinical validation reference |
| **`LDL_Cholesterol`** | Low-Density Lipoprotein (mg/dL) | `P_TRIGLY` (`LBDLDL`) | Clinical validation reference |
| **`Age_Years`** | Participant Age at Exam | `P_DEMO` (`RIDAGEYR`) | Stratification / Splitting |
| **`Gender`** | Categorized Biological Sex | `P_DEMO` (`RIAGENDR`) | Demographic covariate |
| **`Race_Ethnicity`** | Self-Reported Ethno-Racial Origin | `P_DEMO` (`RIDRETH3`) | Sociodemographic disparity test |
| **`Education_Level`** | Adult Attainment (5 levels) | `P_DEMO` (`DMDEDUC2`) | Sociodemographic disparity test |
| **`Income_Poverty_Ratio`** | Family Income-to-Poverty Ratio | `P_DEMO` (`INDFMPIR`) | Sociodemographic disparity test |
| **`WTSAFPRP` / `SDMVSTRA` / `SDMVPSU`** | Fasting Subsample Weight, Stratum & PSU | `P_TRIGLY` & `P_DEMO` | Survey-weighted sensitivity analysis |

* **Blood Pressure Standardization:** `Systolic_BP` and `Diastolic_BP` are computed as row-wise means across up to three consecutive oscillometric readings (`BPXOSY1–3`, `BPXODI1–3`) to reduce single-measurement noise.
* **Race-Free Renal Filtration:** `eGFR` is calculated using the 2021 CKD-EPI Creatinine equation without race coefficients.

---

## 3. Modelling Strategy and Leakage-Free Protocol

### Model Families Under Comparison
Three distinct unsupervised learning paradigms are benchmarked under identical partitioning and validation rules:
1. **Baseline Floor (`k-Means`):** Euclidean k-Means with `k-means++` initialization across 50 random restarts (`n_init=50`), establishing a spherical partitioning baseline.
2. **Classical Probabilistic Model (`GMM`):** Full-covariance Gaussian Mixture Models (`covariance_type="full"`, `n_init=20`) fitted via Expectation-Maximization to capture ellipsoidal biomarker correlations and soft posterior assignment probabilities.
3. **Deep Representation Learning (`Undercomplete Autoencoder`):** A symmetric PyTorch neural network (`6 -> 16 -> 8 -> d -> 8 -> 16 -> 6` with `LayerNorm`, `SiLU` activations, and `AdamW` weight decay) compressing the 6 biomarkers into a low-dimensional latent manifold ($d \in \{2, 3\}$), followed by latent k-Means clustering across 5 initialization seeds (`42–46`).

### Partitioning, Validation, and Leakage Controls
* **Stratified 70/30 Split:** The $N = 3,515$ cohort is partitioned into a **Training Set ($70\%$, $n = 2,460$)** and a **Held-Out Test Set ($30\%$, $n = 1,055$)** stratified across age deciles (`random_state=42`).
* **Strict Normalization & Orientation Isolation:** Z-score standardization (`StandardScaler`) and cluster label orientation (`C0` vs. `C1` by mean training HbA1c) are fitted exclusively on the training partition ($n = 2,460$) and applied frozen to the held-out test set.
* **5-Fold Cross-Validation ($k \in \{2, 3, 4, 5, 6\}$):** Cluster granularity and autoencoder bottleneck dimensions are tuned strictly within the training set using out-of-fold Silhouette Coefficient, Davies–Bouldin Index, and Bayesian Information Criterion (BIC).
* **Stability, Null & Uncertainty Audits:** Training robustness is audited via 100 non-parametric bootstrap resamples (Hungarian-matched Jaccard similarity) and 100 column-wise feature-permutation null trials; held-out test metrics include 300-bootstrap 95% confidence intervals.

---

## 4. Empirical Results Summary

*(Full technical tables and clinical interpretation are documented in [`docs/results_and_findings.md`](docs/results_and_findings.md).)*

### A. Training-Set Tuning, Stability & Permutation Null Benchmarks (`n = 2,460`)
Across $k \in \{2, 3, 4, 5, 6\}$, `k = 2` maximizes out-of-fold geometric Silhouette separation across all three model families, while `GMM` achieves its minimum Bayesian Information Criterion at `k = 3` (`BIC = 7383.57`). Training-set robustness audits demonstrate high stability for `GMM` (`Jaccard = 0.9349`) and `k-Means` (`Jaccard = 0.8824`), whereas the `Autoencoder` suffers from severe initialization variance (`pairwise ARI = 0.0781 +/- 0.1757`, `Jaccard = 0.3955`) and fails to beat column-permuted random noise (`p = 0.9109` ambient / `p = 0.9802` latent):

| Model Family | Selected Config | 5-Fold Val Silhouette | Bootstrap Jaccard (100x) | Permutation Null $p$-value |
| :--- | :--- | :---: | :---: | :---: |
| **k-Means (Baseline)** | `k = 2, n_init = 50` | $0.1764 \pm 0.0167$ | **$0.8824 \pm 0.1357$** | **$0.0396$** |
| **GMM (Classical ML)** | `k = 2, cov = full` | $0.2633 \pm 0.0038$ | **$0.9349 \pm 0.0384$** | $0.6436$ |
| **Autoencoder (Deep)** | `k = 2, bottleneck = 2D` | $0.6131 \pm 0.1528$ *(latent)* | $0.3955 \pm 0.1169$ | $0.9109$ *(6D)* / $0.9802$ *(2D)* |

### B. Held-Out Test Set Performance (with 95% Bootstrap CIs) & External Clinical Validity (`n = 1,055`)
When applied once to the untouched held-out test set ($n = 1,055$), both `k-Means (k = 2)` and `GMM (k = 2)` stratify patients into clinically distinct cardiometabolic endotypes that generalize to **unseen clinical validation biomarkers** (`eGFR`, `Inflammation_CRP`, and `Diastolic_BP`):

| Model | Test Ambient 6D Silhouette [95% CI] ($\uparrow$) | Test Davies–Bouldin [95% CI] ($\downarrow$) | Test Cluster Counts | High-Risk Phenotype (`C1`) Profile vs. Low-Risk (`C0`) |
| :--- | :---: | :---: | :---: | :--- |
| **k-Means (`k = 2`)** | 0.1770 [0.1652, 0.1908] | **1.9960** [1.9105, 2.0928] | `C0: 566` / `C1: 489` | Higher HbA1c ($6.40\%$ vs. $5.45\%$), TG ($140.9$ vs. $80.8$), BMI ($34.8$ vs. $26.0$), SBP ($129.5$ vs. $119.8$), CRP ($6.02$ vs. $2.74\text{ mg/L}$, $p = 1.1 \times 10^{-43}$), lower HDL ($43.7$ vs. $60.6$) and eGFR ($98.5$ vs. $104.0$, $p = 0.0012$). |
| **GMM (`k = 2`)** | **0.2566** [0.2382, 0.2837] | 2.1993 [2.0514, 2.3364] | `C0: 832` / `C1: 223` | Overt dysglycemia (`HbA1c` $7.22\%$ vs. $5.54\%$, $p = 3.6 \times 10^{-44}$), hypertriglyceridemia ($183.1$ vs. $88.7$, $p = 5.3 \times 10^{-44}$), obesity (`BMI` $35.0$ vs. $28.8$), elevated CRP ($6.80$ vs. $3.58$, $p = 2.2 \times 10^{-13}$), lower eGFR ($97.6$ vs. $102.5$, $p = 0.041$). |
| **GMM (`k = 3`, BIC opt)** | 0.1155 [0.1027, 0.1322] | 2.2480 [2.1022, 2.4431] | `526 / 428 / 101` | Achieves lowest test BIC (`15260.00` vs. `15435.61` for `k = 2`), isolating a severe cardiometabolic tail (`n = 101`). |
| **Autoencoder (`k = 2, 2D`)** | 0.1072 [0.0986, 0.1202] | 2.6810 [2.4952, 2.8635] | `C0: 579` / `C1: 476` | Latent 2D Silhouette `0.3161 [0.2990, 0.3327]`; near-zero agreement with k-Means (`ARI = 0.0109`) and GMM (`ARI = -0.0036`). |

### C. Model Interpretability & Posterior Calibration (`n = 1,055`)
* **Biomarker Attribution:** Model-native mean-neutralization attribution for `GMM (k = 2)` reveals that high-risk endotype assignment is driven primarily by **HbA1c** (mean $|\Delta P(C_1)| = 10.25\%$; mean shift in `C1`: $+41.40\%$) and **Triglycerides** ($7.99\%$; $+30.59\%$ in `C1`), followed by **BMI** ($3.19\%$) and **HDL Cholesterol** ($2.21\%$). In contrast, exact squared-distance margin decomposition confirms `k-Means (k = 2)` is driven primarily by **BMI** ($1.87$) and **HDL Cholesterol** ($1.59$).
* **Posterior Certainty & Clinical Calibration:** **$85.12\%$** of held-out adults receive high-confidence GMM assignments ($P \ge 0.90$ or $P \le 0.10$; mean Shannon entropy $= 0.1831$ bits), with only $8.15\%$ in the borderline $0.20–0.80$ band. Moving from the lowest (`0.00–0.20`) to highest (`0.80–1.00`) posterior band corresponds to a sharp rise in diabetic-range dysglycemia (`HbA1c` $\ge 6.5\%$: $1.66\% \to 62.50\%$), elevated unseen systemic inflammation (`hs-CRP` $\ge 3.0\text{ mg/L}$: $32.14\% \to 55.43\%$), and reduced unseen renal filtration (`eGFR`: $102.96 \to 96.80\text{ mL/min/1.73m}^2$).

### D. Sociodemographic Disparity Audits (BH-FDR Corrected) & Survey Weighting (`n = 1,055`)
* **Clinical Endotypes vs. Confounding:** Physiological effect sizes (`BMI` $H = 401.5$, `HDL` $H = 384.0$, `HbA1c` $H = 226.3$, `Triglycerides` $H = 208.9$) are an order of magnitude larger than sociodemographic associations, confirming that clusters capture genuine biological pathology rather than merely proxying demographics.
* **Statistically Significant Social Gradients (BH-FDR $q < 0.05$):** Despite modest effect sizes, both `k-Means (k = 2)` and `GMM (k = 2)` exhibit statistically significant disparities after Benjamini–Hochberg FDR correction across `Education_Level` (`Cramér's V = 0.1546`, $q = 3.6 \times 10^{-5}$ for k-Means; `V = 0.1716`, $q = 2.3 \times 10^{-6}$ for GMM), `Income_Poverty_Ratio` ($q = 0.0012$ / $q = 0.0043$), and `Race_Ethnicity` (`V = 0.0987`, $q = 0.0115$ / `V = 0.0907`, $q = 0.0222$).
* **Nationally Representative Weighted Prevalence (`WTSAFPRP` / `SDMVSTRA` / `SDMVPSU`):** Incorporating NHANES fasting subsample design weights yields national high-risk endotype (`C1`) prevalence estimates of **$41.27\% \pm 2.03\%$** ($95\%$ CI: $37.29\%–45.26\%$) for `k-Means (k = 2)` and **$16.53\% \pm 1.76\%$** ($95\%$ CI: $13.08\%–19.99\%$) for `GMM (k = 2)`.

---

## 5. How to Obtain the Data & Reproduce Results

No raw NHANES datasets or large model weights ($>100\text{ MB}$) are committed to this repository. To reproduce the entire study from scratch:

```bash
# 1. Clone the repository
git clone https://github.com/StRavary/EXSU500_Team_25.git
cd EXSU500_Team_25

# 2. Download & curate CDC NHANES 2017–March 2020 directly from CDC via R (nhanesA)
Rscript src/data_curation_pipeline.R
mkdir -p data && mv nhanes_phenotype_analytical_matrix.csv nhanes_phenotype_analytical_matrix.rds data/

# 3. Install pinned Python environment (uv recommended, or pip install -r requirements.txt && pip install -e .)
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
├── README.md                                   <- Project overview, methodology, results & quickstart reproduction
├── CRediT_reproducibility.md                   <- Model card, CRediT author roles, AI disclosure, license & detailed guide
├── LICENSE                                     <- MIT License
├── pyproject.toml                              <- Python package & CLI metadata (`cardiometabolic-pheno`)
├── uv.lock                                     <- Deterministic lockfile for `uv sync`
├── requirements.txt                            <- Portable pinned Python dependencies
├── metadata_data_curation_manifest.txt         <- Automated R curation log, missingness & range audit
├── docs/
│   └── results_and_findings.md                 <- Complete empirical technical report & statistical tables
├── figures/                                    <- 300-DPI IEEE publication figures (generated by stage 05)
├── deploy_bundle/                              <- Lightweight (<50 KB) zero-PHI fitted models & summary CSVs for public UI
├── tests/
│   └── test_pipeline.py                        <- Unit & smoke tests for statistics, attribution, validation & CLI
├── data/                                       <- Local data directory (git-ignored; generated by R script)
├── artifacts/                                  <- Local pipeline outputs (git-ignored; generated by stages 01–04)
└── src/
    ├── data_curation_pipeline.R                <- R script for CDC NHANES download, 2021 CKD-EPI eGFR & export
    └── project_cluster/
        ├── __init__.py
        ├── 01_prepare_cohort.py                <- Adult fasting filter (N=3,515), CDC survey weights, 70/30 split
        ├── 02_train_and_tune.py                <- 5-fold CV tuning across k=2..6 (k-Means, GMM, Autoencoder)
        ├── 03_stability_and_null.py            <- 100-bootstrap Jaccard stability & permutation null baseline
        ├── 04_evaluate_test_and_disparities.py <- Held-out test evaluation (n=1,055), CIs, interpretability & disparities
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
3. C. Hennig, "Cluster-wise assessment of cluster stability," *Computational Statistics & Data Analysis*, vol. 52, no. 1, pp. 258–271, 2007.
4. Y. Benjamini and Y. Hochberg, "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing," *Journal of the Royal Statistical Society: Series B*, vol. 57, no. 1, pp. 289–300, 1995.
