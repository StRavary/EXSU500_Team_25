# Empirical Findings & Technical Report: Data-Driven Cardiometabolic Phenotyping vs. Sociodemographic Confounding

**Project Repository:** [https://github.com/StRavary/EXSU500_Team_25](https://github.com/StRavary/EXSU500_Team_25)  
**Live Interactive Interface:** [https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/](https://exsu500team25-dmkku34sq7qrvjrhb6iazc.streamlit.app/)  
**Dataset:** CDC NHANES (2017–March 2020 Pre-Pandemic Cycle)  
**Data Curation:** R 4.6.1 with `nhanesA` 1.4.1 (`src/data_curation_pipeline.R`; methodology and author documentation in `Team_Contributions/Data_Curation/`)  
**Analysis Environment:** Python with scikit-learn 1.9.1, PyTorch 2.15.0 (CPU), pandas 3.1.2, Matplotlib 3.11.2 and Streamlit 1.67.0; every package version is locked in `uv.lock`  
**Course:** EXSU 500: Fundamentals of Artificial Intelligence in Medicine (Fall 2026, McGill University)

---

## Executive Summary

This investigation evaluates whether unsupervised cardiometabolic phenotypes discovered from six continuous physiological biomarkers in U.S. adults represent genuine multi-system clinical endotypes beyond simple guideline rules, or primarily reproduce demographic and socioeconomic stratification. Using a leakage-free **Train / 5-Fold Validation / Held-Out Test** pipeline across $N = 3,515$ fasting adults from CDC NHANES 2017–March 2020 (`n = 2,460` training + 5-fold CV validation / `n = 1,055` held-out test), we benchmark three unsupervised paradigms (`k-Means`, full-covariance `GMM`, and a PyTorch `Autoencoder`) against three **non-optional clinical threshold baselines** (`HbA1c ≥ 6.5%`, `BMI ≥ 30 kg/m²`, and `NCEP ATP III Metabolic Syndrome ≥ 3/5`):

1. **Classical Models Beat Deep Latent Clustering, but Rediscover Clinical Thresholds Rather Than Outperforming Them:** On held-out Ambient 6D Silhouette, `GMM (k=2)` (`0.2566 [0.2365, 0.2835]`) outperforms `k-Means (k=2)` (`0.1770 [0.1652, 0.1925]`, paired $\Delta = +0.0795, p = 0.0066$), `NCEP ATP III MetS` (`0.0952`, paired $\Delta = +0.1614, p = 0.0066$), and `Autoencoder (k=2, 2D)` (`0.1072`, paired $\Delta = +0.1493, p = 0.0066$), while achieving `100%` bootstrap stability ($\ge 0.75$ Hennig threshold; mean Jaccard `0.9349 ± 0.0384`). **Crucially, however, `GMM (k=2)` is statistically indistinguishable in 6D Silhouette from the single-feature ADA cutoff `HbA1c ≥ 6.5%` (`0.2606`, paired $\Delta = -0.0040, p = 0.7508$; `ARI = 0.5044`)**, and **both `GMM` (`p = 0.6436`) and the `Autoencoder` (`p = 0.9109`) fail the 6D Euclidean Silhouette column-permutation null test** (while `k-Means` narrowly passes at `p = 0.0396`). While `GMM (k=2)` achieves lower BIC than column-permuted data (`35,543.69` vs. `37,892.87 ± 43.56`, $p \le 0.01$, `1/101`, smallest attainable), column permutation only tests whether features are correlated—not whether two discrete clusters exist. Comparing $k=1$ vs. $k=2$ BIC and repeating GMM on `log(Triglycerides, HbA1c)` shows over half of raw GMM's BIC gain models heavy-tailed skewness (`Train ΔBIC` drops from `+5,149` to `+1,982`), though in a post hoc sensitivity analysis a $k=2$ component still persists after log transformation (`Test ΔBIC = +780`, `ARI = 0.3759` with raw GMM). The raw-standardized GMM selected on training CV remains the primary model; the log-GMM was not used for model selection.
2. **External Clinical Validation vs. Single Biomarkers & Covariate Adjustment:** Against NHANES clinical diagnoses never used in training, continuous `GMM P(C1 | x)` achieves **AUROC = `0.8657 [0.8371, 0.8912]`** for doctor-diagnosed diabetes (`DIQ010`; this label is closely tied to the `HbA1c` clustering input, since `HbA1c ≥ 6.5%` is a diagnostic criterion), **`0.7015 [0.6706, 0.7312]`** for elevated unseen `hs-CRP ≥ 3 mg/L`, **`0.6404 [0.6081, 0.6756]`** for hypertension (`BPQ020`), and **`0.6097 [0.5533, 0.6617]`** for CVD history (`MCQ160B–F`). **Crucially, paired bootstrap comparisons show single continuous biomarkers outperform `GMM P(C1 | x)` on every individual unseen diagnosis** (`HbA1c` for diabetes: `0.9264`, paired $\Delta = -0.0607, p = 0.004$; `BMI` for `hs-CRP ≥ 3`: `0.7664`, $\Delta = -0.0650, p = 0.004$; `Systolic BP` for hypertension: `0.7198`, $\Delta = -0.0794, p = 0.004$; `HbA1c` for CVD: `0.6536`, $\Delta = -0.0439, p = 0.044$). Unadjusted `eGFR` separation for GMM (`p = 0.041`) fails BH-FDR (`q = 0.0548`) and **vanishes completely after age adjustment (`p = 0.923`)**, whereas **unseen `log1p(hs-CRP)` elevation persists significantly after adjusting for BMI and Age** (`GMM` $\beta = +0.135, p = 0.0136$; `k-Means` $\beta = +0.211, p = 5.3 \times 10^{-5}$) and remains strongly separated in **medication-naive adults (`n = 608`)** (`hs-CRP 6.95 vs. 3.38 mg/L`, $p = 1.6 \times 10^{-7}$).
3. **Direct Non-Circular Confounding Test:** Train-fitted **demographics-only logistic regression** evaluated on the held-out test set achieves **AUROC = `0.5992 [0.5554, 0.6387]`** (McFadden pseudo-$R^2 = 0.0199$) for `GMM C1` and **`0.6144 [0.5826, 0.6476]`** ($R^2 = 0.0279$) for `k-Means C1` using SES, race/ethnicity, and sex alone (`0.6316` / `0.6292` when Age is included). Without age, cluster membership is about as demographically predictable as the clinical rules (`NCEP ATP III MetS` `0.5971`; `HbA1c ≥ 6.5%` `0.5652`); the rules' higher all-demographics AUROCs (`0.7372`, `0.7027`) come from age. On a unified variance-explained scale ($\epsilon^2 = H/(n-1)$ vs. $V^2$), physiological markers (`GMM` $\epsilon^2 = 0.083–0.184$; `k-Means` $\epsilon^2 = 0.198–0.381$; unseen `hs-CRP` $\epsilon^2 = 0.051–0.183$) substantially exceed sociodemographic associations (`Education` $V^2 = 0.024–0.029$; `Income` $\epsilon^2 = 0.009–0.011$; `Race/Ethnicity` $V^2 = 0.008–0.010$). Clusters are **not** demographic proxies, yet statistically significant BH-FDR gradients ($q < 0.05$) persist across education, income, and race/ethnicity.
4. **Approximate Nationally Representative Burden (Analytical Cohort vs. Test Subset):** Approximate NHANES survey-weighted prevalence across the analytical cohort (`N = 3,515`, `WTSAFPRP`/`SDMVSTRA`/`SDMVPSU`; variance estimated from cohort rows only, without full-sample domain estimation or reweighting for complete-case exclusion) estimates **`16.14% ± 1.29%`** ($95\%$ CI: `13.61%–18.66%`) for `GMM (k=2) C1`, **`40.19% ± 1.60%`** (`37.06%–43.31%`) for `k-Means (k=2) C1`, and **`43.94% ± 1.51%`** (`40.98%–46.91%`) for `NCEP ATP III MetS` (closely matched by held-out test subset estimates: `16.53%`, `41.27%`, and `44.88%`).

---

## 1. Cohort Construction & Leakage-Free Splits (Train / Validation / Test)

To avoid artificial clusters induced by whole-table imputation of NHANES eligibility-driven missingness:
* **Total NHANES 2017–March 2020 Participants Loaded:** $15,560$
* **Adults Aged $\ge 20$ Years (Educational Attainment Eligible):** $9,232$
* **Complete-Case Morning Fasting 6-Biomarker Analytical Cohort ($N$):** $3,515$
* **Declared Leakage-Free Data Splits (Stratified by Age Deciles, `seed=42`, one row per unique participant `SEQN`):**
  * **Training & Validation Partition ($70\%$, $n = 2,460$):** Used exclusively for Z-score `StandardScaler` fitting, cluster label orientation (`C0` vs. `C1`), **5-fold stratified cross-validation (our validation split)**, 100-bootstrap stability, 100-permutation null testing, and fitting the demographics-only confounding logistic regression.
  * **Held-Out Test Partition ($30\%$, $n = 1,055$):** Touched once for locked model evaluation using frozen training scaler parameters and training-derived cluster orientations.
  * **Cohort Characteristics (Table 1):** `01_prepare_cohort.py` writes `cohort_characteristics_table1.csv` (copied to `deploy_bundle/`), comparing the analytical cohort, train, test, and the adults excluded for an incomplete biomarker panel:

| Characteristic | Analytical Cohort | Train | Test | Excluded Adults |
| :--- | :---: | :---: | :---: | :---: |
| $N$ | 3,515 | 2,460 | 1,055 | 5,717 |
| Age, years, mean (SD) | 50.8 (17.3) | 50.7 (17.3) | 50.8 (17.3) | 51.4 (17.9) |
| Female, % | 50.7 | 50.1 | 52.1 | 52.0 |
| Non-Hispanic Black, % | 25.4 | 25.4 | 25.2 | 27.4 |
| Mexican American, % | 12.5 | 13.2 | 10.9 | 10.8 |
| College graduate or above, % | 24.8 | 24.9 | 24.4 | 24.3 |
| Income-to-poverty ratio, median [IQR] | 2.32 [1.22–4.25] | 2.29 [1.20–4.27] | 2.38 [1.24–4.17] | 2.16 [1.17–4.17] |
| Income-to-poverty ratio missing, n (%) | 455 (12.9%) | 326 (13.3%) | 129 (12.2%) | 949 (16.6%) |
| BMI, kg/m², mean (SD) | 29.9 (7.4) | 29.9 (7.4) | 30.1 (7.4) | 30.1 (7.7)* |
| HbA1c, %, mean (SD) | 5.88 (1.17) | 5.88 (1.15) | 5.89 (1.22) | 5.85 (1.08)* |
| Systolic BP, mmHg, mean (SD) | 124.0 (19.0) | 123.9 (18.8) | 124.3 (19.6) | 125.6 (19.8)* |
| Triglycerides, mg/dL, median [IQR] | 89 [60–133] | 89 [60–133] | 89 [61–133] | 92 [61–129]* |

*Among excluded adults with that measurement (e.g., triglycerides available for 419 of 5,717).

    The train/test split is well balanced. Exclusion is driven almost entirely by NHANES design: triglycerides are measured only in the morning fasting subsample, and 5,298 of the 5,717 excluded adults have no triglyceride value. Excluded adults are similar to the cohort in age, sex, education and every available biomarker. They are slightly more often Non-Hispanic Black (27.4% vs 25.4%) and have a lower median income-to-poverty ratio with more missing income (16.6% vs 12.9%), so complete-case selection may slightly under-represent lower-income adults. The `Income_Poverty_Ratio` disparity tests on the held-out test set use the 926 test participants with a recorded ratio.
  * **Unseen External Clinical & Medication Modules:** Merged by `SEQN` from public CDC `P_DIQ`, `P_BPQ`, `P_MCQ`, `P_BMX` (`Waist_cm`), and `P_GLU` (`Fasting_Glucose`) XPT files strictly for held-out validation, NCEP ATP III baseline computation, and medication-naive sensitivity analysis—never used as clustering features.

---

## 2. Training/Validation Model Selection & Robustness Audits (`n = 2,460`)

### 2.1 Five-Fold Cross-Validation Across $k \in \{2, 3, 4, 5, 6\}$
*(Bold marks the best configuration within each model family; note that globally the lowest Davies–Bouldin occurs at `k-Means k=6` [`1.3773`], while `k=2` maximizes Silhouette across all three families and `GMM k=3` minimizes validation BIC [`7383.57`].)*

| Model Family | Hyperparameters | Mean Val Silhouette ($\uparrow$) | SD Val Silhouette | Mean Val Davies–Bouldin ($\downarrow$) | Mean Val BIC ($\downarrow$) | Mean Recon MSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **k-Means** | `k=2, n_init=50` *(selected)* | **0.1764** | 0.0167 | 1.9854 | — | — |
| **k-Means** | `k=3, n_init=50` | 0.1651 | 0.0129 | 1.7608 | — | — |
| **k-Means** | `k=6, n_init=50` | 0.1738 | 0.0125 | **1.3773** *(global lowest)* | — | — |
| **GMM** | `k=2, cov=full` *(selected)* | **0.2633** | 0.0038 | 2.1553 *(best within GMM)* | 7423.79 | — |
| **GMM** | `k=3, cov=full` *(BIC opt)* | 0.1304 | 0.0253 | 2.1966 | **7383.57** | — |
| **Autoencoder** | `k=2, dim=2` *(selected)* | **0.6131** *(latent)* | 0.1528 | **0.6939** *(latent)* | — | 0.2702 |
| **Autoencoder** | `k=2, dim=3` | 0.3252 *(latent)* | 0.0594 | 1.2210 *(latent)* | — | **0.1544** |

* **Methodological Note on Autoencoder Selection:** Following our pre-specified validation rule, `dim=2` was selected by maximum validation Silhouette in the Autoencoder's latent space (`0.6131` vs. `0.3252` for `dim=3`). As our stability and permutation audits below prove, 2D latent Silhouette is artificially inflated by bottleneck compression, whereas `dim=3` achieved lower reconstruction MSE (`0.1544` vs. `0.2702`). Selecting `dim=2` by latent Silhouette therefore illustrates why latent-space clustering metrics should not be trusted without ambient-space and null-model verification. Measured in the same 6D space as the other models, the `dim=2` Autoencoder's validation Silhouette is `0.2402 ± 0.1159` across folds and seeds; the large SD reflects its seed instability, and on the held-out test set the locked seed-42 model reaches only `0.1072`.

### 2.2 Bootstrap Stability ($B = 100$) & Column-Wise Permutation Null ($P = 100$)

| Model Family | Bootstrap Jaccard Mean $\pm$ SD | Bootstrap 95% CI | Resamples $\ge 0.75$ | High-Risk `C1` Jaccard (2.5th pct; % $\ge 0.75$) | Low-Risk `C0` Jaccard (2.5th pct; % $\ge 0.75$) | Obs 6D Silhouette | Null 6D Silhouette | Perm $p$ (6D Sil) | GMM Train BIC (Obs vs. Null) | Perm $p$ (BIC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **k-Means (`k=2`)** | $0.8824 \pm 0.1357$ | $[0.2903, 0.9825]$ | **94.0%** | `0.8642` (`0.0089`; 95%) | `0.9006` (`0.5726`; 94%) | 0.1790 | $0.1554 \pm 0.0371$ | **0.0396** | — | — |
| **GMM (`k=2`)** | **$0.9349 \pm 0.0384$** | **$[0.8433, 0.9872]$** | **100.0%** | **`0.8964`** (`0.7617`; 98%) | **`0.9733`** (`0.9257`; 100%) | 0.2656 | $0.2696 \pm 0.0109$ | 0.6436 | **`35,543.69`** vs. `37,892.87 ± 43.56` | $p \le 0.01$ (`1/101`) |
| **Autoencoder (`k=2, 2D`)** | $0.3955 \pm 0.1169$ | $[0.2801, 0.6704]$ | 1.0% | `0.3348` (`0.0558`; 0%) | `0.4562` (`0.0974`; 2%) | 0.1124 | $0.2617 \pm 0.1272$ | 0.9109 *(2D: 0.9802)* | — | — |

![Model Selection and Stability Benchmarks](../figures/fig1_model_benchmarks_stability.png)

* **Honest Interpretation of the GMM Permutation Null & Skewness Sensitivity (`k=1` vs. `k=2` and Log Transform):** Column-wise permutation destroys inter-biomarker correlations while preserving each feature's 1D marginal skewness (`Triglycerides`: skew `+10.51`, excess kurtosis `+206.27`; `HbA1c`: skew `+3.36`, excess kurtosis `+15.43`). On heavy-tailed marginals, a 2-component full-covariance GMM splits even independent permuted columns into a tight bulk (~83.5%) and a wide tail (~16.5%), yielding an inflated Euclidean Silhouette (`0.2696 ± 0.0109`). Thus, **6D Euclidean Silhouette cannot distinguish GMM from shuffled skewed marginals**. Furthermore, while real `GMM (k=2)` achieves much lower BIC than column-permuted data (`35,543.69` vs. `37,892.87 ± 43.56`, $p \le 0.01$, `1/101` smallest attainable across 100 permutations), column permutation only tests whether biomarkers are correlated (even a unimodal $k=1$ full-covariance Gaussian beats independent columns), not whether two distinct clusters exist. To test skewness directly, we compare $k=1$ vs. $k=2$ BIC on raw standardized features versus log-transformed `Triglycerides` and `HbA1c`. **This log-transform comparison is a post hoc sensitivity analysis**, added after the primary results were known; because its test-set AUROCs are higher, it must not be used to replace the primary model, which would amount to model selection on the test set:

| GMM Preprocessing | Train BIC ($k=1$) | Train BIC ($k=2$) | Train $\Delta\text{BIC}$ ($k=1 \to 2$) | Test $\Delta\text{BIC}$ ($k=1 \to 2$) | Test Silhouette | Test `C1` $n$ | ARI w/ Raw GMM | `DIQ010` AUROC | `hs-CRP ≥ 3` AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Standardized (Primary)** | 40,692.83 | 35,543.69 | +5,149.14 | +1,718.35 | 0.2566 | 223 | 1.0000 | 0.8657 | 0.7015 |
| **`Log(TG, HbA1c)` + Standardized** | 39,970.24 | 37,988.27 | +1,981.97 | +780.30 | 0.1958 | 317 | 0.3759 | **0.8942** | **0.7308** |

Removing right-skewness cuts $\Delta\text{BIC}(k=1 \to 2)$ by more than half (confirming that raw GMM's gain partly models heavy-tailed skewness), yet a substantial $k=2$ component still survives after log transformation (`Test ΔBIC = +780.30`, improved unseen diabetes and `hs-CRP` AUROCs).
* **Cluster-Wise Stability:** Following Hennig (2007), `stability_and_null_summary.csv` now also reports bootstrap Jaccard separately for the high-risk `C1` and low-risk `C0` clusters (`boot_jaccard_C1_*`, `boot_jaccard_C0_*`), because the minority `C1` cluster can be less stable than the cluster mean suggests. For `GMM`, the high-risk `C1` cluster is less stable than `C0` (mean `0.8964` vs. `0.9733`) but still clears Hennig's `0.75` threshold in `98%` of resamples (2.5th percentile `0.7617`), so the mean-level stability claim holds for the clinically relevant cluster. For `k-Means`, `C1`'s 2.5th percentile is `0.0089`: in the worst resamples the high-risk cluster is essentially not recovered. The `Autoencoder`'s `C1` never reaches `0.75` (`0%`).
* **Stability Tail Warning for `k-Means`:** Although `k-Means` achieves a high mean Jaccard (`0.8824`), its 95% CI extends down to `0.2903` because `6%` of bootstrap resamples flip to an alternative hyperplane below Hennig's `0.75` stability threshold (versus `0%` for `GMM` and `99%` for the `Autoencoder`, whose 5-seed pairwise ARI is only `0.0781 ± 0.1757`).

---

## 3. Held-Out Test Set Evaluation (`n = 1,055`)

### 3.1 Clinical Rule Baselines vs. Unsupervised Models (300x Bootstrap CIs & Paired Tests)

| Model / Clinical Baseline | Test Ambient 6D Silhouette [95% CI] ($\uparrow$) | Test Davies–Bouldin [95% CI] ($\downarrow$) | Test BIC ($\downarrow$) | Test Cluster Counts |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline: `HbA1c ≥ 6.5%` (ADA Rule)** | **0.2606** [0.2340, 0.2931] | **1.8020** [1.6305, 1.9781] | — | `C0: 896` / `C1: 159` |
| **Baseline: `BMI ≥ 30` (WHO Rule)** | 0.1398 [0.1279, 0.1539] | 2.3528 [2.2300, 2.5015] | — | `C0: 604` / `C1: 451` |
| **Baseline: `NCEP ATP III MetS (≥ 3/5)`** | 0.0952 [0.0812, 0.1113] | 2.7219 [2.5210, 2.9429] | — | `C0: 513` / `C1: 542` |
| **k-Means (`k=2`)** | 0.1770 [0.1652, 0.1925] | 1.9960 [1.9082, 2.0942] | — | `C0: 566` / `C1: 489` |
| **GMM (`k=2`, Silhouette opt)** | 0.2566 [0.2365, 0.2835] | 2.1993 [2.0493, 2.3452] | 15435.61 | `C0: 832` / `C1: 223` |
| **GMM (`k=3`, BIC opt sensitivity)** | 0.1155 [0.1046, 0.1312] | 2.2480 [2.1031, 2.4375] | **15260.00** | `526 / 428 / 101` |
| **Autoencoder (`k=2, dim=2`)** | 0.1072 [0.0965, 0.1192] *(2D: 0.3161)* | 2.6810 [2.4961, 2.8648] | — | `C0: 579` / `C1: 476` |

* **Paired Bootstrap Differences ($\Delta\text{Silhouette}$, 300 resamples):**
  * `GMM (k=2)` vs. `k-Means (k=2)`: **$\Delta = +0.0795$ [0.0606, 0.1040]**, paired $p = 0.0066$ *(GMM higher Silhouette; k-Means lower DB by `-0.2034`)*
  * `GMM (k=2)` vs. `NCEP ATP III MetS`: **$\Delta = +0.1614$ [0.1394, 0.1882]**, paired $p = 0.0066$
  * `GMM (k=2)` vs. `Autoencoder (k=2, 2D)`: **$\Delta = +0.1493$ [0.1231, 0.1752]**, paired $p = 0.0066$
  * `GMM (k=2)` vs. **`Baseline: HbA1c ≥ 6.5%`**: **$\Delta = -0.0040$ [-0.0268, 0.0176]**, paired $p = 0.7508$ *(no geometric advantage over the 1-line ADA rule!)*
* **Inter-Model & Clinical-Rule Agreement (Adjusted Rand Index):**
  * `GMM (k=2)` agrees most strongly with **`HbA1c ≥ 6.5%` (`ARI = 0.5044`)** (and only weakly with `NCEP ATP III MetS` `0.0806` and `BMI ≥ 30` `0.0648`), confirming that `GMM C1` (`n = 223`) extends the diabetic tail (`n = 159`) to include severe hypertriglyceridemic dysmetabolism.
  * `k-Means (k=2)` aligns most closely with **`NCEP ATP III MetS` (`ARI = 0.3026`)** and **`BMI ≥ 30` (`ARI = 0.2720`)** (and modestly with `GMM`: `ARI = 0.1940`).
  * `Autoencoder (k=2)` has near-zero agreement with all models and clinical guidelines (`ARI` between `-0.0036` and `0.0219`).

---

### 3.2 Clinical Biomarker Profiles, Unified $\epsilon^2$ Effect Sizes & Covariate-Adjusted Unseen Validation

| Biomarker | Role | k-Means `C0` vs. `C1` | k-Means $H$ ($\epsilon^2$) | GMM `C0` vs. `C1` | GMM $H$ ($\epsilon^2$) | GMM Held-Out BH-FDR $q$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **HbA1c (%)** | Clustering | $5.45 \pm 0.47$ vs. $6.40 \pm 1.57$ | 226.33 (0.2147) | $5.54 \pm 0.43$ vs. **$7.22 \pm 2.03$** | 194.31 (0.1844) | — |
| **Triglycerides (mg/dL)** | Clustering | $80.83 \pm 40.33$ vs. $140.85 \pm 84.61$ | 208.92 (0.1982) | $88.69 \pm 40.53$ vs. **$183.10 \pm 104.51$** | 193.58 (0.1837) | — |
| **HDL Cholesterol (mg/dL)** | Clustering | $60.63 \pm 15.91$ vs. $43.74 \pm 8.81$ | 384.03 (0.3644) | $55.13 \pm 15.90$ vs. **$44.14 \pm 10.50$** | 106.19 (0.1007) | — |
| **BMI ($\text{kg/m}^2$)** | Clustering | $26.01 \pm 4.45$ vs. $34.75 \pm 7.43$ | 401.48 (0.3809) | $28.75 \pm 6.20$ vs. **$34.96 \pm 9.36$** | 87.15 (0.0827) | — |
| **Systolic BP (mmHg)** | Clustering | $119.76 \pm 17.58$ vs. $129.51 \pm 20.46$ | 73.69 (0.0699) | $122.84 \pm 18.88$ vs. $129.65 \pm 21.16$ | 23.42 (0.0222) | — |
| **Total Cholesterol (mg/dL)** | Clustering | $186.00 \pm 38.61$ vs. $180.10 \pm 44.74$ | 10.71 (0.0102) | $181.69 \pm 38.08$ vs. $189.14 \pm 52.56$ | 0.89 (0.0008) | — |
| **hs-CRP (mg/L)** | **Unseen Ref** | $2.74 \pm 6.67$ vs. $6.02 \pm 8.89$ | 192.19 (0.1832) | $3.58 \pm 7.20$ vs. **$6.80 \pm 9.87$** | 53.85 (0.0513) | **$8.67 \times 10^{-13}$** |
| **Diastolic BP (mmHg)** | **Unseen Ref** | $71.97 \pm 11.09$ vs. $77.34 \pm 11.60$ | 65.22 (0.0619) | $74.00 \pm 11.60$ vs. $76.17 \pm 11.63$ | 7.95 (0.0075) | **$0.0096$** |
| **eGFR ($\text{mL/min/1.73m}^2$)** | **Unseen Ref** | $103.95 \pm 21.23$ vs. $98.48 \pm 24.23$ | 10.45 (0.0099) | $102.45 \pm 21.96$ vs. $97.57 \pm 25.46$ | 4.17 (0.0040) | `0.0548` *(NS)* |
| **LDL Cholesterol (mg/dL)** | **Unseen Ref** | $109.19 \pm 33.95$ vs. $108.30 \pm 38.44$ | 0.85 (0.0008) | $108.82 \pm 33.29$ vs. $108.64 \pm 45.29$ | 1.44 (0.0014) | `0.2298` *(NS)* |

![Held-Out Clinical Validation](../figures/fig2_clinical_validation_endotypes.png)

#### Covariate-Adjusted Unseen Biomarker Regressions (Testing Confounding by Age, BMI & SBP)

| Model | Unseen Biomarker Outcome | Covariates Adjusted | Unadjusted $\beta_{C1}$ ($p$) | Adjusted $\beta_{C1} \pm \text{SE}$ | Adjusted $p$-value | Persists After Adjustment? |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **GMM (`k=2`)** | `eGFR` ($\text{mL/min/1.73m}^2$) | `Age_Years` | $-4.875$ ($0.0046$) | $-0.122 \pm 1.272$ | $0.9234$ | **No** (age-confounded) |
| **k-Means (`k=2`)** | `eGFR` ($\text{mL/min/1.73m}^2$) | `Age_Years` | $-5.463$ ($1.0 \times 10^{-4}$) | $-1.446 \pm 1.042$ | $0.1657$ | **No** (age-confounded) |
| **Baseline: ATP III MetS** | `eGFR` ($\text{mL/min/1.73m}^2$) | `Age_Years` | $-11.087$ ($1.4 \times 10^{-15}$) | $+1.127 \pm 1.119$ | $0.3142$ | **No** (age-confounded) |
| **GMM (`k=2`)** | `log1p(hs-CRP)` | `BMI + Age_Years` | $+0.459$ ($3.9 \times 10^{-15}$) | **$+0.135 \pm 0.055$** | **$0.0136$** | **Yes** |
| **k-Means (`k=2`)** | `log1p(hs-CRP)` | `BMI + Age_Years` | $+0.614$ ($1.5 \times 10^{-39}$) | **$+0.211 \pm 0.052$** | **$5.3 \times 10^{-5}$** | **Yes** |
| **Baseline: ATP III MetS** | `log1p(hs-CRP)` | `BMI + Age_Years` | $+0.384$ ($7.8 \times 10^{-16}$) | $+0.091 \pm 0.050$ | $0.0674$ | Borderline / No |
| **GMM (`k=2`)** | `Diastolic_BP` (mmHg) | `Age_Years + Systolic_BP` | $+2.175$ ($0.0131$) | $+0.309 \pm 0.662$ | $0.6405$ | **No** |
| **k-Means (`k=2`)** | `Diastolic_BP` (mmHg) | `Age_Years + Systolic_BP` | $+5.363$ ($4.0 \times 10^{-14}$) | **$+2.115 \pm 0.549$** | **$0.00013$** | **Yes** |

---

### 3.3 External Clinical Diagnoses, Interpretability & Outcome Rates by Posterior Band (`n = 1,055`)

#### A. Predicting Truly Unseen NHANES Clinical Diagnoses: GMM vs. Single Continuous Biomarkers & Clinical Baselines

*(Binary operating thresholds: `GMM C1` uses MAP $P(C_1 \mid x) \ge 0.50$; `k-Means C1` uses nearest Euclidean centroid; `ATP III MetS` uses $\ge 3/5$ criteria. Sensitivity/Specificity report Wilson 95% CIs; Odds Ratios report Woolf 95% CIs.)*

| Unseen Clinical Outcome (Prevalence) | GMM $P(C_1)$ AUROC [95% CI] | Single Biomarker AUROC [95% CI] | Paired $\Delta\text{AUROC}$ [95% CI] ($p$) | GMM `C1` (MAP $\ge 0.50$) OR [95% CI] (Sens / Spec) | ATP III MetS OR [95% CI] (Sens / Spec) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dx Diabetes (`DIQ010`, 16.6%)** | 0.8657 [0.8371, 0.8912] | **`HbA1c`: 0.9264** [0.9038, 0.9485] | $-0.0607$ [-0.0844, -0.0393] ($0.004$) | 11.79 [8.19, 16.99] (`63.4% [56.1, 70.2]` / `87.3% [84.9, 89.3]`) | 7.33 [4.72, 11.39] (`85.7%` / `55.4%`) |
| **Elevated `hs-CRP ≥ 3 mg/L` (37.8%)** | 0.7015 [0.6706, 0.7312] | **`BMI`: 0.7664** [0.7352, 0.7972] | $-0.0650$ [-0.0977, -0.0324] ($0.004$) | 2.76 [2.04, 3.73] (`32.0% [27.6, 36.7]` / `85.5% [82.5, 88.0]`) | 2.58 [1.99, 3.35] (`65.7%` / `57.4%`) |
| **Dx Hypertension (`BPQ020`, 40.4%)** | 0.6404 [0.6081, 0.6756] | **`SBP`: 0.7198** [0.6884, 0.7505] | $-0.0794$ [-0.1221, -0.0355] ($0.004$) | 2.52 [1.87, 3.41] (`30.5% [26.3, 35.1]` / `85.2% [82.2, 87.8]`) | **8.86** [6.61, 11.86] (`80.5%` / `68.3%`) |
| **CVD History (`MCQ160B-F`, 12.9%)** | 0.6097 [0.5533, 0.6617] | **`HbA1c`: 0.6536** [0.6073, 0.7056] | $-0.0439$ [-0.0854, -0.0027] ($0.044$) | 1.91 [1.28, 2.83] (`31.6% [24.4, 39.9]` / `80.4% [77.7, 82.9]`) | **3.53** [2.33, 5.34] (`76.5%` / `52.3%`) |

**Caveat on the ATP III comparison:** the guideline counts BP, lipid and diabetes medication as meeting a criterion, and NHANES asks about BP and diabetes medication only after a "yes" to the corresponding diagnosis question. ATP III's hypertension and diabetes odds ratios are therefore partly built into the rule. ATP III also uses waist circumference and fasting glucose, which the clustering models never see. A measurement-only ATP III variant without medication terms removes most of that advantage. Its odds ratios (95% CI) are `3.54 [2.52, 4.96]` for diabetes (vs. `7.33` with medication terms), `2.94 [2.28, 3.80]` for hypertension (vs. `8.86`), `2.44 [1.70, 3.52]` for CVD history (vs. `3.53`), and `2.94 [2.27, 3.81]` for `hs-CRP ≥ 3`. Against this non-circular version, `GMM C1` (`2.52 [1.87, 3.41]` hypertension; `1.91 [1.28, 2.83]` CVD) and `k-Means C1` (`2.82 [2.18, 3.63]`; `1.97 [1.37, 2.85]`) have overlapping confidence intervals, and `GMM C1` is stronger for diabetes (`11.79 [8.19, 16.99]`), as expected given its `HbA1c` input.

*(For reference, `HbA1c ≥ 6.5%` achieves `DIQ010` OR = `57.51 [36.05, 91.75]` [Sens `70.9%`, Spec `96.0%`], and `k-Means C1` achieves `hs-CRP ≥ 3` OR = `4.94 [3.77, 6.48]` [Sens `70.0%`, Spec `68.0%`]; full CIs for all 5 binary comparators are saved in `test_external_clinical_outcomes.csv`.)*

#### B. Model-Native Biomarker Attribution & Outcome Rates by Posterior Band (with Wilson 95% CIs)
* **Feature Attribution:** Neutralizing each standardized biomarker to $Z = 0$ confirms `GMM (k=2)` is driven predominantly by **`HbA1c`** (mean $|\Delta P(C_1)| = 10.25\%$, mean shift in `C1`: `+41.40%`) and **`Triglycerides`** (`7.99%`, `+30.59%` in `C1`), followed by **`BMI`** (`3.19%`), **`HDL`** (`2.21%`), **`Total Cholesterol`** (`1.88%`), and **`Systolic BP`** (`1.04%`). Exact additive squared-distance attribution confirms `k-Means (k=2)` is driven primarily by **`BMI`** (`1.8736`) and **`HDL`** (`1.5869`).
* **Outcome Rates by Posterior Band:** $P(C_1 \mid x)$ is the probability of cluster membership, not a predicted probability of any diagnosis, so this table shows how unseen outcome rates change across posterior bands rather than a calibration curve. Across the held-out test set, $85.12\%$ receive high-confidence GMM assignments ($P \ge 0.90$ or $P \le 0.10$; mean Shannon entropy $= 0.1831$ bits). Because the middle uncertainty bands (`0.20–0.80`) contain only $n = 28–30$ patients each (`8.15%` combined), Wilson 95% CIs are wide in those bands and unseen `hs-CRP` is non-monotonic between `0.60–0.80` (`75.0%`) and `0.80–1.00` (`55.4%`):

| GMM Posterior Band $P(C_1 \mid x)$ | Test $n$ (% Cohort) | Mean Entropy (bits) | Unseen Dx Diabetes % [Wilson 95% CI] | Unseen `hs-CRP ≥ 3` % [Wilson 95% CI] | Unseen Dx HTN % [Wilson 95% CI] | Unseen Dx CVD % [Wilson 95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.00–0.20** | 785 (74.41%) | 0.1228 | 5.87% [4.43, 7.74] | 32.14% [28.96, 35.49] | 34.31% [31.07, 37.70] | 10.57% [8.61, 12.92] |
| **0.20–0.40** | 30 (2.84%) | 0.8433 | 33.33% [19.23, 51.22] | 36.67% [21.87, 54.49] | 63.33% [45.51, 78.13] | 20.00% [9.51, 37.31] |
| **0.40–0.60** | 28 (2.65%) | 0.9916 | 35.71% [20.71, 54.17] | 44.44% [27.59, 62.69] | 42.86% [26.51, 60.93] | 17.86% [7.88, 35.59] |
| **0.60–0.80** | 28 (2.65%) | 0.8600 | 25.00% [12.68, 43.36] | 75.00% [56.64, 87.32] | 42.86% [26.51, 60.93] | 14.29% [5.70, 31.49] |
| **0.80–1.00** | 184 (17.44%) | 0.1069 | **55.43%** [48.21, 62.43] | **55.43%** [48.21, 62.43] | **61.96%** [54.76, 68.66] | **20.65%** [15.43, 27.07] |

![Interpretability and Outcome Rates by Posterior Band](../figures/fig3_interpretability_and_calibration.png)

#### C. Medication-Naive Sensitivity Subgroup (`Any_Cardiometabolic_Med == 0`, $n = 608$)
Excluding participants taking diabetes, blood pressure, or cholesterol-lowering medications preserves clean cluster separation in unmedicated adults:
* **`GMM (k=2)` (`n_C1 = 77`, `12.7%`):** Ambient 6D Silhouette rises to `0.2968`; `HbA1c` (`6.21 vs. 5.41%`, $p = 6.0 \times 10^{-6}$), `Triglycerides` (`210.0 vs. 84.8 mg/dL`, $p = 4.0 \times 10^{-21}$), and unseen `hs-CRP` (`6.95 vs. 3.38 mg/L`, $p = 1.6 \times 10^{-7}$) remain highly separated.
* **`k-Means (k=2)` (`n_C1 = 216`, `35.5%`):** Ambient 6D Silhouette `0.2040`; `HbA1c` (`5.83 vs. 5.33%`, $p = 3.0 \times 10^{-18}$), `Triglycerides` (`143.2 vs. 77.3 mg/dL`, $p = 1.9 \times 10^{-27}$), and unseen `hs-CRP` (`5.61 vs. 2.85 mg/L`, $p = 5.5 \times 10^{-26}$).

---

### 3.4 Direct Confounding Audit & Sociodemographic Disparity Tests (`n = 1,055`)

#### A. Non-Circular Confounding Test: Demographics-Only Logistic Regression (Train `n = 2,460` → Held-Out Test `n = 1,055`)

| Target High-Risk Partition | Predictor Feature Set | Test AUROC [95% CI] | Test AUPRC [95% CI] | McFadden Pseudo-$R^2$ |
| :--- | :--- | :---: | :---: | :---: |
| **GMM (`k=2`) `C1`** | SES, Race & Sex Only *(No Age)* | **0.5992** [0.5554, 0.6387] | 0.2895 [0.2444, 0.3520] | **0.0199** (2.0%) |
| **GMM (`k=2`) `C1`** | All Sociodemographics *(+ Age)* | **0.6316** [0.5936, 0.6681] | 0.3021 [0.2582, 0.3638] | **0.0340** (3.4%) |
| **k-Means (`k=2`) `C1`** | SES, Race & Sex Only *(No Age)* | **0.6144** [0.5826, 0.6476] | 0.5557 [0.5108, 0.6013] | **0.0279** (2.8%) |
| **k-Means (`k=2`) `C1`** | All Sociodemographics *(+ Age)* | **0.6292** [0.5973, 0.6574] | 0.5764 [0.5314, 0.6226] | **0.0366** (3.7%) |
| **Baseline: `NCEP ATP III MetS`** | SES, Race & Sex Only *(No Age)* | 0.5971 [0.5639, 0.6303] | 0.6123 [0.5711, 0.6601] | 0.0210 (2.1%) |
| **Baseline: `NCEP ATP III MetS`** | All Sociodemographics *(+ Age)* | **0.7372** [0.7087, 0.7648] | 0.7085 [0.6616, 0.7533] | **0.1254** (12.5%) |
| **Baseline: `HbA1c ≥ 6.5%`** | All Sociodemographics *(+ Age)* | 0.7027 [0.6656, 0.7442] | 0.2556 [0.2066, 0.3216] | 0.0757 (7.6%) |

Sociodemographics predict unsupervised cluster membership only weakly (held-out AUROC `0.60–0.63`, McFadden pseudo-$R^2$ `2.0%–3.7%`; pseudo-$R^2$ is a likelihood-based fit measure, not variance explained). On socioeconomic status, race and sex alone, the clusters are about as demographically predictable as the clinical rules (`GMM C1` `0.5992`, `k-Means C1` `0.6144`, `NCEP ATP III MetS` `0.5971`, `HbA1c ≥ 6.5%` `0.5652`). The rules' higher all-demographics AUROCs (`0.7372`, `0.7027`) come from age (and, for ATP III, its sex-specific thresholds), so they do not show that the clusters are less demographically patterned than guideline rules.

#### B. Univariate Sociodemographic Disparity Tests (BH-FDR & Unified Variance Explained $V^2$ / $\epsilon^2$)

| Model | Sociodemographic Variable | Test | Statistic ($df$) | Effect Size | Variance Explained ($V^2$ or $\epsilon^2$) | BH-FDR $q$-value | Significant ($q < 0.05$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **k-Means (`k=2`)** | `Education_Level` | $\chi^2$ | 29.1989 (4) | $V = 0.1546$ | **0.0239** | **$0.000036$** | **Yes** |
| **k-Means (`k=2`)** | `Age_Years` | KW | 17.1296 (1) | $\epsilon^2 = 0.0163$ | **0.0163** | **$0.000087$** | **Yes** |
| **k-Means (`k=2`)** | `Income_Poverty_Ratio` | KW | 11.4612 (1) | $\epsilon^2 = 0.0124$ | **0.0124** | **$0.001184$** | **Yes** |
| **k-Means (`k=2`)** | `Race_Ethnicity` | $\chi^2$ | 15.2783 (5) | $V = 0.0987$ | **0.0097** | **$0.011546$** | **Yes** |
| **k-Means (`k=2`)** | `Gender` | $\chi^2$ | 6.3748 (1) | $V = 0.0714$ | **0.0051** | **$0.011575$** | **Yes** |
| **GMM (`k=2`)** | `Education_Level` | $\chi^2$ | 35.0402 (4) | $V = 0.1716$ | **0.0294** | **$0.000002$** | **Yes** |
| **GMM (`k=2`)** | `Age_Years` | KW | 16.1715 (1) | $\epsilon^2 = 0.0153$ | **0.0153** | **$0.000145$** | **Yes** |
| **GMM (`k=2`)** | `Income_Poverty_Ratio` | KW | 9.0872 (1) | $\epsilon^2 = 0.0098$ | **0.0098** | **$0.004290$** | **Yes** |
| **GMM (`k=2`)** | `Race_Ethnicity` | $\chi^2$ | 13.6829 (5) | $V = 0.0907$ | **0.0082** | **$0.022193$** | **Yes** |
| **GMM (`k=2`)** | `Gender` | $\chi^2$ | 1.7469 (1) | $V = 0.0266$ | 0.0007 | $0.186261$ | No |

---

### 3.5 NHANES Complex Survey-Weighted Sensitivity Analysis (`WTSAFPRP` / `SDMVSTRA` / `SDMVPSU`)
Both estimates below are **approximate**. Variance is estimated from the rows analysed (the analytical cohort or the test subset) rather than by full-sample domain estimation over every NHANES participant, and `WTSAFPRP` is not re-adjusted for complete-case exclusion. We report the analytical cohort (`N = 3,515`, locked training models applied to all cohort participants) and the held-out test subset (`n = 1,055`):

| Scope | Model (High-Risk `C1` / MetS) | Unweighted $n$ (%) | Survey-Weighted Prevalence (%) | Linearized SE (%) | Weighted 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Analytical Cohort (Approx, `N = 3,515`)** | **GMM (`k=2`) `C1`** | 700 (19.91%) | **16.14%** | 1.29% | [13.61%, 18.66%] |
| **Analytical Cohort (Approx, `N = 3,515`)** | **k-Means (`k=2`) `C1`** | 1,583 (45.04%) | **40.19%** | 1.60% | [37.06%, 43.31%] |
| **Analytical Cohort (Approx, `N = 3,515`)** | **Baseline: `NCEP ATP III MetS`** | 1,688 (48.02%) | **43.94%** | 1.51% | [40.98%, 46.91%] |
| **Held-Out Test Subset (Approx, `n = 1,055`)** | **GMM (`k=2`) `C1`** | 223 (21.14%) | 16.53% | 1.76% | [13.08%, 19.99%] |
| **Held-Out Test Subset (Approx, `n = 1,055`)** | **k-Means (`k=2`) `C1`** | 489 (46.35%) | 41.27% | 2.03% | [37.29%, 45.26%] |
| **Held-Out Test Subset (Approx, `n = 1,055`)** | **Baseline: `NCEP ATP III MetS`** | 542 (51.37%) | 44.88% | 2.44% | [40.09%, 49.67%] |

![Sociodemographic Survey-Weighted Disparities](../figures/fig4_sociodemographic_disparities_weighted.png)

---

## 4. Synthesis, Honest Limitations & Clinical Translation Requirements

1. **Answer to Research Question:** Unsupervised clustering of continuous NHANES biomarkers discovers **physiologically distinct cardiometabolic phenotypes rather than demographic proxies**. Demographics-only logistic regression predicts cluster membership weakly (AUROC `0.60–0.63`, pseudo-$R^2 = 2.0\%–3.7\%$; without age, about the same as the clinical rules). Unseen `hs-CRP` stays elevated after adjusting for BMI and age (`GMM` $p = 0.0136$, `k-Means` $p = 5.3 \times 10^{-5}$), and the separation persists in medication-naive adults (`n = 608`). Yet statistically significant social gradients ($q < 0.05$) persist across education, income, and race/ethnicity, underscoring that structural socioeconomic risk shapes biological burden.
2. **Honest Assessment vs. Clinical Baselines & Single Biomarkers:** Benchmarking against simple clinical rules and individual biomarkers yields a clear, non-trivial negative finding: **`GMM (k=2)` does not beat a 1-line ADA rule (`HbA1c ≥ 6.5%`) in 6D Silhouette (`p = 0.7508`, `ARI = 0.5044`)**, **trails targeted single continuous biomarkers (`HbA1c`, `BMI`, `Systolic BP`) on every individual unseen clinical outcome (`paired p ≤ 0.044`)**, has lower hypertension and CVD odds ratios than the guideline `NCEP ATP III MetS` (`2.52` vs. `8.86`; `1.91` vs. `3.53`), although most of that gap comes from ATP III's medication criteria, which are only asked of participants already diagnosed: against a measurement-only ATP III (`2.94`; `2.44`) the confidence intervals overlap (see §3.3A), and fails the 6D Silhouette permutation null (`p = 0.6436`) because heavy-tailed `HbA1c`/`Triglycerides` marginals mimic a core-vs-tail split. Although a $k=2$ component survives after log-transforming `Triglycerides` and `HbA1c` in a post hoc sensitivity analysis (`Test ΔBIC = +780`), unsupervised GMM on 6 routine lab markers largely rediscovers an expanded glycemic–hypertriglyceridemic risk tail rather than uncovering hidden diagnostic performance beyond standard clinical guidelines. Meanwhile, unregularized deep autoencoders fail stability (`1%` $\ge 0.75$) and hallucinate high latent Silhouette scores on permuted noise.
3. **What This Model Cannot Do & Clinical Prerequisites:** Because NHANES is cross-sectional, these phenotypes **cannot predict longitudinal endpoints** (e.g., 10-year MACE, CKD progression, or mortality), **do not isolate age-independent renal impairment** (unadjusted `eGFR` differences vanish after adjusting for age, $p = 0.923$), and **cannot establish causal pathways**. Clinical translation would require (i) external validation in longitudinal cohorts with adjudicated cardiovascular/renal events, (ii) non-fasting laboratory calibration and explicit pharmacotherapy modeling, (iii) prospective subgroup fairness calibration, and (iv) formal Software as a Medical Device (SaMD) regulatory evaluation.

---

## 5. References

1. Centers for Disease Control and Prevention (CDC), National Center for Health Statistics (NCHS). *National Health and Nutrition Examination Survey Data (NHANES 2017–March 2020 Pre-Pandemic Cycle)*. Hyattsville, MD: U.S. Department of Health and Human Services, 2021.
2. L. A. Inker et al., "New Creatinine- and Cystatin C–Based Equations to Estimate GFR without Race," *New England Journal of Medicine*, vol. 385, no. 19, pp. 1737–1749, 2021.
3. S. M. Grundy et al., "Diagnosis and Management of the Metabolic Syndrome: An American Heart Association/National Heart, Lung, and Blood Institute Scientific Statement (NCEP ATP III)," *Circulation*, vol. 112, no. 17, pp. 2735–2752, 2005.
4. C. Hennig, "Cluster-wise assessment of cluster stability," *Computational Statistics & Data Analysis*, vol. 52, no. 1, pp. 258–271, 2007.
5. Y. Benjamini and Y. Hochberg, "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing," *Journal of the Royal Statistical Society: Series B*, vol. 57, no. 1, pp. 289–300, 1995.
