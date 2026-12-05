"""
04_evaluate_test_and_disparities.py
Final locked evaluation on the untouched held-out test set (n = 1,055):
  1. Clinical rule baselines (HbA1c >= 6.5%, BMI >= 30, NCEP ATP III MetS >= 3/5)
     benchmarked alongside k-Means, GMM (k=2 & k=3), and Autoencoder
  2. Held-out geometric/probabilistic metrics with 95% bootstrap CIs, paired
     bootstrap differences, and inter-model ARI
  3. Clinical biomarker profiling with unified epsilon^2 effect sizes, BH-FDR
     correction on unseen biomarkers, and age/BMI-adjusted regression checks
  4. Truly external clinical outcomes validation (unseen NHANES Dx_Diabetes,
     Dx_Hypertension, Dx_CVD, hs-CRP >= 3 mg/L) with AUROC/AUPRC [95% CIs]
     and Wilson 95% CIs across GMM posterior calibration bands
  5. Direct non-circular confounding test: train-fitted demographics-only
     logistic regression evaluated on held-out test (AUROC/AUPRC [95% CIs])
  6. Model-native interpretability (GMM Delta P(C1) & k-Means exact margin)
  7. Sociodemographic disparity tests (BH-FDR + unified variance-explained V^2 / eps^2)
  8. Medication-naive sensitivity check & approximate test + full-cohort domain
     NHANES survey-weighted prevalence (WTSAFPRP, SDMVSTRA, SDMVPSU)
  9. Export of lightweight aggregate-only deployment bundle (deploy_bundle/)
"""

from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
from pathlib import Path
import json
import shutil
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    davies_bouldin_score,
    log_loss,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch

# Load Autoencoder architecture and latent encoder from sibling 02_train_and_tune.py
_SPEC_02 = spec_from_file_location(
    "mod02", Path(__file__).parent / "02_train_and_tune.py"
)
_MOD_02 = module_from_spec(_SPEC_02)
assert _SPEC_02 is not None and _SPEC_02.loader is not None
_SPEC_02.loader.exec_module(_MOD_02)

UndercompleteAutoencoder = _MOD_02.UndercompleteAutoencoder
encode_latent = _MOD_02.encode_latent

# ------------------------------------------------------------------------------
# Configuration & Constants
# ------------------------------------------------------------------------------
PREPARED_DIR = Path("artifacts") / "prepared"
TUNING_DIR = Path("artifacts") / "tuning"
STABILITY_DIR = Path("artifacts") / "stability"
EVAL_DIR = Path("artifacts") / "final_evaluation"
DEPLOY_DIR = Path("deploy_bundle")

BIOMARKERS = [
    "HbA1c_Percent",
    "Triglycerides",
    "Total_Cholesterol",
    "HDL_Cholesterol",
    "BMI",
    "Systolic_BP",
]

SECONDARY_CLINICAL = [
    "eGFR",
    "Inflammation_CRP",
    "Diastolic_BP",
    "LDL_Cholesterol",
]

BASE_SEED = 42
N_TEST_BOOTSTRAP = 300
N_AUC_BOOTSTRAP = 500


# ------------------------------------------------------------------------------
# Statistical, Baseline & Interpretability Helpers
# ------------------------------------------------------------------------------
def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    n = len(p_arr)
    order = np.argsort(p_arr)
    ranked_p = p_arr[order]
    q_ranked = np.minimum.accumulate((ranked_p * n / np.arange(1, n + 1))[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q_out = np.empty(n, dtype=np.float64)
    q_out[order] = q_ranked
    return q_out.tolist()


def cramers_v(contingency_table: pd.DataFrame) -> float:
    """Compute bias-corrected Cramer's V for categorical association effect size."""
    chi2 = stats.chi2_contingency(contingency_table)[0]
    n = contingency_table.to_numpy().sum()
    r, k = contingency_table.shape
    if n <= 1:
        return 0.0
    phi2 = max(0.0, (chi2 / n) - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion (returned in %)."""
    if total <= 0:
        return float("nan"), float("nan")
    p = successes / total
    denom = 1.0 + (z**2) / total
    center = (p + (z**2) / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z**2) / (4.0 * total)) / total)) / denom
    return round(max(0.0, (center - half) * 100.0), 2), round(
        min(100.0, (center + half) * 100.0), 2
    )


def woolf_or_ci(tp: int, fn: int, tn: int, fp: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Haldane-Anscombe corrected Odds Ratio and Woolf 95% CI."""
    a, b, c, d = tp + 0.5, fp + 0.5, fn + 0.5, tn + 0.5
    or_val = (a * d) / (b * c)
    se_log = np.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    lo = float(np.exp(np.log(or_val) - z * se_log))
    hi = float(np.exp(np.log(or_val) + z * se_log))
    return round(float(or_val), 2), round(lo, 2), round(hi, 2)


def paired_bootstrap_auroc_diff(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = N_AUC_BOOTSTRAP,
    seed: int = BASE_SEED,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and two-sided p-value for AUROC(A) - AUROC(B)."""
    y_true = np.asarray(y_true, dtype=int)
    score_a = np.asarray(score_a, dtype=np.float64)
    score_b = np.asarray(score_b, dtype=np.float64)
    obs_a = float(roc_auc_score(y_true, score_a))
    obs_b = float(roc_auc_score(y_true, score_b))
    obs_diff = obs_a - obs_b

    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        diffs.append(
            float(roc_auc_score(yt, score_a[idx]) - roc_auc_score(yt, score_b[idx]))
        )
    d_arr = np.asarray(diffs)
    p_val = float(
        2.0
        * min(
            (np.sum(d_arr <= 0) + 1) / (len(d_arr) + 1),
            (np.sum(d_arr >= 0) + 1) / (len(d_arr) + 1),
        )
    )
    return {
        "auroc_a": round(obs_a, 4),
        "auroc_b": round(obs_b, 4),
        "delta_auroc": round(obs_diff, 4),
        "delta_ci95_low": round(float(np.quantile(d_arr, 0.025)), 4),
        "delta_ci95_high": round(float(np.quantile(d_arr, 0.975)), 4),
        "paired_p": round(min(1.0, p_val), 4),
    }


def compute_clinical_rule_baselines(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Compute non-optional clinical threshold baselines (Section 5.1):
      1. Single-feature ADA diabetes rule: HbA1c >= 6.5%
      2. Single-feature WHO obesity rule: BMI >= 30 kg/m^2
      3. NCEP ATP III Metabolic Syndrome criteria (>= 3 of 5 criteria):
         - Waist > 102 cm (Male) or > 88 cm (Female) [BMI >= 30 fallback if waist missing]
         - Triglycerides >= 150 mg/dL (or cholesterol-lowering medication)
         - HDL < 40 mg/dL (Male) or < 50 mg/dL (Female)
         - Systolic BP >= 130 or Diastolic BP >= 85 mmHg (or BP medication)
         - Fasting Glucose >= 100 mg/dL (or diabetes medication)
    """
    is_male = df["Gender"].astype(str).str.lower().str.startswith("m").to_numpy()

    rule_hba1c = (df["HbA1c_Percent"].to_numpy() >= 6.5).astype(int)
    rule_bmi = (df["BMI"].to_numpy() >= 30.0).astype(int)

    # Criterion 1: Central adiposity (Waist > 102 M / > 88 F; fallback BMI >= 30 if missing)
    if "Waist_cm" in df.columns:
        waist = df["Waist_cm"].to_numpy(dtype=np.float64)
        waist_thresh = np.where(is_male, 102.0, 88.0)
        c1 = np.where(
            np.isfinite(waist), waist > waist_thresh, df["BMI"].to_numpy() >= 30.0
        )
    else:
        c1 = df["BMI"].to_numpy() >= 30.0

    # Criterion 2: Triglycerides >= 150 mg/dL or lipid med
    med_chol = (
        (df["Med_Cholesterol"].to_numpy() == 1.0)
        if "Med_Cholesterol" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    c2 = (df["Triglycerides"].to_numpy() >= 150.0) | med_chol

    # Criterion 3: Low HDL (< 40 M / < 50 F)
    hdl_thresh = np.where(is_male, 40.0, 50.0)
    c3 = df["HDL_Cholesterol"].to_numpy() < hdl_thresh

    # Criterion 4: Elevated BP (SBP >= 130 or DBP >= 85 or BP med)
    med_bp = (
        (df["Med_BP"].to_numpy() == 1.0)
        if "Med_BP" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    c4 = (
        (df["Systolic_BP"].to_numpy() >= 130.0)
        | (df["Diastolic_BP"].to_numpy() >= 85.0)
        | med_bp
    )

    # Criterion 5: Fasting glucose >= 100 mg/dL (or HbA1c >= 5.7 fallback) or diabetes med
    med_dm = (
        (df["Med_Diabetes"].to_numpy() == 1.0)
        if "Med_Diabetes" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    if "Fasting_Glucose" in df.columns:
        glu = df["Fasting_Glucose"].to_numpy(dtype=np.float64)
        c5 = np.where(
            np.isfinite(glu), glu >= 100.0, df["HbA1c_Percent"].to_numpy() >= 5.7
        ) | med_dm
    else:
        c5 = (df["HbA1c_Percent"].to_numpy() >= 5.7) | med_dm

    mets_count = c1.astype(int) + c2.astype(int) + c3.astype(int) + c4.astype(int) + c5.astype(int)
    rule_atp3 = (mets_count >= 3).astype(int)

    # Measurement-only ATP III variant (sensitivity): the guideline counts BP, lipid and
    # diabetes medication as meeting a criterion, but NHANES only asks about BP/diabetes
    # medication after a "yes" to the diagnosis question. Using medication therefore partly
    # encodes the BPQ020 / DIQ010 outcomes into the rule. This variant drops the medication
    # terms so its external-outcome comparison is not circular by construction.
    c2_m = df["Triglycerides"].to_numpy() >= 150.0
    c4_m = (df["Systolic_BP"].to_numpy() >= 130.0) | (df["Diastolic_BP"].to_numpy() >= 85.0)
    if "Fasting_Glucose" in df.columns:
        c5_m = np.where(
            np.isfinite(glu), glu >= 100.0, df["HbA1c_Percent"].to_numpy() >= 5.7
        )
    else:
        c5_m = df["HbA1c_Percent"].to_numpy() >= 5.7
    count_m = c1.astype(int) + c2_m.astype(int) + c3.astype(int) + c4_m.astype(int) + c5_m.astype(int)
    rule_atp3_meas = (count_m >= 3).astype(int)

    return {
        "rule_hba1c_65": rule_hba1c,
        "rule_bmi_30": rule_bmi,
        "rule_atp3_mets": rule_atp3,
        "rule_atp3_measurement_only": rule_atp3_meas,
    }


def bootstrap_internal_metrics_ci(
    X: np.ndarray,
    labels: np.ndarray,
    n_boot: int = N_TEST_BOOTSTRAP,
    seed: int = BASE_SEED,
) -> dict[str, float]:
    """Quantify sampling uncertainty on held-out Silhouette and Davies-Bouldin."""
    rng = np.random.default_rng(seed)
    n = len(X)
    sils: list[float] = []
    dbs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        lbl_b = labels[idx]
        if len(np.unique(lbl_b)) < 2:
            continue
        X_b = X[idx]
        sils.append(float(silhouette_score(X_b, lbl_b)))
        dbs.append(float(davies_bouldin_score(X_b, lbl_b)))

    return {
        "sil_ci95_low": round(float(np.quantile(sils, 0.025)), 4),
        "sil_ci95_high": round(float(np.quantile(sils, 0.975)), 4),
        "db_ci95_low": round(float(np.quantile(dbs, 0.025)), 4),
        "db_ci95_high": round(float(np.quantile(dbs, 0.975)), 4),
    }


def paired_bootstrap_metric_diff(
    X: np.ndarray,
    labels_a: np.ndarray,
    labels_b: np.ndarray,
    n_boot: int = N_TEST_BOOTSTRAP,
    seed: int = BASE_SEED,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and two-sided p-value for Silhouette(A) - Silhouette(B)."""
    obs_diff_sil = float(silhouette_score(X, labels_a) - silhouette_score(X, labels_b))
    obs_diff_db = float(davies_bouldin_score(X, labels_a) - davies_bouldin_score(X, labels_b))
    rng = np.random.default_rng(seed)
    n = len(X)
    sil_diffs: list[float] = []
    db_diffs: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        la, lb = labels_a[idx], labels_b[idx]
        if len(np.unique(la)) < 2 or len(np.unique(lb)) < 2:
            continue
        Xb = X[idx]
        sil_diffs.append(float(silhouette_score(Xb, la) - silhouette_score(Xb, lb)))
        db_diffs.append(float(davies_bouldin_score(Xb, la) - davies_bouldin_score(Xb, lb)))

    sd_arr = np.asarray(sil_diffs)
    db_arr = np.asarray(db_diffs)
    p_sil = float(
        2.0 * min((np.sum(sd_arr <= 0) + 1) / (len(sd_arr) + 1), (np.sum(sd_arr >= 0) + 1) / (len(sd_arr) + 1))
    )
    p_sil = min(1.0, p_sil)
    return {
        "obs_delta_sil": round(obs_diff_sil, 4),
        "delta_sil_ci95_low": round(float(np.quantile(sd_arr, 0.025)), 4),
        "delta_sil_ci95_high": round(float(np.quantile(sd_arr, 0.975)), 4),
        "paired_p_sil": round(p_sil, 4),
        "obs_delta_db": round(obs_diff_db, 4),
        "delta_db_ci95_low": round(float(np.quantile(db_arr, 0.025)), 4),
        "delta_db_ci95_high": round(float(np.quantile(db_arr, 0.975)), 4),
    }


def bootstrap_auc_auprc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = N_AUC_BOOTSTRAP,
    seed: int = BASE_SEED,
) -> dict[str, float]:
    """Compute AUROC and AUPRC with 95% non-parametric bootstrap CIs."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=np.float64)
    obs_auc = float(roc_auc_score(y_true, y_score))
    obs_ap = float(average_precision_score(y_true, y_score))

    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs, aps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, y_score[idx])))
        aps.append(float(average_precision_score(yt, y_score[idx])))

    return {
        "auroc": round(obs_auc, 4),
        "auroc_ci95_low": round(float(np.quantile(aucs, 0.025)), 4),
        "auroc_ci95_high": round(float(np.quantile(aucs, 0.975)), 4),
        "auprc": round(obs_ap, 4),
        "auprc_ci95_low": round(float(np.quantile(aps, 0.025)), 4),
        "auprc_ci95_high": round(float(np.quantile(aps, 0.975)), 4),
    }


def ols_coef_t_test(y: np.ndarray, X_design: np.ndarray, coef_idx: int = 1) -> tuple[float, float, float]:
    """Exact OLS beta, standard error, and two-sided t-test p-value for column `coef_idx`."""
    n, p = X_design.shape
    beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
    resid = y - X_design @ beta
    dof = n - p
    sigma2 = float((resid @ resid) / dof)
    cov = sigma2 * np.linalg.inv(X_design.T @ X_design)
    se = float(np.sqrt(cov[coef_idx, coef_idx]))
    t_stat = float(beta[coef_idx] / se)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=dof))
    return float(beta[coef_idx]), se, p_val


def compute_gmm_feature_attributions(
    gmm_model: GaussianMixture,
    X_scaled: np.ndarray,
    high_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Model-native per-biomarker attributions for GMM P(C1 | x) via mean-neutralization."""
    eps = 1e-6
    base_prob = np.clip(gmm_model.predict_proba(X_scaled)[:, high_idx], eps, 1.0 - eps)
    base_logit = np.log(base_prob / (1.0 - base_prob))

    n_samples, n_features = X_scaled.shape
    delta_prob = np.zeros((n_samples, n_features), dtype=np.float64)
    delta_logit = np.zeros((n_samples, n_features), dtype=np.float64)

    for j in range(n_features):
        X_cf = X_scaled.copy()
        X_cf[:, j] = 0.0
        cf_prob = np.clip(gmm_model.predict_proba(X_cf)[:, high_idx], eps, 1.0 - eps)
        cf_logit = np.log(cf_prob / (1.0 - cf_prob))
        delta_prob[:, j] = base_prob - cf_prob
        delta_logit[:, j] = base_logit - cf_logit

    return delta_prob, delta_logit


def compute_kmeans_margin_attributions(
    km_model,
    X_scaled: np.ndarray,
    high_idx: int,
) -> np.ndarray:
    """Exact additive decomposition of k-Means squared Euclidean distance margin toward C1."""
    low_idx = 1 - high_idx
    mu_low = km_model.cluster_centers_[low_idx]
    mu_high = km_model.cluster_centers_[high_idx]
    return (X_scaled - mu_low) ** 2 - (X_scaled - mu_high) ** 2


def compute_posterior_calibration_table(
    assignments_df: pd.DataFrame,
    prob_col: str = "gmm_prob_high_risk",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Evaluate GMM posterior certainty and clinical calibration across 5 probability bands
    with Wilson 95% CIs on TRULY UNSEEN clinical outcomes (Dx_Diabetes, Dx_Hypertension,
    Dx_CVD, hs-CRP >= 3.0 mg/L) plus clearly separated internal glycemic concordance.
    """
    probs = np.clip(assignments_df[prob_col].to_numpy(dtype=np.float64), 1e-12, 1.0 - 1e-12)
    entropy_bits = -(probs * np.log2(probs) + (1.0 - probs) * np.log2(1.0 - probs))

    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.00001]
    labels = ["0.00-0.20", "0.20-0.40", "0.40-0.60", "0.60-0.80", "0.80-1.00"]
    df = assignments_df.copy()
    df["_prob_bin"] = pd.cut(df[prob_col], bins=bins, labels=labels, include_lowest=True, right=False)
    df["_entropy_bits"] = entropy_bits

    def _rate_and_ci(series: pd.Series, cond_fn) -> tuple[float | None, float | None, float | None]:
        valid = series.dropna()
        n_v = len(valid)
        if n_v == 0:
            return None, None, None
        k_v = int(cond_fn(valid).sum())
        lo, hi = wilson_ci(k_v, n_v)
        return round(float(k_v / n_v * 100.0), 2), lo, hi

    rows = []
    for band in labels:
        sub = df[df["_prob_bin"] == band]
        n_band = len(sub)
        if n_band == 0:
            continue

        crp_pct, crp_lo, crp_hi = _rate_and_ci(sub["Inflammation_CRP"], lambda s: s >= 3.0)
        dm_pct, dm_lo, dm_hi = (
            _rate_and_ci(sub["Dx_Diabetes"], lambda s: s == 1.0)
            if "Dx_Diabetes" in sub.columns
            else (None, None, None)
        )
        htn_pct, htn_lo, htn_hi = (
            _rate_and_ci(sub["Dx_Hypertension"], lambda s: s == 1.0)
            if "Dx_Hypertension" in sub.columns
            else (None, None, None)
        )
        cvd_pct, cvd_lo, cvd_hi = (
            _rate_and_ci(sub["Dx_CVD"], lambda s: s == 1.0)
            if "Dx_CVD" in sub.columns
            else (None, None, None)
        )
        a1c_pct, a1c_lo, a1c_hi = _rate_and_ci(sub["HbA1c_Percent"], lambda s: s >= 6.5)
        egfr_valid = sub["eGFR"].dropna()

        rows.append(
            {
                "posterior_band": band,
                "n_patients": int(n_band),
                "cohort_pct": round(float(n_band / len(df) * 100.0), 2),
                "mean_pred_prob": round(float(sub[prob_col].mean()), 4),
                "mean_entropy_bits": round(float(sub["_entropy_bits"].mean()), 4),
                "unseen_dx_diabetes_pct": dm_pct,
                "unseen_dx_diabetes_ci95_low": dm_lo,
                "unseen_dx_diabetes_ci95_high": dm_hi,
                "unseen_dx_hypertension_pct": htn_pct,
                "unseen_dx_hypertension_ci95_low": htn_lo,
                "unseen_dx_hypertension_ci95_high": htn_hi,
                "unseen_dx_cvd_pct": cvd_pct,
                "unseen_dx_cvd_ci95_low": cvd_lo,
                "unseen_dx_cvd_ci95_high": cvd_hi,
                "unseen_elevated_crp_pct": crp_pct,
                "unseen_elevated_crp_ci95_low": crp_lo,
                "unseen_elevated_crp_ci95_high": crp_hi,
                "internal_hba1c_ge65_pct": a1c_pct,
                "internal_hba1c_ge65_ci95_low": a1c_lo,
                "internal_hba1c_ge65_ci95_high": a1c_hi,
                "mean_egfr": round(float(egfr_valid.mean()), 2) if len(egfr_valid) > 0 else None,
            }
        )

    certainty_summary = {
        "mean_shannon_entropy_bits": round(float(np.mean(entropy_bits)), 4),
        "high_confidence_pct_ge90_or_le10": round(
            float(((probs >= 0.90) | (probs <= 0.10)).mean() * 100.0), 2
        ),
        "borderline_pct_20_to_80": round(
            float(((probs >= 0.20) & (probs <= 0.80)).mean() * 100.0), 2
        ),
    }
    return pd.DataFrame(rows), certainty_summary


def evaluate_demographics_only_logreg(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_train_map: dict[str, np.ndarray],
    y_test_map: dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Direct non-circular confounding test: fit a sociodemographics-only logistic
    regression strictly on train (n=2,460) and evaluate once on held-out test (n=1,055).
    Tests both (a) All Demographics (including Age) and (b) SES/Race/Gender only (no Age).
    """
    feature_sets = [
        (
            "All Sociodemographics (Age + Sex + Race + Edu + Income)",
            ["Age_Years", "Income_Poverty_Ratio"],
            ["Gender", "Race_Ethnicity", "Education_Level"],
        ),
        (
            "SES, Race & Sex Only (Excluding Age)",
            ["Income_Poverty_Ratio"],
            ["Gender", "Race_Ethnicity", "Education_Level"],
        ),
    ]

    rows = []
    for target_name in y_train_map:
        y_tr = y_train_map[target_name]
        y_te = y_test_map[target_name]
        p_null = np.full(len(y_te), float(y_tr.mean()), dtype=np.float64)
        ll_null = -log_loss(y_te, p_null, normalize=False)

        for fs_label, num_cols, cat_cols in feature_sets:
            pre = ColumnTransformer(
                transformers=[
                    (
                        "num",
                        Pipeline(
                            [
                                ("imp", SimpleImputer(strategy="median")),
                                ("sc", StandardScaler()),
                            ]
                        ),
                        num_cols,
                    ),
                    (
                        "cat",
                        Pipeline(
                            [
                                ("imp", SimpleImputer(strategy="most_frequent")),
                                ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first")),
                            ]
                        ),
                        cat_cols,
                    ),
                ]
            )
            pipe = Pipeline(
                [
                    ("pre", pre),
                    ("clf", LogisticRegression(max_iter=1000, random_state=BASE_SEED)),
                ]
            )
            pipe.fit(train_df[num_cols + cat_cols], y_tr)
            probs_te = pipe.predict_proba(test_df[num_cols + cat_cols])[:, 1]
            ll_mod = -log_loss(y_te, probs_te, normalize=False)
            mcfadden_r2 = max(0.0, 1.0 - (ll_mod / ll_null)) if ll_null < 0 else 0.0
            auc_stats = bootstrap_auc_auprc_ci(y_te, probs_te, seed=BASE_SEED)

            rows.append(
                {
                    "target_cluster": target_name,
                    "feature_set": fs_label,
                    "test_auroc": auc_stats["auroc"],
                    "test_auroc_ci95_low": auc_stats["auroc_ci95_low"],
                    "test_auroc_ci95_high": auc_stats["auroc_ci95_high"],
                    "test_auprc": auc_stats["auprc"],
                    "test_auprc_ci95_low": auc_stats["auprc_ci95_low"],
                    "test_auprc_ci95_high": auc_stats["auprc_ci95_high"],
                    "mcfadden_pseudo_r2": round(float(mcfadden_r2), 4),
                }
            )
    return pd.DataFrame(rows)


def survey_weighted_proportions(
    df: pd.DataFrame,
    cluster_col: str,
    weight_col: str = "WTSAFPRP",
    strata_col: str = "SDMVSTRA",
    psu_col: str = "SDMVPSU",
) -> pd.DataFrame:
    """
    Compute NHANES fasting-weight prevalence per cluster with Taylor linearized SE.

    Approximation note: variance is estimated from the rows passed in (the analytical
    cohort or the test subset), not by full-sample domain estimation over every NHANES
    participant, and WTSAFPRP is not re-adjusted for complete-case exclusion. Estimates
    are therefore labelled approximate.
    """
    sub = df.dropna(subset=[cluster_col, weight_col, strata_col, psu_col]).copy()
    total_w = sub[weight_col].sum()
    clusters = sorted(sub[cluster_col].unique())
    rows = []

    for c in clusters:
        y = (sub[cluster_col] == c).astype(float).to_numpy()
        w = sub[weight_col].to_numpy(dtype=np.float64)
        p_hat = float(np.sum(w * y) / total_w)
        sub["_z"] = w * (y - p_hat) / total_w

        var_est = 0.0
        for _, stratum_df in sub.groupby(strata_col):
            psu_totals = stratum_df.groupby(psu_col)["_z"].sum().to_numpy()
            n_h = len(psu_totals)
            if n_h > 1:
                z_bar = np.mean(psu_totals)
                var_est += (n_h / (n_h - 1.0)) * np.sum((psu_totals - z_bar) ** 2)

        se_hat = float(np.sqrt(max(var_est, 0.0)))
        unweighted_n = int((sub[cluster_col] == c).sum())
        unweighted_pct = float(unweighted_n / len(sub) * 100.0)

        rows.append(
            {
                "cluster": int(c),
                "unweighted_n": unweighted_n,
                "unweighted_pct": round(unweighted_pct, 2),
                "weighted_pct": round(p_hat * 100.0, 2),
                "weighted_se_pct": round(se_hat * 100.0, 2),
                "weighted_ci95_low": round(max(0.0, (p_hat - 1.96 * se_hat) * 100.0), 2),
                "weighted_ci95_high": round(min(100.0, (p_hat + 1.96 * se_hat) * 100.0), 2),
            }
        )
    return pd.DataFrame(rows)


def survey_weighted_group_disparity(
    df: pd.DataFrame, cluster_col: str, group_col: str, weight_col: str = "WTSAFPRP"
) -> pd.DataFrame:
    """Compute weighted cluster prevalence across sociodemographic strata."""
    sub = df.dropna(subset=[cluster_col, group_col, weight_col]).copy()
    records = []
    for grp, gdf in sub.groupby(group_col):
        tot_w = gdf[weight_col].sum()
        row = {
            "sociodemographic_var": group_col,
            "stratum": str(grp),
            "unweighted_n": len(gdf),
        }
        for c in sorted(sub[cluster_col].unique()):
            unw_pct = (gdf[cluster_col] == c).mean() * 100.0
            w_pct = (gdf.loc[gdf[cluster_col] == c, weight_col].sum() / tot_w) * 100.0
            row[f"cluster_{int(c)}_unweighted_pct"] = round(float(unw_pct), 2)
            row[f"cluster_{int(c)}_weighted_pct"] = round(float(w_pct), 2)
        records.append(row)
    return pd.DataFrame(records)


def export_deploy_bundle(
    km_high_idx: int,
    gmm_high_idx: int,
    certainty_summary: dict[str, float],
) -> None:
    """
    Export lightweight fitted models (<15 KB) and aggregate-only summary tables
    (ZERO raw NHANES participant records) into deploy_bundle/ for public Streamlit deployment.
    """
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    models_dir = TUNING_DIR / "fitted_train_models"

    files_to_copy = [
        (PREPARED_DIR / "biomarker_scaler.joblib", DEPLOY_DIR / "biomarker_scaler.joblib"),
        (models_dir / "kmeans_full_train.joblib", DEPLOY_DIR / "kmeans_full_train.joblib"),
        (models_dir / "gmm_full_train.joblib", DEPLOY_DIR / "gmm_full_train.joblib"),
        (EVAL_DIR / "test_internal_metrics.csv", DEPLOY_DIR / "test_internal_metrics.csv"),
        (EVAL_DIR / "test_paired_silhouette_diffs.csv", DEPLOY_DIR / "test_paired_silhouette_diffs.csv"),
        (EVAL_DIR / "test_intermodel_ari.csv", DEPLOY_DIR / "test_intermodel_ari.csv"),
        (EVAL_DIR / "test_clinical_biomarker_profiles.csv", DEPLOY_DIR / "test_clinical_biomarker_profiles.csv"),
        (EVAL_DIR / "test_adjusted_clinical_validation.csv", DEPLOY_DIR / "test_adjusted_clinical_validation.csv"),
        (EVAL_DIR / "test_external_clinical_outcomes.csv", DEPLOY_DIR / "test_external_clinical_outcomes.csv"),
        (EVAL_DIR / "test_paired_auroc_vs_single_biomarker.csv", DEPLOY_DIR / "test_paired_auroc_vs_single_biomarker.csv"),
        (EVAL_DIR / "test_log_gmm_skew_sensitivity.csv", DEPLOY_DIR / "test_log_gmm_skew_sensitivity.csv"),
        (EVAL_DIR / "test_demographics_only_logreg.csv", DEPLOY_DIR / "test_demographics_only_logreg.csv"),
        (EVAL_DIR / "test_medication_sensitivity.csv", DEPLOY_DIR / "test_medication_sensitivity.csv"),
        (EVAL_DIR / "test_sociodemographic_disparities.csv", DEPLOY_DIR / "test_sociodemographic_disparities.csv"),
        (EVAL_DIR / "test_survey_weighted_prevalence.csv", DEPLOY_DIR / "test_survey_weighted_prevalence.csv"),
        (EVAL_DIR / "test_survey_weighted_disparities.csv", DEPLOY_DIR / "test_survey_weighted_disparities.csv"),
        (EVAL_DIR / "test_gmm_feature_importance.csv", DEPLOY_DIR / "test_gmm_feature_importance.csv"),
        (EVAL_DIR / "test_kmeans_feature_importance.csv", DEPLOY_DIR / "test_kmeans_feature_importance.csv"),
        (EVAL_DIR / "test_gmm_posterior_calibration.csv", DEPLOY_DIR / "test_gmm_posterior_calibration.csv"),
    ]
    if (PREPARED_DIR / "cohort_characteristics_table1.csv").exists():
        files_to_copy.append(
            (PREPARED_DIR / "cohort_characteristics_table1.csv", DEPLOY_DIR / "cohort_characteristics_table1.csv")
        )
    if (STABILITY_DIR / "stability_and_null_summary.csv").exists():
        files_to_copy.append(
            (STABILITY_DIR / "stability_and_null_summary.csv", DEPLOY_DIR / "stability_and_null_summary.csv")
        )
    if (STABILITY_DIR / "bootstrap_jaccard_iterations.csv").exists():
        files_to_copy.append(
            (STABILITY_DIR / "bootstrap_jaccard_iterations.csv", DEPLOY_DIR / "bootstrap_jaccard_iterations.csv")
        )

    for src, dst in files_to_copy:
        if src.exists():
            shutil.copy2(src, dst)

    meta = {
        "km_high_idx": int(km_high_idx),
        "gmm_high_idx": int(gmm_high_idx),
        "biomarkers": BIOMARKERS,
        "certainty_summary": certainty_summary,
    }
    with open(DEPLOY_DIR / "model_orientation.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


# ------------------------------------------------------------------------------
# Main Held-Out Evaluation Pipeline
# ------------------------------------------------------------------------------
def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    train_scaled = pd.read_parquet(PREPARED_DIR / "train_scaled.parquet")
    train_raw = pd.read_parquet(PREPARED_DIR / "train_raw.parquet")
    test_scaled = pd.read_parquet(PREPARED_DIR / "test_scaled.parquet")
    test_raw = pd.read_parquet(PREPARED_DIR / "test_raw.parquet")

    X_train = train_scaled[BIOMARKERS].to_numpy(dtype=np.float64)
    X_test = test_scaled[BIOMARKERS].to_numpy(dtype=np.float64)
    hba1c_train = train_raw["HbA1c_Percent"].to_numpy(dtype=np.float64)

    with open(TUNING_DIR / "selected_models.json", "r", encoding="utf-8") as f:
        selected = json.load(f)

    models_dir = TUNING_DIR / "fitted_train_models"

    # 1. Locked k-Means
    km_model = joblib.load(models_dir / "kmeans_full_train.joblib")
    train_km_raw = km_model.predict(X_train)
    labels_km_raw = km_model.predict(X_test)

    # 2. Locked GMM (k=2 Silhouette optimum)
    gmm_model = joblib.load(models_dir / "gmm_full_train.joblib")
    train_gmm_raw = gmm_model.predict(X_train)
    labels_gmm_raw = gmm_model.predict(X_test)
    probs_gmm = gmm_model.predict_proba(X_test)

    # 2b. Locked GMM (k=3 BIC optimum sensitivity, fitted strictly on train)
    gmm_k3 = GaussianMixture(
        n_components=3,
        covariance_type="full",
        n_init=20,
        reg_covar=1e-5,
        random_state=BASE_SEED,
    ).fit(X_train)
    joblib.dump(gmm_k3, models_dir / "gmm_k3_bic_full_train.joblib")
    train_gmm_k3_raw = gmm_k3.predict(X_train)
    labels_gmm_k3_raw = gmm_k3.predict(X_test)

    # 3. Locked Autoencoder (seed 42 primary)
    b_dim = selected["Autoencoder"]["bottleneck_dim"]
    ae_net = UndercompleteAutoencoder(input_dim=X_test.shape[1], bottleneck_dim=b_dim)
    ae_net.load_state_dict(
        torch.load(
            models_dir / f"ae_dim{b_dim}_seed{BASE_SEED}.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    ae_net.eval()
    Z_train = encode_latent(ae_net, X_train)
    Z_test = encode_latent(ae_net, X_test)
    km_ae = joblib.load(models_dir / f"ae_kmeans_dim{b_dim}_seed{BASE_SEED}.joblib")
    train_ae_raw = km_ae.predict(Z_train)
    labels_ae_raw = km_ae.predict(Z_test)

    # Strict training-only cluster label orientation (zero test-set peeking)
    def high_risk_index_from_train(train_labels: np.ndarray) -> int:
        return (
            1
            if hba1c_train[train_labels == 1].mean() >= hba1c_train[train_labels == 0].mean()
            else 0
        )

    km_high_idx = high_risk_index_from_train(train_km_raw)
    gmm_high_idx = high_risk_index_from_train(train_gmm_raw)
    ae_high_idx = high_risk_index_from_train(train_ae_raw)

    train_km = (train_km_raw == km_high_idx).astype(int)
    train_gmm = (train_gmm_raw == gmm_high_idx).astype(int)
    labels_km = (labels_km_raw == km_high_idx).astype(int)
    labels_gmm = (labels_gmm_raw == gmm_high_idx).astype(int)
    labels_ae = (labels_ae_raw == ae_high_idx).astype(int)

    order_k3 = np.argsort([hba1c_train[train_gmm_k3_raw == c].mean() for c in range(3)])
    remap_k3 = {int(old): int(new) for new, old in enumerate(order_k3)}
    labels_gmm_k3 = np.vectorize(remap_k3.get)(labels_gmm_k3_raw)

    # 4. Non-optional clinical rule baselines (Sec. 5.1)
    train_rules = compute_clinical_rule_baselines(train_raw)
    test_rules = compute_clinical_rule_baselines(test_raw)

    # Save held-out test assignments
    assignments_df = test_raw.copy()
    assignments_df["cluster_kmeans"] = labels_km
    assignments_df["cluster_gmm"] = labels_gmm
    assignments_df["gmm_prob_high_risk"] = probs_gmm[:, gmm_high_idx]
    assignments_df["cluster_gmm_k3_bic"] = labels_gmm_k3
    assignments_df["cluster_ae"] = labels_ae
    assignments_df["baseline_hba1c_65"] = test_rules["rule_hba1c_65"]
    assignments_df["baseline_bmi_30"] = test_rules["rule_bmi_30"]
    assignments_df["baseline_atp3_mets"] = test_rules["rule_atp3_mets"]
    assignments_df["baseline_atp3_meas_only"] = test_rules["rule_atp3_measurement_only"]
    assignments_df.to_parquet(
        EVAL_DIR / "test_set_cluster_assignments.parquet", index=False
    )

    # --------------------------------------------------------------------------
    # Table 1: Held-Out Test Set Internal Performance Metrics + 95% Bootstrap CIs
    # --------------------------------------------------------------------------
    print(f"Computing held-out internal metrics + {N_TEST_BOOTSTRAP}x bootstrap CIs...")
    eval_specs = [
        ("Baseline: HbA1c >= 6.5% (ADA Rule)", test_rules["rule_hba1c_65"], None, None),
        ("Baseline: BMI >= 30 (WHO Rule)", test_rules["rule_bmi_30"], None, None),
        ("Baseline: NCEP ATP III MetS (>= 3/5)", test_rules["rule_atp3_mets"], None, None),
        (f"k-Means (k={selected['k-Means']['k']})", labels_km, None, None),
        (f"GMM (k={selected['GMM']['k']}, Silhouette opt)", labels_gmm, round(float(gmm_model.bic(X_test)), 2), None),
        ("GMM (k=3, BIC opt sensitivity)", labels_gmm_k3, round(float(gmm_k3.bic(X_test)), 2), None),
        (f"Autoencoder (k={selected['Autoencoder']['k']}, dim={b_dim})", labels_ae, None, Z_test),
    ]

    perf_rows = []
    for idx_m, (m_name, lbls, bic_val, Z_lat) in enumerate(eval_specs):
        ci_amb = bootstrap_internal_metrics_ci(X_test, lbls, seed=BASE_SEED + idx_m)
        lat_sil, lat_ci_str = None, None
        if Z_lat is not None:
            ci_lat = bootstrap_internal_metrics_ci(Z_lat, lbls, seed=BASE_SEED + 100)
            lat_sil = round(float(silhouette_score(Z_lat, lbls)), 4)
            lat_ci_str = f"[{ci_lat['sil_ci95_low']:.4f}, {ci_lat['sil_ci95_high']:.4f}]"
        perf_rows.append(
            {
                "model": m_name,
                "test_sil_ambient_6d": round(float(silhouette_score(X_test, lbls)), 4),
                "test_sil_ci95_low": ci_amb["sil_ci95_low"],
                "test_sil_ci95_high": ci_amb["sil_ci95_high"],
                "test_db_ambient_6d": round(float(davies_bouldin_score(X_test, lbls)), 4),
                "test_db_ci95_low": ci_amb["db_ci95_low"],
                "test_db_ci95_high": ci_amb["db_ci95_high"],
                "test_sil_latent": lat_sil,
                "test_sil_latent_ci95": lat_ci_str,
                "test_bic": bic_val,
                "cluster_counts": {
                    int(k): int(v) for k, v in zip(*np.unique(lbls, return_counts=True))
                },
            }
        )
    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(EVAL_DIR / "test_internal_metrics.csv", index=False)

    # Paired bootstrap differences (proper comparison vs. overlapping marginal CIs)
    paired_rows = []
    for name_a, la, name_b, lb in [
        ("GMM (k=2)", labels_gmm, "k-Means (k=2)", labels_km),
        ("GMM (k=2)", labels_gmm, "Autoencoder (k=2, 2D)", labels_ae),
        ("GMM (k=2)", labels_gmm, "Baseline: NCEP ATP III MetS", test_rules["rule_atp3_mets"]),
        ("GMM (k=2)", labels_gmm, "Baseline: HbA1c >= 6.5%", test_rules["rule_hba1c_65"]),
        ("k-Means (k=2)", labels_km, "Baseline: NCEP ATP III MetS", test_rules["rule_atp3_mets"]),
    ]:
        res_pair = paired_bootstrap_metric_diff(X_test, la, lb, seed=BASE_SEED)
        paired_rows.append({"model_a": name_a, "model_b": name_b, **res_pair})
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(EVAL_DIR / "test_paired_silhouette_diffs.csv", index=False)

    # Inter-model & clinical-baseline Adjusted Rand Index
    model_preds = {
        "k-Means (k=2)": labels_km,
        "GMM (k=2)": labels_gmm,
        "Autoencoder (k=2)": labels_ae,
        "Baseline: HbA1c >= 6.5%": test_rules["rule_hba1c_65"],
        "Baseline: BMI >= 30": test_rules["rule_bmi_30"],
        "Baseline: NCEP ATP III MetS": test_rules["rule_atp3_mets"],
    }
    ari_rows = [
        {
            "model_a": m1,
            "model_b": m2,
            "test_ari": round(float(adjusted_rand_score(model_preds[m1], model_preds[m2])), 4),
        }
        for m1, m2 in combinations(model_preds.keys(), 2)
    ]
    ari_df = pd.DataFrame(ari_rows)
    ari_df.to_csv(EVAL_DIR / "test_intermodel_ari.csv", index=False)

    # --------------------------------------------------------------------------
    # Table 2: Clinical Biomarker Profiles + Unified epsilon^2 + BH-FDR on Unseen Markers
    # --------------------------------------------------------------------------
    all_clinical_vars = BIOMARKERS + SECONDARY_CLINICAL + ["Age_Years"]
    profile_models = [
        ("Baseline: HbA1c >= 6.5%", "baseline_hba1c_65"),
        ("Baseline: BMI >= 30", "baseline_bmi_30"),
        ("Baseline: NCEP ATP III MetS", "baseline_atp3_mets"),
        ("k-Means (k=2)", "cluster_kmeans"),
        ("GMM (k=2)", "cluster_gmm"),
        ("GMM (k=3, BIC)", "cluster_gmm_k3_bic"),
        ("Autoencoder (k=2)", "cluster_ae"),
    ]
    profile_rows = []
    for model_name, col_name in profile_models:
        clusters = sorted(assignments_df[col_name].unique())
        for var in all_clinical_vars:
            groups = [
                assignments_df.loc[assignments_df[col_name] == c, var].dropna()
                for c in clusters
            ]
            n_valid = sum(len(g) for g in groups)
            kw_stat, kw_p = stats.kruskal(*groups)
            eps_sq = float(kw_stat / (n_valid - 1)) if n_valid > 1 else 0.0
            row = {
                "model": model_name,
                "biomarker": var,
                "role": "Clustering" if var in BIOMARKERS else "Held-Out Reference",
                "n_valid": int(n_valid),
                "kw_stat": round(float(kw_stat), 3),
                "epsilon_sq": round(eps_sq, 4),
                "kw_p_value": float(kw_p),
            }
            for c, g in zip(clusters, groups):
                row[f"C{c}_mean_sd"] = f"{g.mean():.2f} +/- {g.std():.2f}"
                row[f"C{c}_median_iqr"] = (
                    f"{g.median():.2f} ({g.quantile(0.25):.2f}-{g.quantile(0.75):.2f})"
                )
            profile_rows.append(row)

    profiles_df = pd.DataFrame(profile_rows)
    # Apply BH-FDR across the 4 held-out clinical reference biomarkers within each model
    profiles_df["heldout_fdr_q"] = np.nan
    for model_name in profiles_df["model"].unique():
        mask = (profiles_df["model"] == model_name) & (
            profiles_df["biomarker"].isin(SECONDARY_CLINICAL)
        )
        profiles_df.loc[mask, "heldout_fdr_q"] = benjamini_hochberg(
            profiles_df.loc[mask, "kw_p_value"].tolist()
        )
    profiles_df.to_csv(EVAL_DIR / "test_clinical_biomarker_profiles.csv", index=False)

    # --------------------------------------------------------------------------
    # Covariate-Adjusted Held-Out Clinical Reference Validation (Age & BMI Checks)
    # --------------------------------------------------------------------------
    adj_rows = []
    for model_name, col_name in [
        ("GMM (k=2)", "cluster_gmm"),
        ("k-Means (k=2)", "cluster_kmeans"),
        ("Baseline: NCEP ATP III MetS", "baseline_atp3_mets"),
    ]:
        # 1. eGFR adjusted for Age_Years
        sub_egfr = assignments_df[["eGFR", col_name, "Age_Years"]].dropna()
        X_unadj = np.column_stack([np.ones(len(sub_egfr)), sub_egfr[col_name].to_numpy()])
        X_adj = np.column_stack(
            [np.ones(len(sub_egfr)), sub_egfr[col_name].to_numpy(), sub_egfr["Age_Years"].to_numpy()]
        )
        b_u, se_u, p_u = ols_coef_t_test(sub_egfr["eGFR"].to_numpy(), X_unadj)
        b_a, se_a, p_a = ols_coef_t_test(sub_egfr["eGFR"].to_numpy(), X_adj)
        adj_rows.append(
            {
                "model": model_name,
                "outcome": "eGFR (mL/min/1.73m^2)",
                "covariates": "Age_Years",
                "n": int(len(sub_egfr)),
                "unadj_beta_C1": round(b_u, 3),
                "unadj_se": round(se_u, 3),
                "unadj_p": float(p_u),
                "adj_beta_C1": round(b_a, 3),
                "adj_se": round(se_a, 3),
                "adj_p": float(p_a),
            }
        )

        # 2. log1p(Inflammation_CRP) adjusted for BMI + Age_Years
        sub_crp = assignments_df[["Inflammation_CRP", col_name, "BMI", "Age_Years"]].dropna()
        y_crp = np.log1p(sub_crp["Inflammation_CRP"].to_numpy())
        X_u_crp = np.column_stack([np.ones(len(sub_crp)), sub_crp[col_name].to_numpy()])
        X_a_crp = np.column_stack(
            [
                np.ones(len(sub_crp)),
                sub_crp[col_name].to_numpy(),
                sub_crp["BMI"].to_numpy(),
                sub_crp["Age_Years"].to_numpy(),
            ]
        )
        b_u, se_u, p_u = ols_coef_t_test(y_crp, X_u_crp)
        b_a, se_a, p_a = ols_coef_t_test(y_crp, X_a_crp)
        adj_rows.append(
            {
                "model": model_name,
                "outcome": "log1p(hs-CRP)",
                "covariates": "BMI + Age_Years",
                "n": int(len(sub_crp)),
                "unadj_beta_C1": round(b_u, 3),
                "unadj_se": round(se_u, 3),
                "unadj_p": float(p_u),
                "adj_beta_C1": round(b_a, 3),
                "adj_se": round(se_a, 3),
                "adj_p": float(p_a),
            }
        )

        # 3. Diastolic_BP adjusted for Age_Years + Systolic_BP
        sub_dbp = assignments_df[["Diastolic_BP", col_name, "Age_Years", "Systolic_BP"]].dropna()
        X_u_dbp = np.column_stack([np.ones(len(sub_dbp)), sub_dbp[col_name].to_numpy()])
        X_a_dbp = np.column_stack(
            [
                np.ones(len(sub_dbp)),
                sub_dbp[col_name].to_numpy(),
                sub_dbp["Age_Years"].to_numpy(),
                sub_dbp["Systolic_BP"].to_numpy(),
            ]
        )
        b_u, se_u, p_u = ols_coef_t_test(sub_dbp["Diastolic_BP"].to_numpy(), X_u_dbp)
        b_a, se_a, p_a = ols_coef_t_test(sub_dbp["Diastolic_BP"].to_numpy(), X_a_dbp)
        adj_rows.append(
            {
                "model": model_name,
                "outcome": "Diastolic_BP (mmHg)",
                "covariates": "Age_Years + Systolic_BP",
                "n": int(len(sub_dbp)),
                "unadj_beta_C1": round(b_u, 3),
                "unadj_se": round(se_u, 3),
                "unadj_p": float(p_u),
                "adj_beta_C1": round(b_a, 3),
                "adj_se": round(se_a, 3),
                "adj_p": float(p_a),
            }
        )

    adj_df = pd.DataFrame(adj_rows)
    adj_df.to_csv(EVAL_DIR / "test_adjusted_clinical_validation.csv", index=False)

    # --------------------------------------------------------------------------
    # Truly External Clinical Outcomes Validation (Unseen NHANES Diagnoses + CRP)
    # --------------------------------------------------------------------------
    ext_rows = []
    unseen_binary_outcomes = [
        ("Dx_Diabetes", "Doctor-Diagnosed Diabetes (DIQ010)"),
        ("Dx_Hypertension", "Doctor-Diagnosed Hypertension (BPQ020)"),
        ("Dx_CVD", "Cardiovascular Disease History (MCQ160B-F)"),
    ]
    # Also add unseen hs-CRP >= 3.0 mg/L
    assignments_df["_crp_ge3"] = np.where(
        assignments_df["Inflammation_CRP"].notna(),
        (assignments_df["Inflammation_CRP"] >= 3.0).astype(float),
        np.nan,
    )
    unseen_binary_outcomes.append(("_crp_ge3", "Elevated Systemic Inflammation (hs-CRP >= 3 mg/L)"))

    for out_col, out_label in unseen_binary_outcomes:
        if out_col not in assignments_df.columns:
            continue
        sub_o = assignments_df.dropna(subset=[out_col]).copy()
        y_true = sub_o[out_col].to_numpy(dtype=int)

        # Continuous score: GMM P(C1 | x)
        gmm_auc = bootstrap_auc_auprc_ci(y_true, sub_o["gmm_prob_high_risk"].to_numpy(), seed=BASE_SEED)
        ext_rows.append(
            {
                "outcome": out_label,
                "predictor": "GMM P(C1 | x) [continuous]",
                "threshold": "continuous",
                "n_valid": int(len(sub_o)),
                "prevalence_pct": round(float(y_true.mean() * 100.0), 2),
                "auroc": gmm_auc["auroc"],
                "auroc_ci95_low": gmm_auc["auroc_ci95_low"],
                "auroc_ci95_high": gmm_auc["auroc_ci95_high"],
                "auprc": gmm_auc["auprc"],
                "auprc_ci95_low": gmm_auc["auprc_ci95_low"],
                "auprc_ci95_high": gmm_auc["auprc_ci95_high"],
                "sensitivity_pct": None,
                "sens_ci95": None,
                "specificity_pct": None,
                "spec_ci95": None,
                "odds_ratio": None,
                "or_ci95": None,
            }
        )

        # Single continuous biomarker comparator matching each outcome
        single_bm_map = {
            "Dx_Diabetes": ("HbA1c_Percent", "Single Biomarker: HbA1c (%) [continuous]"),
            "Dx_Hypertension": ("Systolic_BP", "Single Biomarker: Systolic BP [continuous]"),
            "Dx_CVD": ("HbA1c_Percent", "Single Biomarker: HbA1c (%) [continuous]"),
            "_crp_ge3": ("BMI", "Single Biomarker: BMI [continuous]"),
        }
        if out_col in single_bm_map:
            bm_col, bm_label = single_bm_map[out_col]
            bm_auc = bootstrap_auc_auprc_ci(y_true, sub_o[bm_col].to_numpy(), seed=BASE_SEED + 5)
            ext_rows.append(
                {
                    "outcome": out_label,
                    "predictor": bm_label,
                    "threshold": "continuous",
                    "n_valid": int(len(sub_o)),
                    "prevalence_pct": round(float(y_true.mean() * 100.0), 2),
                    "auroc": bm_auc["auroc"],
                    "auroc_ci95_low": bm_auc["auroc_ci95_low"],
                    "auroc_ci95_high": bm_auc["auroc_ci95_high"],
                    "auprc": bm_auc["auprc"],
                    "auprc_ci95_low": bm_auc["auprc_ci95_low"],
                    "auprc_ci95_high": bm_auc["auprc_ci95_high"],
                    "sensitivity_pct": None,
                    "sens_ci95": None,
                    "specificity_pct": None,
                    "spec_ci95": None,
                    "odds_ratio": None,
                    "or_ci95": None,
                }
            )

        # Binary comparisons with Wilson 95% CIs (Sens/Spec) & Woolf 95% CIs (OR)
        for p_label, p_col, thresh_str in [
            ("GMM (k=2) C1", "cluster_gmm", "MAP P(C1) >= 0.50"),
            ("k-Means (k=2) C1", "cluster_kmeans", "Nearest centroid"),
            ("Baseline: NCEP ATP III MetS", "baseline_atp3_mets", ">= 3 of 5 criteria"),
            (
                "Baseline: ATP III MetS (measurement-only, no medication terms)",
                "baseline_atp3_meas_only",
                ">= 3 of 5 measured criteria",
            ),
            ("Baseline: HbA1c >= 6.5%", "baseline_hba1c_65", "HbA1c >= 6.5%"),
            ("Baseline: BMI >= 30", "baseline_bmi_30", "BMI >= 30 kg/m^2"),
        ]:
            pred = sub_o[p_col].to_numpy(dtype=int)
            tp = int(((pred == 1) & (y_true == 1)).sum())
            fn = int(((pred == 0) & (y_true == 1)).sum())
            tn = int(((pred == 0) & (y_true == 0)).sum())
            fp = int(((pred == 1) & (y_true == 0)).sum())
            sens = round(tp / (tp + fn) * 100.0, 2) if (tp + fn) > 0 else None
            sens_lo, sens_hi = wilson_ci(tp, tp + fn)
            spec = round(tn / (tn + fp) * 100.0, 2) if (tn + fp) > 0 else None
            spec_lo, spec_hi = wilson_ci(tn, tn + fp)
            odds_r, or_lo, or_hi = woolf_or_ci(tp, fn, tn, fp)
            ext_rows.append(
                {
                    "outcome": out_label,
                    "predictor": p_label,
                    "threshold": thresh_str,
                    "n_valid": int(len(sub_o)),
                    "prevalence_pct": round(float(y_true.mean() * 100.0), 2),
                    "auroc": None,
                    "auroc_ci95_low": None,
                    "auroc_ci95_high": None,
                    "auprc": None,
                    "auprc_ci95_low": None,
                    "auprc_ci95_high": None,
                    "sensitivity_pct": sens,
                    "sens_ci95": f"[{sens_lo:.2f}, {sens_hi:.2f}]",
                    "specificity_pct": spec,
                    "spec_ci95": f"[{spec_lo:.2f}, {spec_hi:.2f}]",
                    "odds_ratio": odds_r,
                    "or_ci95": f"[{or_lo:.2f}, {or_hi:.2f}]",
                }
            )

    ext_df = pd.DataFrame(ext_rows)
    ext_df.to_csv(EVAL_DIR / "test_external_clinical_outcomes.csv", index=False)

    # Paired bootstrap AUROC differences: GMM P(C1) vs. Single Continuous Biomarkers
    paired_auc_rows = []
    for out_col, out_label, bm_col, bm_label in [
        ("Dx_Diabetes", "Doctor-Diagnosed Diabetes (DIQ010)", "HbA1c_Percent", "HbA1c (%)"),
        ("_crp_ge3", "Elevated hs-CRP >= 3 mg/L", "BMI", "BMI (kg/m^2)"),
        ("Dx_Hypertension", "Doctor-Diagnosed Hypertension (BPQ020)", "Systolic_BP", "Systolic BP (mmHg)"),
        ("Dx_CVD", "CVD History (MCQ160B-F)", "HbA1c_Percent", "HbA1c (%)"),
        ("Dx_CVD", "CVD History (MCQ160B-F)", "Systolic_BP", "Systolic BP (mmHg)"),
    ]:
        if out_col not in assignments_df.columns:
            continue
        sub_p = assignments_df.dropna(subset=[out_col, bm_col])
        res_pa = paired_bootstrap_auroc_diff(
            sub_p[out_col].to_numpy(dtype=int),
            sub_p["gmm_prob_high_risk"].to_numpy(),
            sub_p[bm_col].to_numpy(),
            seed=BASE_SEED,
        )
        paired_auc_rows.append(
            {
                "outcome": out_label,
                "model_a": "GMM P(C1 | x)",
                "model_b": bm_label,
                **res_pa,
            }
        )
    paired_auc_df = pd.DataFrame(paired_auc_rows)
    paired_auc_df.to_csv(EVAL_DIR / "test_paired_auroc_vs_single_biomarker.csv", index=False)

    # --------------------------------------------------------------------------
    # Skewness & k=1 vs k=2 BIC Sensitivity Check (Log-Transformed TG & HbA1c)
    # POST HOC sensitivity analysis, added after the primary results were known.
    # The primary model stays the raw-standardized GMM selected on training CV;
    # the log-GMM's test AUROCs must not be used to switch the primary model,
    # because that would be model selection on the test set.
    # --------------------------------------------------------------------------
    gmm_k1_raw = GaussianMixture(
        n_components=1, covariance_type="full", reg_covar=1e-5, random_state=BASE_SEED
    ).fit(X_train)

    tr_log = train_raw[BIOMARKERS].copy()
    te_log = test_raw[BIOMARKERS].copy()
    for col_s in ["Triglycerides", "HbA1c_Percent"]:
        tr_log[col_s] = np.log(tr_log[col_s].to_numpy(dtype=np.float64))
        te_log[col_s] = np.log(te_log[col_s].to_numpy(dtype=np.float64))
    log_scaler = StandardScaler().fit(tr_log)
    X_tr_log = log_scaler.transform(tr_log)
    X_te_log = log_scaler.transform(te_log)

    gmm_k1_log = GaussianMixture(
        n_components=1, covariance_type="full", reg_covar=1e-5, random_state=BASE_SEED
    ).fit(X_tr_log)
    gmm_k2_log = GaussianMixture(
        n_components=2, covariance_type="full", n_init=20, reg_covar=1e-5, random_state=BASE_SEED
    ).fit(X_tr_log)
    tr_log_lbl = gmm_k2_log.predict(X_tr_log)
    log_high_idx = (
        1 if hba1c_train[tr_log_lbl == 1].mean() >= hba1c_train[tr_log_lbl == 0].mean() else 0
    )
    te_log_lbl = (gmm_k2_log.predict(X_te_log) == log_high_idx).astype(int)
    te_log_prob = gmm_k2_log.predict_proba(X_te_log)[:, log_high_idx]

    sub_dm_log = assignments_df["Dx_Diabetes"].notna().to_numpy()
    log_dm_auc = float(
        roc_auc_score(assignments_df.loc[sub_dm_log, "Dx_Diabetes"].astype(int), te_log_prob[sub_dm_log])
    )
    sub_crp_log = assignments_df["_crp_ge3"].notna().to_numpy()
    log_crp_auc = float(
        roc_auc_score(assignments_df.loc[sub_crp_log, "_crp_ge3"].astype(int), te_log_prob[sub_crp_log])
    )

    skew_sens_df = pd.DataFrame(
        [
            {
                "preprocessing": "Raw Standardized (Primary)",
                "train_bic_k1": round(float(gmm_k1_raw.bic(X_train)), 2),
                "train_bic_k2": round(float(gmm_model.bic(X_train)), 2),
                "train_delta_bic_k1_to_k2": round(float(gmm_k1_raw.bic(X_train) - gmm_model.bic(X_train)), 2),
                "test_bic_k1": round(float(gmm_k1_raw.bic(X_test)), 2),
                "test_bic_k2": round(float(gmm_model.bic(X_test)), 2),
                "test_delta_bic_k1_to_k2": round(float(gmm_k1_raw.bic(X_test) - gmm_model.bic(X_test)), 2),
                "test_sil_space": round(float(silhouette_score(X_test, labels_gmm)), 4),
                "test_c1_n": int(labels_gmm.sum()),
                "ari_with_raw_gmm": 1.0,
                "ari_with_hba1c_65": round(float(adjusted_rand_score(labels_gmm, test_rules["rule_hba1c_65"])), 4),
                "auroc_dx_diabetes": round(
                    float(roc_auc_score(assignments_df.loc[sub_dm_log, "Dx_Diabetes"].astype(int), assignments_df.loc[sub_dm_log, "gmm_prob_high_risk"])),
                    4,
                ),
                "auroc_crp_ge3": round(
                    float(roc_auc_score(assignments_df.loc[sub_crp_log, "_crp_ge3"].astype(int), assignments_df.loc[sub_crp_log, "gmm_prob_high_risk"])),
                    4,
                ),
            },
            {
                "preprocessing": "Log(TG, HbA1c) + Standardized",
                "train_bic_k1": round(float(gmm_k1_log.bic(X_tr_log)), 2),
                "train_bic_k2": round(float(gmm_k2_log.bic(X_tr_log)), 2),
                "train_delta_bic_k1_to_k2": round(float(gmm_k1_log.bic(X_tr_log) - gmm_k2_log.bic(X_tr_log)), 2),
                "test_bic_k1": round(float(gmm_k1_log.bic(X_te_log)), 2),
                "test_bic_k2": round(float(gmm_k2_log.bic(X_te_log)), 2),
                "test_delta_bic_k1_to_k2": round(float(gmm_k1_log.bic(X_te_log) - gmm_k2_log.bic(X_te_log)), 2),
                "test_sil_space": round(float(silhouette_score(X_te_log, te_log_lbl)), 4),
                "test_c1_n": int(te_log_lbl.sum()),
                "ari_with_raw_gmm": round(float(adjusted_rand_score(te_log_lbl, labels_gmm)), 4),
                "ari_with_hba1c_65": round(float(adjusted_rand_score(te_log_lbl, test_rules["rule_hba1c_65"])), 4),
                "auroc_dx_diabetes": round(log_dm_auc, 4),
                "auroc_crp_ge3": round(log_crp_auc, 4),
            },
        ]
    )
    skew_sens_df.to_csv(EVAL_DIR / "test_log_gmm_skew_sensitivity.csv", index=False)

    # --------------------------------------------------------------------------
    # Interpretability & Upgraded Posterior Calibration (with Wilson 95% CIs)
    # --------------------------------------------------------------------------
    gmm_delta_prob, gmm_delta_logit = compute_gmm_feature_attributions(
        gmm_model, X_test, gmm_high_idx
    )
    gmm_imp_rows = []
    for j, bm in enumerate(BIOMARKERS):
        dp = gmm_delta_prob[:, j]
        dl = gmm_delta_logit[:, j]
        gmm_imp_rows.append(
            {
                "biomarker": bm,
                "mean_abs_delta_prob": round(float(np.mean(np.abs(dp))), 4),
                "sd_abs_delta_prob": round(float(np.std(np.abs(dp))), 4),
                "mean_abs_delta_logit": round(float(np.mean(np.abs(dl))), 4),
                "mean_signed_delta_prob_C1": round(float(np.mean(dp[labels_gmm == 1])), 4),
                "mean_signed_delta_prob_C0": round(float(np.mean(dp[labels_gmm == 0])), 4),
            }
        )
    gmm_imp_df = pd.DataFrame(gmm_imp_rows).sort_values("mean_abs_delta_prob", ascending=False)
    gmm_imp_df.to_csv(EVAL_DIR / "test_gmm_feature_importance.csv", index=False)

    km_margin = compute_kmeans_margin_attributions(km_model, X_test, km_high_idx)
    km_imp_rows = []
    for j, bm in enumerate(BIOMARKERS):
        m = km_margin[:, j]
        km_imp_rows.append(
            {
                "biomarker": bm,
                "mean_abs_sqdist_margin": round(float(np.mean(np.abs(m))), 4),
                "mean_signed_margin_C1": round(float(np.mean(m[labels_km == 1])), 4),
                "mean_signed_margin_C0": round(float(np.mean(m[labels_km == 0])), 4),
                "centroid_diff_z": round(
                    float(
                        km_model.cluster_centers_[km_high_idx, j]
                        - km_model.cluster_centers_[1 - km_high_idx, j]
                    ),
                    4,
                ),
            }
        )
    km_imp_df = pd.DataFrame(km_imp_rows).sort_values("mean_abs_sqdist_margin", ascending=False)
    km_imp_df.to_csv(EVAL_DIR / "test_kmeans_feature_importance.csv", index=False)

    cal_df, certainty_summary = compute_posterior_calibration_table(assignments_df)
    cal_df.to_csv(EVAL_DIR / "test_gmm_posterior_calibration.csv", index=False)

    # --------------------------------------------------------------------------
    # Direct Non-Circular Confounding Test: Demographics-Only Logistic Regression
    # --------------------------------------------------------------------------
    demo_logreg_df = evaluate_demographics_only_logreg(
        train_raw,
        test_raw,
        y_train_map={
            "GMM (k=2) C1": train_gmm,
            "k-Means (k=2) C1": train_km,
            "Baseline: NCEP ATP III MetS": train_rules["rule_atp3_mets"],
            "Baseline: HbA1c >= 6.5%": train_rules["rule_hba1c_65"],
        },
        y_test_map={
            "GMM (k=2) C1": labels_gmm,
            "k-Means (k=2) C1": labels_km,
            "Baseline: NCEP ATP III MetS": test_rules["rule_atp3_mets"],
            "Baseline: HbA1c >= 6.5%": test_rules["rule_hba1c_65"],
        },
    )
    demo_logreg_df.to_csv(EVAL_DIR / "test_demographics_only_logreg.csv", index=False)

    # --------------------------------------------------------------------------
    # Table 3: Sociodemographic Disparity Tests + BH-FDR + Unified V^2 / epsilon^2
    # --------------------------------------------------------------------------
    disparity_rows = []
    for model_name, col_name in profile_models:
        for cat_var in ["Race_Ethnicity", "Education_Level", "Gender"]:
            ct = pd.crosstab(assignments_df[cat_var], assignments_df[col_name])
            chi2, p_val, dof, _ = stats.chi2_contingency(ct)
            v_eff = cramers_v(ct)
            disparity_rows.append(
                {
                    "model": model_name,
                    "variable": cat_var,
                    "test_type": "Chi-Square",
                    "statistic": round(float(chi2), 4),
                    "df": int(dof),
                    "p_value": float(p_val),
                    "effect_size": f"Cramer's V = {v_eff:.4f}",
                    "variance_explained": round(float(v_eff**2), 4),
                }
            )

        for cont_var in ["Income_Poverty_Ratio", "Age_Years"]:
            groups = [
                assignments_df.loc[assignments_df[col_name] == c, cont_var].dropna()
                for c in sorted(assignments_df[col_name].unique())
            ]
            n_valid = sum(len(g) for g in groups)
            kw_h, kw_p = stats.kruskal(*groups)
            f_stat, f_p = stats.f_oneway(*groups)
            eps_sq = float(kw_h / (n_valid - 1)) if n_valid > 1 else 0.0
            disparity_rows.append(
                {
                    "model": model_name,
                    "variable": cont_var,
                    "test_type": "Kruskal-Wallis",
                    "statistic": round(float(kw_h), 4),
                    "df": len(groups) - 1,
                    "p_value": float(kw_p),
                    "effect_size": f"eps^2 = {eps_sq:.4f} (ANOVA F = {f_stat:.2f})",
                    "variance_explained": round(eps_sq, 4),
                }
            )

    disp_df = pd.DataFrame(disparity_rows)
    disp_df["fdr_q_value"] = np.nan
    for model_name in disp_df["model"].unique():
        mask = disp_df["model"] == model_name
        disp_df.loc[mask, "fdr_q_value"] = benjamini_hochberg(
            disp_df.loc[mask, "p_value"].tolist()
        )
    disp_df["significant_fdr_05"] = disp_df["fdr_q_value"] < 0.05
    disp_df.to_csv(EVAL_DIR / "test_sociodemographic_disparities.csv", index=False)

    # --------------------------------------------------------------------------
    # Medication-Naive Sensitivity Analysis (Any_Cardiometabolic_Med == 0)
    # --------------------------------------------------------------------------
    med_rows = []
    if "Any_Cardiometabolic_Med" in assignments_df.columns:
        naive_mask = (assignments_df["Any_Cardiometabolic_Med"] == 0.0).to_numpy()
        med_df = assignments_df.loc[naive_mask].copy()
        X_naive = X_test[naive_mask]
        for model_name, col_name in [
            ("GMM (k=2)", "cluster_gmm"),
            ("k-Means (k=2)", "cluster_kmeans"),
            ("Baseline: NCEP ATP III MetS", "baseline_atp3_mets"),
        ]:
            lbl_n = med_df[col_name].to_numpy()
            sil_n = float(silhouette_score(X_naive, lbl_n)) if len(np.unique(lbl_n)) >= 2 else float("nan")
            g0 = med_df[med_df[col_name] == 0]
            g1 = med_df[med_df[col_name] == 1]
            _, p_a1c = stats.kruskal(g0["HbA1c_Percent"].dropna(), g1["HbA1c_Percent"].dropna())
            _, p_tg = stats.kruskal(g0["Triglycerides"].dropna(), g1["Triglycerides"].dropna())
            _, p_crp = stats.kruskal(g0["Inflammation_CRP"].dropna(), g1["Inflammation_CRP"].dropna())
            med_rows.append(
                {
                    "model": model_name,
                    "n_med_naive": int(len(med_df)),
                    "n_C0": int(len(g0)),
                    "n_C1": int(len(g1)),
                    "c1_share_pct": round(float(len(g1) / len(med_df) * 100.0), 2),
                    "sil_ambient_6d": round(sil_n, 4),
                    "hba1c_C0_vs_C1": f"{g0['HbA1c_Percent'].mean():.2f} vs {g1['HbA1c_Percent'].mean():.2f}",
                    "tg_C0_vs_C1": f"{g0['Triglycerides'].mean():.1f} vs {g1['Triglycerides'].mean():.1f}",
                    "crp_C0_vs_C1": f"{g0['Inflammation_CRP'].mean():.2f} vs {g1['Inflammation_CRP'].mean():.2f}",
                    "p_hba1c": float(p_a1c),
                    "p_tg": float(p_tg),
                    "p_crp": float(p_crp),
                }
            )
    med_sens_df = pd.DataFrame(med_rows)
    med_sens_df.to_csv(EVAL_DIR / "test_medication_sensitivity.csv", index=False)

    # --------------------------------------------------------------------------
    # Table 4: Survey-Weighted Sensitivity (Approximate Test Subset + Full-Cohort Domain)
    # --------------------------------------------------------------------------
    # Full fasting cohort domain (N = 3,515) using locked training models
    full_raw = pd.concat([train_raw, test_raw], ignore_index=True)
    full_raw["cluster_kmeans"] = np.concatenate([train_km, labels_km])
    full_raw["cluster_gmm"] = np.concatenate([train_gmm, labels_gmm])
    full_raw["baseline_atp3_mets"] = np.concatenate(
        [train_rules["rule_atp3_mets"], test_rules["rule_atp3_mets"]]
    )

    weighted_prev_list = []
    weighted_strata_list = []
    for scope_label, src_df in [
        ("Held-Out Test Subset (Approx, n=1,055)", assignments_df),
        ("Analytical Cohort (Approx, N=3,515)", full_raw),
    ]:
        for model_name, col_name in [
            ("k-Means (k=2)", "cluster_kmeans"),
            ("GMM (k=2)", "cluster_gmm"),
            ("Baseline: NCEP ATP III MetS", "baseline_atp3_mets"),
        ]:
            prev_df = survey_weighted_proportions(src_df, col_name)
            prev_df.insert(0, "model", model_name)
            prev_df.insert(0, "scope", scope_label)
            weighted_prev_list.append(prev_df)

    for model_name, col_name in [
        ("k-Means (k=2)", "cluster_kmeans"),
        ("GMM (k=2)", "cluster_gmm"),
        ("Baseline: NCEP ATP III MetS", "baseline_atp3_mets"),
    ]:
        for cat_var in ["Race_Ethnicity", "Education_Level"]:
            st_df = survey_weighted_group_disparity(assignments_df, col_name, cat_var)
            st_df.insert(0, "model", model_name)
            weighted_strata_list.append(st_df)

    w_prev_df = pd.concat(weighted_prev_list, ignore_index=True)
    w_strata_df = pd.concat(weighted_strata_list, ignore_index=True)

    w_prev_df.to_csv(EVAL_DIR / "test_survey_weighted_prevalence.csv", index=False)
    w_strata_df.to_csv(EVAL_DIR / "test_survey_weighted_disparities.csv", index=False)

    # Save executive strict-JSON summary
    summary_payload = {
        "n_test": int(len(assignments_df)),
        "selected_models": selected,
        "train_derived_high_risk_indices": {
            "kmeans": int(km_high_idx),
            "gmm": int(gmm_high_idx),
            "autoencoder": int(ae_high_idx),
        },
        "test_internal_metrics": perf_rows,
        "test_paired_silhouette_diffs": paired_rows,
        "test_intermodel_ari": ari_rows,
        "gmm_posterior_certainty": certainty_summary,
    }
    with open(EVAL_DIR / "final_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, allow_nan=False)

    export_deploy_bundle(km_high_idx, gmm_high_idx, certainty_summary)

    # Print key new findings for audit
    print("\n=== Table 1: Held-Out Test Performance (Baselines + Models) ===")
    print(perf_df[["model", "test_sil_ambient_6d", "test_sil_ci95_low", "test_sil_ci95_high", "test_db_ambient_6d", "cluster_counts"]].to_string(index=False))
    print("\n=== Paired Bootstrap Silhouette Differences ===")
    print(paired_df.to_string(index=False))
    print("\n=== Inter-Model & Clinical Baseline ARI ===")
    print(ari_df.to_string(index=False))
    print("\n=== Direct Confounding Test: Demographics-Only Logistic Regression ===")
    print(demo_logreg_df.to_string(index=False))
    print("\n=== Covariate-Adjusted Unseen Biomarker Regressions ===")
    print(adj_df.to_string(index=False))
    print("\n=== Paired AUROC: GMM P(C1) vs Single Continuous Biomarkers ===")
    print(paired_auc_df.to_string(index=False))
    print("\n=== Skewness & k=1 vs k=2 BIC Sensitivity (Raw vs Log-Transformed TG & HbA1c) ===")
    print(skew_sens_df.to_string(index=False))
    print("\n=== Truly External Clinical Outcomes (with Wilson & Woolf 95% CIs) ===")
    print(ext_df.to_string(index=False))
    print("\n=== Medication-Naive Sensitivity (Any_Cardiometabolic_Med == 0) ===")
    print(med_sens_df.to_string(index=False))
    print("\n=== Survey-Weighted Prevalence, Approximate (Test Subset vs Analytical Cohort) ===")
    print(w_prev_df[w_prev_df["cluster"] == 1].to_string(index=False))


if __name__ == "__main__":
    main()
