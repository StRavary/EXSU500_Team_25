"""
04_evaluate_test_and_disparities.py
Final locked evaluation on the untouched held-out test set (n = 1,055):
  1. Held-out geometric/probabilistic metrics with 95% bootstrap CIs & inter-model ARI
  2. Clinical biomarker profiling (6 clustering features + 4 held-out reference markers)
  3. Model interpretability & posterior calibration diagnostics (GMM feature attribution,
     k-Means exact centroid margin decomposition, and GMM posterior certainty calibration)
  4. Sociodemographic disparity hypothesis tests (Chi-square, Cramer's V, ANOVA, Kruskal-Wallis)
     with Benjamini-Hochberg FDR correction
  5. NHANES complex survey design sensitivity analysis (WTSAFPRP, SDMVSTRA, SDMVPSU)
  6. Export of lightweight aggregate-only deployment bundle (deploy_bundle/) for public UI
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
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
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


# ------------------------------------------------------------------------------
# Statistical & Interpretability Helpers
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


def bootstrap_internal_metrics_ci(
    X: np.ndarray,
    labels: np.ndarray,
    n_boot: int = N_TEST_BOOTSTRAP,
    seed: int = BASE_SEED,
) -> dict[str, float]:
    """
    Quantify sampling uncertainty on held-out test Silhouette and Davies-Bouldin
    via non-parametric bootstrap resampling of locked test predictions.
    """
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


def compute_gmm_feature_attributions(
    gmm_model: GaussianMixture,
    X_scaled: np.ndarray,
    high_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute model-native per-biomarker attributions for GMM high-risk posterior P(C1 | x)
    by neutralizing each standardized feature to the training cohort mean (z_j = 0).

    Returns:
        delta_prob: shape (n_samples, n_features), P(C1 | x) - P(C1 | x_{z_j=0})
        delta_logit: shape (n_samples, n_features), logit(P(C1 | x)) - logit(P(C1 | x_{z_j=0}))
    """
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
    """
    Exact additive decomposition of k-Means squared Euclidean distance margin:
        margin_j(x) = (x_j - mu_{low, j})^2 - (x_j - mu_{high, j})^2
    Positive values push the sample toward High-Risk C1; summing across j equals
    d(x, mu_low)^2 - d(x, mu_high)^2 exactly.
    """
    low_idx = 1 - high_idx
    mu_low = km_model.cluster_centers_[low_idx]
    mu_high = km_model.cluster_centers_[high_idx]
    return (X_scaled - mu_low) ** 2 - (X_scaled - mu_high) ** 2


def compute_posterior_calibration_table(
    assignments_df: pd.DataFrame,
    prob_col: str = "gmm_prob_high_risk",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Evaluate GMM posterior probability calibration & assignment certainty across
    probability bands against unseen external clinical pathology (hs-CRP >= 3.0 mg/L)
    and diabetic-range dysglycemia (HbA1c >= 6.5%).
    """
    probs = np.clip(assignments_df[prob_col].to_numpy(dtype=np.float64), 1e-12, 1.0 - 1e-12)
    entropy_bits = -(probs * np.log2(probs) + (1.0 - probs) * np.log2(1.0 - probs))

    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.00001]
    labels = ["0.00-0.20", "0.20-0.40", "0.40-0.60", "0.60-0.80", "0.80-1.00"]
    df = assignments_df.copy()
    df["_prob_bin"] = pd.cut(df[prob_col], bins=bins, labels=labels, include_lowest=True, right=False)
    df["_entropy_bits"] = entropy_bits

    rows = []
    for band in labels:
        sub = df[df["_prob_bin"] == band]
        n_band = len(sub)
        if n_band == 0:
            rows.append(
                {
                    "posterior_band": band,
                    "n_patients": 0,
                    "cohort_pct": 0.0,
                    "mean_pred_prob": None,
                    "mean_entropy_bits": None,
                    "elevated_crp_pct": None,
                    "diabetic_hba1c_pct": None,
                    "mean_egfr": None,
                }
            )
            continue

        crp_valid = sub["Inflammation_CRP"].dropna()
        egfr_valid = sub["eGFR"].dropna()
        rows.append(
            {
                "posterior_band": band,
                "n_patients": int(n_band),
                "cohort_pct": round(float(n_band / len(df) * 100.0), 2),
                "mean_pred_prob": round(float(sub[prob_col].mean()), 4),
                "mean_entropy_bits": round(float(sub["_entropy_bits"].mean()), 4),
                "elevated_crp_pct": round(float((crp_valid >= 3.0).mean() * 100.0), 2)
                if len(crp_valid) > 0
                else None,
                "diabetic_hba1c_pct": round(
                    float((sub["HbA1c_Percent"] >= 6.5).mean() * 100.0), 2
                ),
                "mean_egfr": round(float(egfr_valid.mean()), 2)
                if len(egfr_valid) > 0
                else None,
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


def survey_weighted_proportions(
    df: pd.DataFrame,
    cluster_col: str,
    weight_col: str = "WTSAFPRP",
    strata_col: str = "SDMVSTRA",
    psu_col: str = "SDMVPSU",
) -> pd.DataFrame:
    """
    Compute NHANES fasting-weight (WTSAFPRP) population prevalence per cluster
    with Taylor-series linearized standard errors accounting for SDMVSTRA and SDMVPSU.
    """
    sub = df.dropna(subset=[cluster_col, weight_col, strata_col, psu_col]).copy()
    total_w = sub[weight_col].sum()
    clusters = sorted(sub[cluster_col].unique())
    rows = []

    for c in clusters:
        y = (sub[cluster_col] == c).astype(float).to_numpy()
        w = sub[weight_col].to_numpy(dtype=np.float64)
        p_hat = float(np.sum(w * y) / total_w)

        # Linearized residual z_i = w_i * (y_i - p_hat) / total_w
        sub["_z"] = w * (y - p_hat) / total_w

        # Stratified PSU variance estimator: sum_h (n_h / (n_h - 1)) * sum_i (z_hi - z_h_bar)^2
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
                "weighted_ci95_low": round(
                    max(0.0, (p_hat - 1.96 * se_hat) * 100.0), 2
                ),
                "weighted_ci95_high": round(
                    min(100.0, (p_hat + 1.96 * se_hat) * 100.0), 2
                ),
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
    Export lightweight fitted models (<10 KB) and aggregate-only summary tables
    (ZERO raw NHANES participant records) into deploy_bundle/ for public Streamlit deployment.
    """
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    models_dir = TUNING_DIR / "fitted_train_models"

    files_to_copy = [
        (PREPARED_DIR / "biomarker_scaler.joblib", DEPLOY_DIR / "biomarker_scaler.joblib"),
        (models_dir / "kmeans_full_train.joblib", DEPLOY_DIR / "kmeans_full_train.joblib"),
        (models_dir / "gmm_full_train.joblib", DEPLOY_DIR / "gmm_full_train.joblib"),
        (EVAL_DIR / "test_internal_metrics.csv", DEPLOY_DIR / "test_internal_metrics.csv"),
        (EVAL_DIR / "test_clinical_biomarker_profiles.csv", DEPLOY_DIR / "test_clinical_biomarker_profiles.csv"),
        (EVAL_DIR / "test_sociodemographic_disparities.csv", DEPLOY_DIR / "test_sociodemographic_disparities.csv"),
        (EVAL_DIR / "test_survey_weighted_prevalence.csv", DEPLOY_DIR / "test_survey_weighted_prevalence.csv"),
        (EVAL_DIR / "test_survey_weighted_disparities.csv", DEPLOY_DIR / "test_survey_weighted_disparities.csv"),
        (EVAL_DIR / "test_gmm_feature_importance.csv", DEPLOY_DIR / "test_gmm_feature_importance.csv"),
        (EVAL_DIR / "test_kmeans_feature_importance.csv", DEPLOY_DIR / "test_kmeans_feature_importance.csv"),
        (EVAL_DIR / "test_gmm_posterior_calibration.csv", DEPLOY_DIR / "test_gmm_posterior_calibration.csv"),
    ]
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

    # Load frozen training and held-out test datasets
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

    # 1. Predict with locked k-Means
    km_model = joblib.load(models_dir / "kmeans_full_train.joblib")
    train_km_raw = km_model.predict(X_train)
    labels_km_raw = km_model.predict(X_test)

    # 2. Predict with locked GMM (CV Silhouette optimum k=2)
    gmm_model = joblib.load(models_dir / "gmm_full_train.joblib")
    train_gmm_raw = gmm_model.predict(X_train)
    labels_gmm_raw = gmm_model.predict(X_test)
    probs_gmm = gmm_model.predict_proba(X_test)

    # 2b. Secondary sensitivity check: GMM at BIC optimum (k=3) fitted strictly on train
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

    # 3. Predict with locked Autoencoder (seed 42 primary)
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

    # Derive cluster label orientation strictly from TRAINING mean HbA1c (zero test-set peeking)
    def high_risk_index_from_train(train_labels: np.ndarray) -> int:
        return (
            1
            if hba1c_train[train_labels == 1].mean() >= hba1c_train[train_labels == 0].mean()
            else 0
        )

    km_high_idx = high_risk_index_from_train(train_km_raw)
    gmm_high_idx = high_risk_index_from_train(train_gmm_raw)
    ae_high_idx = high_risk_index_from_train(train_ae_raw)

    labels_km = (labels_km_raw == km_high_idx).astype(int)
    labels_gmm = (labels_gmm_raw == gmm_high_idx).astype(int)
    labels_ae = (labels_ae_raw == ae_high_idx).astype(int)

    # Order GMM k=3 labels by ascending TRAINING mean HbA1c
    order_k3 = np.argsort([hba1c_train[train_gmm_k3_raw == c].mean() for c in range(3)])
    remap_k3 = {int(old): int(new) for new, old in enumerate(order_k3)}
    labels_gmm_k3 = np.vectorize(remap_k3.get)(labels_gmm_k3_raw)

    # Save held-out test assignments
    assignments_df = test_raw.copy()
    assignments_df["cluster_kmeans"] = labels_km
    assignments_df["cluster_gmm"] = labels_gmm
    assignments_df["gmm_prob_high_risk"] = probs_gmm[:, gmm_high_idx]
    assignments_df["cluster_gmm_k3_bic"] = labels_gmm_k3
    assignments_df["cluster_ae"] = labels_ae
    assignments_df.to_parquet(
        EVAL_DIR / "test_set_cluster_assignments.parquet", index=False
    )

    # --------------------------------------------------------------------------
    # Table 1: Held-Out Test Set Internal Performance Metrics + 95% Bootstrap CIs
    # --------------------------------------------------------------------------
    print(f"Computing held-out test internal metrics with {N_TEST_BOOTSTRAP}x bootstrap 95% CIs...")
    ci_km = bootstrap_internal_metrics_ci(X_test, labels_km, seed=BASE_SEED)
    ci_gmm = bootstrap_internal_metrics_ci(X_test, labels_gmm, seed=BASE_SEED + 1)
    ci_gmm_k3 = bootstrap_internal_metrics_ci(X_test, labels_gmm_k3, seed=BASE_SEED + 2)
    ci_ae = bootstrap_internal_metrics_ci(X_test, labels_ae, seed=BASE_SEED + 3)
    ci_ae_lat = bootstrap_internal_metrics_ci(Z_test, labels_ae, seed=BASE_SEED + 4)

    perf_rows = [
        {
            "model": f"k-Means (k={selected['k-Means']['k']})",
            "test_sil_ambient_6d": round(float(silhouette_score(X_test, labels_km)), 4),
            "test_sil_ci95_low": ci_km["sil_ci95_low"],
            "test_sil_ci95_high": ci_km["sil_ci95_high"],
            "test_db_ambient_6d": round(float(davies_bouldin_score(X_test, labels_km)), 4),
            "test_db_ci95_low": ci_km["db_ci95_low"],
            "test_db_ci95_high": ci_km["db_ci95_high"],
            "test_sil_latent": None,
            "test_sil_latent_ci95": None,
            "test_bic": None,
            "cluster_counts": {
                int(k): int(v)
                for k, v in zip(*np.unique(labels_km, return_counts=True))
            },
        },
        {
            "model": f"GMM (k={selected['GMM']['k']}, Silhouette opt)",
            "test_sil_ambient_6d": round(float(silhouette_score(X_test, labels_gmm)), 4),
            "test_sil_ci95_low": ci_gmm["sil_ci95_low"],
            "test_sil_ci95_high": ci_gmm["sil_ci95_high"],
            "test_db_ambient_6d": round(float(davies_bouldin_score(X_test, labels_gmm)), 4),
            "test_db_ci95_low": ci_gmm["db_ci95_low"],
            "test_db_ci95_high": ci_gmm["db_ci95_high"],
            "test_sil_latent": None,
            "test_sil_latent_ci95": None,
            "test_bic": round(float(gmm_model.bic(X_test)), 2),
            "cluster_counts": {
                int(k): int(v)
                for k, v in zip(*np.unique(labels_gmm, return_counts=True))
            },
        },
        {
            "model": "GMM (k=3, BIC opt sensitivity)",
            "test_sil_ambient_6d": round(float(silhouette_score(X_test, labels_gmm_k3)), 4),
            "test_sil_ci95_low": ci_gmm_k3["sil_ci95_low"],
            "test_sil_ci95_high": ci_gmm_k3["sil_ci95_high"],
            "test_db_ambient_6d": round(float(davies_bouldin_score(X_test, labels_gmm_k3)), 4),
            "test_db_ci95_low": ci_gmm_k3["db_ci95_low"],
            "test_db_ci95_high": ci_gmm_k3["db_ci95_high"],
            "test_sil_latent": None,
            "test_sil_latent_ci95": None,
            "test_bic": round(float(gmm_k3.bic(X_test)), 2),
            "cluster_counts": {
                int(k): int(v)
                for k, v in zip(*np.unique(labels_gmm_k3, return_counts=True))
            },
        },
        {
            "model": f"Autoencoder (k={selected['Autoencoder']['k']}, dim={b_dim})",
            "test_sil_ambient_6d": round(float(silhouette_score(X_test, labels_ae)), 4),
            "test_sil_ci95_low": ci_ae["sil_ci95_low"],
            "test_sil_ci95_high": ci_ae["sil_ci95_high"],
            "test_db_ambient_6d": round(float(davies_bouldin_score(X_test, labels_ae)), 4),
            "test_db_ci95_low": ci_ae["db_ci95_low"],
            "test_db_ci95_high": ci_ae["db_ci95_high"],
            "test_sil_latent": round(float(silhouette_score(Z_test, labels_ae)), 4),
            "test_sil_latent_ci95": f"[{ci_ae_lat['sil_ci95_low']:.4f}, {ci_ae_lat['sil_ci95_high']:.4f}]",
            "test_bic": None,
            "cluster_counts": {
                int(k): int(v)
                for k, v in zip(*np.unique(labels_ae, return_counts=True))
            },
        },
    ]
    perf_df = pd.DataFrame(perf_rows)
    perf_df.to_csv(EVAL_DIR / "test_internal_metrics.csv", index=False)

    # Inter-model Adjusted Rand Index on test set
    model_preds = {"k-Means": labels_km, "GMM": labels_gmm, "Autoencoder": labels_ae}
    ari_rows = [
        {
            "model_a": m1,
            "model_b": m2,
            "test_ari": round(
                float(adjusted_rand_score(model_preds[m1], model_preds[m2])), 4
            ),
        }
        for m1, m2 in combinations(model_preds.keys(), 2)
    ]
    ari_df = pd.DataFrame(ari_rows)
    ari_df.to_csv(EVAL_DIR / "test_intermodel_ari.csv", index=False)

    print("=== Table 1: Held-Out Test Set Performance (n = 1,055) ===")
    print(perf_df.to_string(index=False))
    print("\n=== Inter-Model Agreement (Adjusted Rand Index on Test Set) ===")
    print(ari_df.to_string(index=False))

    # --------------------------------------------------------------------------
    # Table 2: Clinical Biomarker Profiles (Clustering + Held-Out Reference)
    # --------------------------------------------------------------------------
    all_clinical_vars = BIOMARKERS + SECONDARY_CLINICAL + ["Age_Years"]
    profile_rows = []

    for model_name, col_name in [
        ("k-Means (k=2)", "cluster_kmeans"),
        ("GMM (k=2)", "cluster_gmm"),
        ("GMM (k=3, BIC)", "cluster_gmm_k3_bic"),
        ("Autoencoder (k=2)", "cluster_ae"),
    ]:
        clusters = sorted(assignments_df[col_name].unique())
        for var in all_clinical_vars:
            groups = [
                assignments_df.loc[assignments_df[col_name] == c, var].dropna()
                for c in clusters
            ]
            kw_stat, kw_p = stats.kruskal(*groups)
            row = {
                "model": model_name,
                "biomarker": var,
                "role": "Clustering" if var in BIOMARKERS else "Held-Out Reference",
                "kw_stat": round(float(kw_stat), 3),
                "kw_p_value": float(kw_p),
            }
            for c, g in zip(clusters, groups):
                row[f"C{c}_mean_sd"] = f"{g.mean():.2f} +/- {g.std():.2f}"
                row[f"C{c}_median_iqr"] = (
                    f"{g.median():.2f} ({g.quantile(0.25):.2f}-{g.quantile(0.75):.2f})"
                )
            profile_rows.append(row)

    profiles_df = pd.DataFrame(profile_rows)
    profiles_df.to_csv(EVAL_DIR / "test_clinical_biomarker_profiles.csv", index=False)

    # --------------------------------------------------------------------------
    # Interpretability & Posterior Calibration Artifacts (Sec. 5.2 & 7.1)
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
    gmm_imp_df = pd.DataFrame(gmm_imp_rows).sort_values(
        "mean_abs_delta_prob", ascending=False
    )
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
    km_imp_df = pd.DataFrame(km_imp_rows).sort_values(
        "mean_abs_sqdist_margin", ascending=False
    )
    km_imp_df.to_csv(EVAL_DIR / "test_kmeans_feature_importance.csv", index=False)

    cal_df, certainty_summary = compute_posterior_calibration_table(assignments_df)
    cal_df.to_csv(EVAL_DIR / "test_gmm_posterior_calibration.csv", index=False)

    print("\n=== Interpretability: GMM Feature Attribution (Mean |Delta P(C1)|) ===")
    print(gmm_imp_df.to_string(index=False))
    print("\n=== Calibration: GMM Posterior Probability Bands vs Clinical Pathology ===")
    print(cal_df.to_string(index=False))
    print("Posterior Certainty Summary:", certainty_summary)

    # --------------------------------------------------------------------------
    # Table 3: Sociodemographic Disparity Hypothesis Tests + BH-FDR Correction
    # --------------------------------------------------------------------------
    disparity_rows = []
    for model_name, col_name in [
        ("k-Means (k=2)", "cluster_kmeans"),
        ("GMM (k=2)", "cluster_gmm"),
        ("GMM (k=3, BIC)", "cluster_gmm_k3_bic"),
        ("Autoencoder (k=2)", "cluster_ae"),
    ]:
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
                }
            )

        for cont_var in ["Income_Poverty_Ratio", "Age_Years"]:
            groups = [
                assignments_df.loc[assignments_df[col_name] == c, cont_var].dropna()
                for c in sorted(assignments_df[col_name].unique())
            ]
            kw_h, kw_p = stats.kruskal(*groups)
            f_stat, f_p = stats.f_oneway(*groups)
            disparity_rows.append(
                {
                    "model": model_name,
                    "variable": cont_var,
                    "test_type": "Kruskal-Wallis",
                    "statistic": round(float(kw_h), 4),
                    "df": len(groups) - 1,
                    "p_value": float(kw_p),
                    "effect_size": f"ANOVA F = {f_stat:.4f} (p={f_p:.4g})",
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
    # Table 4: NHANES Survey-Weighted Sensitivity Analysis (WTSAFPRP / SDMVSTRA / SDMVPSU)
    # --------------------------------------------------------------------------
    weighted_prev_list = []
    weighted_strata_list = []
    for model_name, col_name in [
        ("k-Means (k=2)", "cluster_kmeans"),
        ("GMM (k=2)", "cluster_gmm"),
    ]:
        prev_df = survey_weighted_proportions(assignments_df, col_name)
        prev_df.insert(0, "model", model_name)
        weighted_prev_list.append(prev_df)

        for cat_var in ["Race_Ethnicity", "Education_Level"]:
            st_df = survey_weighted_group_disparity(assignments_df, col_name, cat_var)
            st_df.insert(0, "model", model_name)
            weighted_strata_list.append(st_df)

    w_prev_df = pd.concat(weighted_prev_list, ignore_index=True)
    w_strata_df = pd.concat(weighted_strata_list, ignore_index=True)

    w_prev_df.to_csv(EVAL_DIR / "test_survey_weighted_prevalence.csv", index=False)
    w_strata_df.to_csv(EVAL_DIR / "test_survey_weighted_disparities.csv", index=False)

    # Save executive strict-JSON summary (no bare NaN tokens)
    summary_payload = {
        "n_test": int(len(assignments_df)),
        "selected_models": selected,
        "train_derived_high_risk_indices": {
            "kmeans": int(km_high_idx),
            "gmm": int(gmm_high_idx),
            "autoencoder": int(ae_high_idx),
        },
        "test_internal_metrics": perf_rows,
        "test_intermodel_ari": ari_rows,
        "gmm_posterior_certainty": certainty_summary,
    }
    with open(EVAL_DIR / "final_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, allow_nan=False)

    # Export lightweight deployment bundle for public Streamlit deployment
    export_deploy_bundle(km_high_idx, gmm_high_idx, certainty_summary)

    print(f"\nAll final held-out evaluation tables saved to {EVAL_DIR}/")
    print(f"Lightweight aggregate-only deployment bundle exported to {DEPLOY_DIR}/")


if __name__ == "__main__":
    main()
