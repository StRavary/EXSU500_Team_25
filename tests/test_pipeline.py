"""
Unit and smoke tests for the EXSU 500 cardiometabolic phenotyping pipeline.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

PKG_DIR = Path(__file__).resolve().parents[1] / "src" / "project_cluster"


def _load_mod(filename: str):
    spec = spec_from_file_location(filename.replace(".py", ""), PKG_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benjamini_hochberg_monotonic_and_bounded():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    p_vals = [0.001, 0.04, 0.03, 0.50, 0.80]
    q_vals = mod04.benjamini_hochberg(p_vals)
    assert len(q_vals) == len(p_vals)
    assert all(0.0 <= q <= 1.0 for q in q_vals)
    # q-values must never be smaller than raw p-values
    assert all(q >= p - 1e-12 for p, q in zip(p_vals, q_vals))
    # Order preserved for sorted p-values
    order = np.argsort(p_vals)
    q_sorted = [q_vals[i] for i in order]
    assert q_sorted == sorted(q_sorted)


def test_cramers_v_bounds_and_perfect_association():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    # Independent table -> V near 0
    ct_indep = pd.DataFrame([[50, 50], [50, 50]])
    assert mod04.cramers_v(ct_indep) == 0.0
    # Strong association -> V close to 1
    ct_strong = pd.DataFrame([[100, 0], [0, 100]])
    assert mod04.cramers_v(ct_strong) > 0.95


def test_hungarian_jaccard_permutation_invariance():
    mod03 = _load_mod("03_stability_and_null.py")
    ref = np.array([0, 0, 0, 1, 1, 1])
    swapped = np.array([1, 1, 1, 0, 0, 0])
    mean_j, per_c = mod03.hungarian_jaccard(ref, swapped, k=2)
    assert np.isclose(mean_j, 1.0)
    assert all(np.isclose(j, 1.0) for j in per_c)


def test_survey_weighted_proportions_sums_to_100():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    df = pd.DataFrame(
        {
            "cluster": [0, 0, 1, 1, 0, 1, 0, 1],
            "WTSAFPRP": [100.0, 200.0, 300.0, 400.0, 150.0, 250.0, 120.0, 180.0],
            "SDMVSTRA": [1, 1, 1, 1, 2, 2, 2, 2],
            "SDMVPSU": [1, 2, 1, 2, 1, 2, 1, 2],
        }
    )
    out = mod04.survey_weighted_proportions(df, "cluster")
    assert len(out) == 2
    assert np.isclose(out["weighted_pct"].sum(), 100.0, atol=0.05)
    assert (out["weighted_se_pct"] >= 0.0).all()


def test_kmeans_margin_attribution_exact_additivity():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(-2, 0.5, (40, 6)), rng.normal(2, 0.5, (40, 6))])
    km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)
    contrib = mod04.compute_kmeans_margin_attributions(km, X, high_idx=1)
    assert contrib.shape == X.shape
    # Sum of per-feature contributions must equal exact squared distance margin
    d_low_sq = np.sum((X - km.cluster_centers_[0]) ** 2, axis=1)
    d_high_sq = np.sum((X - km.cluster_centers_[1]) ** 2, axis=1)
    np.testing.assert_allclose(contrib.sum(axis=1), d_low_sq - d_high_sq, atol=1e-10)


def test_gmm_feature_attributions_shape_and_finite():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(-1.5, 0.6, (50, 6)), rng.normal(1.5, 0.6, (50, 6))])
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=7).fit(X)
    dp, dl = mod04.compute_gmm_feature_attributions(gmm, X, high_idx=1)
    assert dp.shape == X.shape and dl.shape == X.shape
    assert np.all(np.isfinite(dp)) and np.all(np.isfinite(dl))


def test_app_input_validation_catches_invalid_values():
    app_mod = _load_mod("app.py")
    valid = {
        "HbA1c_Percent": 5.6,
        "Triglycerides": 105.0,
        "Total_Cholesterol": 185.0,
        "HDL_Cholesterol": 52.0,
        "BMI": 28.5,
        "Systolic_BP": 122.0,
    }
    assert app_mod.validate_biomarker_inputs(valid) == []

    # Out-of-range + NaN + HDL >= Total Cholesterol
    bad = dict(valid, HbA1c_Percent=-1.0, BMI=float("nan"), HDL_Cholesterol=200.0)
    errs = app_mod.validate_biomarker_inputs(bad)
    assert len(errs) >= 3


def test_wilson_ci_bounds():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    lo, hi = mod04.wilson_ci(15, 30)
    assert 30.0 < lo < 50.0 < hi < 70.0
    lo0, hi0 = mod04.wilson_ci(0, 50)
    assert lo0 == 0.0 and 0.0 < hi0 < 10.0


def test_clinical_rule_baselines():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    df = pd.DataFrame(
        {
            "Gender": ["Male", "Female"],
            "HbA1c_Percent": [5.2, 7.4],
            "BMI": [22.0, 34.0],
            "Waist_cm": [82.0, 99.0],
            "Triglycerides": [80.0, 210.0],
            "HDL_Cholesterol": [60.0, 42.0],
            "Systolic_BP": [112.0, 142.0],
            "Diastolic_BP": [70.0, 90.0],
            "Fasting_Glucose": [88.0, 145.0],
            "Med_Diabetes": [0.0, 1.0],
            "Med_BP": [0.0, 1.0],
            "Med_Cholesterol": [0.0, 0.0],
        }
    )
    rules = mod04.compute_clinical_rule_baselines(df)
    assert rules["rule_hba1c_65"].tolist() == [0, 1]
    assert rules["rule_bmi_30"].tolist() == [0, 1]
    assert rules["rule_atp3_mets"].tolist() == [0, 1]


def test_ols_coef_t_test_recovers_slope():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    rng = np.random.default_rng(123)
    x = rng.normal(size=200)
    z = rng.normal(size=200)
    y = 1.0 + 2.5 * x - 0.8 * z + rng.normal(scale=0.1, size=200)
    X = np.column_stack([np.ones(200), x, z])
    beta, se, p_val = mod04.ols_coef_t_test(y, X, coef_idx=1)
    assert abs(beta - 2.5) < 0.05
    assert se > 0 and p_val < 1e-20


def test_woolf_or_ci_ordering():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    or_val, lo, hi = mod04.woolf_or_ci(tp=60, fn=20, tn=80, fp=20)
    assert lo < or_val < hi
    assert or_val > 10.0


def test_paired_bootstrap_auroc_diff_detects_stronger_predictor():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    rng = np.random.default_rng(42)
    y = np.array([0] * 100 + [1] * 100)
    score_good = y + rng.normal(0, 0.3, size=200)
    score_weak = rng.normal(0, 1.0, size=200)
    res = mod04.paired_bootstrap_auroc_diff(y, score_good, score_weak, n_boot=100, seed=42)
    assert res["delta_auroc"] > 0.3
    assert res["delta_ci95_low"] > 0.0
    assert res["paired_p"] < 0.05


def test_cli_help_runs_cleanly():
    res = subprocess.run(
        [sys.executable, "-m", "project_cluster.cli", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "cardiometabolic-pheno" in res.stdout
    assert "figures" in res.stdout


def test_table1_one_row_per_continuous_variable_across_groups():
    mod01 = _load_mod("01_prepare_cohort.py")
    a = pd.DataFrame({"Age_Years": [30.0, 40.0, np.nan], "Gender": ["Male", "Female", "Male"]})
    b = pd.DataFrame({"Age_Years": [50.0, 60.0], "Gender": ["Female", "Female"]})
    t1 = mod01.summarise_characteristics({"A": a, "B": b})
    age_rows = t1[t1["variable"] == "Age_Years"]
    # Different missing counts per group must not split the variable into several rows
    assert len(age_rows) == 1
    assert "missing n=1" in age_rows["A"].iloc[0]
    assert "missing n=0" in age_rows["B"].iloc[0]


def test_atp3_measurement_only_ignores_medication():
    mod04 = _load_mod("04_evaluate_test_and_disparities.py")
    # Measured values all normal, but every medication flag is on
    df = pd.DataFrame(
        {
            "Gender": ["Male"],
            "HbA1c_Percent": [5.2],
            "BMI": [24.0],
            "Waist_cm": [90.0],
            "Triglycerides": [100.0],
            "HDL_Cholesterol": [55.0],
            "Systolic_BP": [115.0],
            "Diastolic_BP": [70.0],
            "Fasting_Glucose": [90.0],
            "Med_Cholesterol": [1.0],
            "Med_BP": [1.0],
            "Med_Diabetes": [1.0],
        }
    )
    rules = mod04.compute_clinical_rule_baselines(df)
    assert rules["rule_atp3_mets"][0] == 1  # guideline counts medication: 3 criteria met
    assert rules["rule_atp3_measurement_only"][0] == 0  # measurements alone: 0 criteria
