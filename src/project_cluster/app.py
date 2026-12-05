"""
app.py
Interactive Streamlit Dashboard for Data-Driven Cardiometabolic Phenotyping
and Sociodemographic Disparity Auditing (NHANES 2017-March 2020).

Supports both local execution (reading from artifacts/) and zero-PHI public
deployment (reading lightweight fitted models & aggregate tables from deploy_bundle/).
"""

from pathlib import Path
import json
import math
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Cardiometabolic Phenotyping Explorer | EXSU 500",
    page_icon="🫀",
    layout="wide",
)

# Resolve paths relative to repository root when invoked from any working directory
REPO_ROOT = Path(__file__).resolve().parents[2]
PREPARED_DIR = REPO_ROOT / "artifacts" / "prepared"
TUNING_DIR = REPO_ROOT / "artifacts" / "tuning"
STABILITY_DIR = REPO_ROOT / "artifacts" / "stability"
EVAL_DIR = REPO_ROOT / "artifacts" / "final_evaluation"
DEPLOY_DIR = REPO_ROOT / "deploy_bundle"

BIOMARKERS = [
    "HbA1c_Percent",
    "Triglycerides",
    "Total_Cholesterol",
    "HDL_Cholesterol",
    "BMI",
    "Systolic_BP",
]

BIOMARKER_BOUNDS: dict[str, tuple[float, float, str]] = {
    "HbA1c_Percent": (2.5, 20.0, "HbA1c (%)"),
    "Triglycerides": (10.0, 2000.0, "Fasting Triglycerides (mg/dL)"),
    "Total_Cholesterol": (50.0, 600.0, "Total Cholesterol (mg/dL)"),
    "HDL_Cholesterol": (5.0, 200.0, "HDL Cholesterol (mg/dL)"),
    "BMI": (10.0, 95.0, "Body Mass Index (kg/m²)"),
    "Systolic_BP": (60.0, 260.0, "Mean Systolic BP (mmHg)"),
}


def validate_biomarker_inputs(values: dict[str, float]) -> list[str]:
    """Validate physiological biomarker inputs; return a list of human-readable errors."""
    errors: list[str] = []
    for key, (low, high, label) in BIOMARKER_BOUNDS.items():
        if key not in values:
            errors.append(f"Missing required input: {label}.")
            continue
        val = values[key]
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
            errors.append(f"{label} must be a numeric value.")
            continue
        val_f = float(val)
        if not math.isfinite(val_f):
            errors.append(f"{label} must be a finite number (got {val}).")
        elif val_f < low or val_f > high:
            errors.append(
                f"{label} value ({val_f:g}) is outside valid physiological bounds [{low:g}, {high:g}]."
            )

    hdl_val = values.get("HDL_Cholesterol")
    tchol_val = values.get("Total_Cholesterol")
    if (
        isinstance(hdl_val, (int, float, np.number))
        and isinstance(tchol_val, (int, float, np.number))
        and not isinstance(hdl_val, bool)
        and not isinstance(tchol_val, bool)
        and math.isfinite(float(hdl_val))
        and math.isfinite(float(tchol_val))
        and float(hdl_val) >= float(tchol_val)
    ):
        errors.append("HDL Cholesterol cannot equal or exceed Total Cholesterol.")
    return errors


def compute_local_gmm_attribution(
    gmm, sample_scaled: np.ndarray, gmm_high_idx: int
) -> np.ndarray:
    """
    Model-native feature attribution for a single patient:
    Delta P(C1 | x) when each standardized biomarker is neutralized to cohort mean (Z = 0).
    """
    base_p = float(gmm.predict_proba(sample_scaled)[0, gmm_high_idx])
    deltas = np.zeros(sample_scaled.shape[1], dtype=np.float64)
    for j in range(sample_scaled.shape[1]):
        x_cf = sample_scaled.copy()
        x_cf[0, j] = 0.0
        cf_p = float(gmm.predict_proba(x_cf)[0, gmm_high_idx])
        deltas[j] = base_p - cf_p
    return deltas


def compute_local_kmeans_attribution(
    km, sample_scaled: np.ndarray, km_high_idx: int
) -> tuple[np.ndarray, float]:
    """
    Exact additive decomposition of squared Euclidean distance margin toward C1,
    plus normalized confidence margin in [0, 1].
    """
    low_idx = 1 - km_high_idx
    mu_low = km.cluster_centers_[low_idx]
    mu_high = km.cluster_centers_[km_high_idx]
    x = sample_scaled[0]
    contrib = (x - mu_low) ** 2 - (x - mu_high) ** 2
    d_low = float(np.linalg.norm(x - mu_low))
    d_high = float(np.linalg.norm(x - mu_high))
    conf = abs(d_low - d_high) / (d_low + d_high + 1e-12)
    return contrib, conf


def _resolve_file(primary: Path, fallback: Path) -> Path | None:
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    return None


@st.cache_resource
def load_models_and_scaler():
    scaler_path = _resolve_file(
        PREPARED_DIR / "biomarker_scaler.joblib",
        DEPLOY_DIR / "biomarker_scaler.joblib",
    )
    km_path = _resolve_file(
        TUNING_DIR / "fitted_train_models" / "kmeans_full_train.joblib",
        DEPLOY_DIR / "kmeans_full_train.joblib",
    )
    gmm_path = _resolve_file(
        TUNING_DIR / "fitted_train_models" / "gmm_full_train.joblib",
        DEPLOY_DIR / "gmm_full_train.joblib",
    )
    if not (scaler_path and km_path and gmm_path):
        return None

    scaler = joblib.load(scaler_path)
    km = joblib.load(km_path)
    gmm = joblib.load(gmm_path)

    orient_path = DEPLOY_DIR / "model_orientation.json"
    if orient_path.exists():
        with open(orient_path, "r", encoding="utf-8") as f:
            orient = json.load(f)
        km_high_idx = int(orient["km_high_idx"])
        gmm_high_idx = int(orient["gmm_high_idx"])
    else:
        train_raw = pd.read_parquet(PREPARED_DIR / "train_raw.parquet")
        train_scaled = pd.read_parquet(PREPARED_DIR / "train_scaled.parquet")
        X_tr = train_scaled[BIOMARKERS].to_numpy()
        hba1c_tr = train_raw["HbA1c_Percent"].to_numpy()
        km_lbls = km.predict(X_tr)
        km_high_idx = (
            1 if hba1c_tr[km_lbls == 1].mean() >= hba1c_tr[km_lbls == 0].mean() else 0
        )
        gmm_lbls = gmm.predict(X_tr)
        gmm_high_idx = (
            1 if hba1c_tr[gmm_lbls == 1].mean() >= hba1c_tr[gmm_lbls == 0].mean() else 0
        )

    return scaler, km, gmm, km_high_idx, gmm_high_idx


@st.cache_data
def load_artifacts():
    test_parquet = EVAL_DIR / "test_set_cluster_assignments.parquet"
    test_df = pd.read_parquet(test_parquet) if test_parquet.exists() else None

    def _read_csv(name: str, primary_dir: Path) -> pd.DataFrame | None:
        p = _resolve_file(primary_dir / name, DEPLOY_DIR / name)
        return pd.read_csv(p) if p is not None else None

    return {
        "test_df": test_df,
        "perf_df": _read_csv("test_internal_metrics.csv", EVAL_DIR),
        "paired_df": _read_csv("test_paired_silhouette_diffs.csv", EVAL_DIR),
        "ari_df": _read_csv("test_intermodel_ari.csv", EVAL_DIR),
        "profiles_df": _read_csv("test_clinical_biomarker_profiles.csv", EVAL_DIR),
        "adj_df": _read_csv("test_adjusted_clinical_validation.csv", EVAL_DIR),
        "ext_df": _read_csv("test_external_clinical_outcomes.csv", EVAL_DIR),
        "paired_auc_df": _read_csv("test_paired_auroc_vs_single_biomarker.csv", EVAL_DIR),
        "skew_sens_df": _read_csv("test_log_gmm_skew_sensitivity.csv", EVAL_DIR),
        "demo_logreg_df": _read_csv("test_demographics_only_logreg.csv", EVAL_DIR),
        "med_sens_df": _read_csv("test_medication_sensitivity.csv", EVAL_DIR),
        "disp_df": _read_csv("test_sociodemographic_disparities.csv", EVAL_DIR),
        "w_prev_df": _read_csv("test_survey_weighted_prevalence.csv", EVAL_DIR),
        "w_strata_df": _read_csv("test_survey_weighted_disparities.csv", EVAL_DIR),
        "gmm_imp_df": _read_csv("test_gmm_feature_importance.csv", EVAL_DIR),
        "km_imp_df": _read_csv("test_kmeans_feature_importance.csv", EVAL_DIR),
        "cal_df": _read_csv("test_gmm_posterior_calibration.csv", EVAL_DIR),
        "stab_df": _read_csv("stability_and_null_summary.csv", STABILITY_DIR),
        "boot_df": _read_csv("bootstrap_jaccard_iterations.csv", STABILITY_DIR),
    }


def main():
    st.title("🫀 Data-Driven Cardiometabolic Phenotyping & Fairness Explorer")
    st.caption(
        "EXSU 500: Fundamentals of Artificial Intelligence in Medicine (McGill University) | "
        "CDC NHANES 2017–March 2020 Adult Fasting Cohort (N = 3,515)"
    )

    # Prominent persistent disclaimer banner displayed at all times across all tabs (Sec. 5.3)
    st.warning(
        "**Course Prototype Notice:** This application is an EXSU 500 course prototype for "
        "**research and educational purposes only**. It is **not a medical device** and is "
        "**not for clinical use**, individual diagnosis, triage, or treatment selection. "
        "Do not apply to minors (<20 years), non-fasting labs, pregnant individuals, or acute inpatient settings."
    )

    loaded = load_models_and_scaler()
    if loaded is None:
        st.error(
            "Trained model artifacts were not found in `artifacts/` or `deploy_bundle/`. "
            "Run `uv run cardiometabolic-pheno all` first to generate pipeline outputs."
        )
        st.stop()

    scaler, km, gmm, km_high_idx, gmm_high_idx = loaded
    art = load_artifacts()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔬 Interactive Phenotype Simulator & Interpretability",
            "🩺 Held-Out Clinical Validation & Calibration (n=1,055)",
            "⚖️ Sociodemographic & Survey Fairness",
            "📊 Model Benchmarks & Null Audits",
        ]
    )

    # --------------------------------------------------------------------------
    # TAB 1: Interactive Endotype Simulator + Local Model Interpretability
    # --------------------------------------------------------------------------
    with tab1:
        col_in, col_out = st.columns([1, 1.35], gap="large")

        with col_in:
            st.subheader("Input Physiological Biomarkers")
            input_mode = st.radio(
                "Input Mode:",
                ["Guided Sliders", "Manual Numeric Entry (with Validation)"],
                horizontal=True,
            )

            if input_mode == "Guided Sliders":
                hba1c = st.slider("Glycated Hemoglobin — HbA1c (%)", 4.0, 14.0, 5.6, 0.1)
                tg = st.slider("Fasting Triglycerides (mg/dL)", 30, 600, 105, 5)
                tchol = st.slider("Total Cholesterol (mg/dL)", 100, 350, 185, 5)
                hdl = st.slider("HDL Cholesterol (mg/dL)", 20, 110, 52, 1)
                bmi = st.slider("Body Mass Index — BMI (kg/m²)", 16.0, 55.0, 28.5, 0.5)
                sbp = st.slider("Mean Systolic Blood Pressure (mmHg)", 85, 200, 122, 1)
            else:
                hba1c = st.number_input("Glycated Hemoglobin — HbA1c (%)", value=5.6, step=0.1)
                tg = st.number_input("Fasting Triglycerides (mg/dL)", value=105.0, step=5.0)
                tchol = st.number_input("Total Cholesterol (mg/dL)", value=185.0, step=5.0)
                hdl = st.number_input("HDL Cholesterol (mg/dL)", value=52.0, step=1.0)
                bmi = st.number_input("Body Mass Index — BMI (kg/m²)", value=28.5, step=0.5)
                sbp = st.number_input("Mean Systolic Blood Pressure (mmHg)", value=122.0, step=1.0)

        raw_values = {
            "HbA1c_Percent": float(hba1c),
            "Triglycerides": float(tg),
            "Total_Cholesterol": float(tchol),
            "HDL_Cholesterol": float(hdl),
            "BMI": float(bmi),
            "Systolic_BP": float(sbp),
        }
        validation_errors = validate_biomarker_inputs(raw_values)

        with col_out:
            st.subheader("Model Endotype Assignment, Confidence & Interpretability")
            if validation_errors:
                for err in validation_errors:
                    st.error(err)
                st.info(
                    "Adjust the biomarker values within physiological bounds to compute a valid endotype profile."
                )
            else:
                sample_df = pd.DataFrame([raw_values], columns=BIOMARKERS)
                sample_scaled = scaler.transform(sample_df)

                gmm_probs = gmm.predict_proba(sample_scaled)[0]
                p_high_gmm = float(gmm_probs[gmm_high_idx])
                p_clipped = float(np.clip(p_high_gmm, 1e-12, 1.0 - 1e-12))
                entropy_bits = -(
                    p_clipped * np.log2(p_clipped)
                    + (1.0 - p_clipped) * np.log2(1.0 - p_clipped)
                )
                conf_band = (
                    "High Confidence"
                    if (p_high_gmm >= 0.90 or p_high_gmm <= 0.10)
                    else ("Moderate Confidence" if (p_high_gmm >= 0.80 or p_high_gmm <= 0.20) else "Borderline / Uncertain")
                )

                gmm_class = (
                    "Cluster 1: High-Risk Cardiometabolic Endotype"
                    if p_high_gmm >= 0.5
                    else "Cluster 0: Lower-Risk Metabolic Profile"
                )

                km_pred_raw = int(km.predict(sample_scaled)[0])
                km_is_high = km_pred_raw == km_high_idx
                km_contrib, km_conf = compute_local_kmeans_attribution(
                    km, sample_scaled, km_high_idx
                )
                km_class = (
                    "Cluster 1: Elevated Adiposity/Lipid Risk"
                    if km_is_high
                    else "Cluster 0: Lower-Risk Profile"
                )

                m1, m2, m3 = st.columns(3)
                m1.metric(
                    "GMM (k=2) High-Risk Posterior",
                    f"{p_high_gmm * 100:.1f}%",
                    delta="High-Risk C1" if p_high_gmm >= 0.5 else "Lower-Risk C0",
                    delta_color="inverse" if p_high_gmm >= 0.5 else "normal",
                )
                m2.metric(
                    "GMM Assignment Certainty",
                    conf_band,
                    delta=f"Entropy: {entropy_bits:.2f} bits",
                    delta_color="off",
                )
                m3.metric(
                    "k-Means (k=2) Partition",
                    "Cluster 1 (High)" if km_is_high else "Cluster 0 (Low)",
                    delta=f"Distance Margin: {km_conf * 100:.1f}%",
                    delta_color="off",
                )

                st.info(
                    f"**GMM Classification:** {gmm_class}\n\n**k-Means Classification:** {km_class}"
                )

                # Local Model-Native Feature Attribution (Interpretability Artifact, Sec. 5.2 & 5.3)
                gmm_deltas = compute_local_gmm_attribution(gmm, sample_scaled, gmm_high_idx)
                interp_view = st.radio(
                    "Interpretability View:",
                    [
                        "GMM Per-Biomarker Attribution (Delta P(C1))",
                        "k-Means Centroid Distance Margin Attribution",
                        "Standardized Biomarker Z-Score Radar",
                    ],
                    horizontal=True,
                )

                if interp_view == "GMM Per-Biomarker Attribution (Delta P(C1))":
                    attr_df = pd.DataFrame(
                        {
                            "Biomarker": BIOMARKERS,
                            "Delta_P_C1_pct": gmm_deltas * 100.0,
                            "Direction": [
                                "Pushes toward High-Risk C1"
                                if d >= 0
                                else "Pushes toward Lower-Risk C0"
                                for d in gmm_deltas
                            ],
                        }
                    ).sort_values("Delta_P_C1_pct")
                    fig_attr = px.bar(
                        attr_df,
                        x="Delta_P_C1_pct",
                        y="Biomarker",
                        orientation="h",
                        color="Direction",
                        color_discrete_map={
                            "Pushes toward High-Risk C1": "#d95f02",
                            "Pushes toward Lower-Risk C0": "#2b5c8f",
                        },
                        title="Local GMM Feature Attribution: Shift in P(C1) vs. Cohort Mean (Z=0)",
                        labels={"Delta_P_C1_pct": "Probability Shift ΔP(C1) (%)"},
                        height=360,
                    )
                    fig_attr.add_vline(x=0, line_color="gray", line_dash="dash")
                    st.plotly_chart(fig_attr, use_container_width=True)
                elif interp_view == "k-Means Centroid Distance Margin Attribution":
                    km_df = pd.DataFrame(
                        {
                            "Biomarker": BIOMARKERS,
                            "Margin_Contrib": km_contrib,
                            "Direction": [
                                "Closer to High-Risk C1"
                                if c >= 0
                                else "Closer to Lower-Risk C0"
                                for c in km_contrib
                            ],
                        }
                    ).sort_values("Margin_Contrib")
                    fig_km = px.bar(
                        km_df,
                        x="Margin_Contrib",
                        y="Biomarker",
                        orientation="h",
                        color="Direction",
                        color_discrete_map={
                            "Closer to High-Risk C1": "#d95f02",
                            "Closer to Lower-Risk C0": "#2b5c8f",
                        },
                        title="Exact k-Means Attribution: (x - μ₀)² − (x - μ₁)² per Biomarker",
                        labels={"Margin_Contrib": "Squared-Distance Margin Contribution"},
                        height=360,
                    )
                    fig_km.add_vline(x=0, line_color="gray", line_dash="dash")
                    st.plotly_chart(fig_km, use_container_width=True)
                else:
                    z_vals = sample_scaled[0].tolist()
                    fig_radar = go.Figure()
                    fig_radar.add_trace(
                        go.Scatterpolar(
                            r=z_vals + [z_vals[0]],
                            theta=BIOMARKERS + [BIOMARKERS[0]],
                            fill="toself",
                            name="Simulated Profile (Z-Score)",
                        )
                    )
                    fig_radar.add_trace(
                        go.Scatterpolar(
                            r=[0] * (len(BIOMARKERS) + 1),
                            theta=BIOMARKERS + [BIOMARKERS[0]],
                            name="Training Cohort Mean (Z=0)",
                            line=dict(dash="dash", color="gray"),
                        )
                    )
                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[-2.5, 4.0])),
                        title="Standardized Biomarker Profile Relative to NHANES Training Mean",
                        height=360,
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)

    # --------------------------------------------------------------------------
    # TAB 2: Held-Out Clinical Validation & Calibration (n = 1,055)
    # --------------------------------------------------------------------------
    with tab2:
        st.subheader("Held-Out Test Cohort Stratification & Posterior Calibration (n = 1,055)")

        if art["test_df"] is not None:
            model_choice = st.radio(
                "Select Clustering Model:",
                ["GMM (k=2)", "k-Means (k=2)"],
                horizontal=True,
            )
            cluster_col = "cluster_gmm" if model_choice == "GMM (k=2)" else "cluster_kmeans"

            plot_df = art["test_df"].copy()
            plot_df["Phenotype"] = plot_df[cluster_col].map(
                {0: "Cluster 0 (Lower Risk)", 1: "Cluster 1 (High Cardiometabolic Risk)"}
            )

            c1, c2 = st.columns(2)
            with c1:
                fig_scatter = px.scatter(
                    plot_df,
                    x="HbA1c_Percent",
                    y="Triglycerides",
                    color="Phenotype",
                    opacity=0.7,
                    title=f"{model_choice}: Glycemic vs. Triglyceride Separation (Held-Out Test)",
                    labels={
                        "HbA1c_Percent": "HbA1c (%)",
                        "Triglycerides": "Triglycerides (mg/dL)",
                    },
                    color_discrete_sequence=["#2b5c8f", "#d95f02"],
                )
                st.plotly_chart(fig_scatter, use_container_width=True)

            with c2:
                ref_marker = st.selectbox(
                    "Inspect Unseen Held-Out Clinical Reference Marker:",
                    [
                        "Inflammation_CRP",
                        "eGFR",
                        "Diastolic_BP",
                        "LDL_Cholesterol",
                        "Age_Years",
                    ],
                )
                fig_box = px.box(
                    plot_df,
                    x="Phenotype",
                    y=ref_marker,
                    color="Phenotype",
                    points="outliers",
                    title=f"External Validation on Unclustered Marker: {ref_marker}",
                    color_discrete_sequence=["#2b5c8f", "#d95f02"],
                )
                st.plotly_chart(fig_box, use_container_width=True)
        elif art["profiles_df"] is not None:
            st.caption(
                "Public deployment mode: displaying aggregate held-out clinical profiles "
                "(no raw participant rows stored)."
            )
            model_choice = st.radio(
                "Select Clustering Model:",
                ["GMM (k=2)", "k-Means (k=2)"],
                horizontal=True,
            )
            prof_sub = art["profiles_df"][art["profiles_df"]["model"] == model_choice][
                ["biomarker", "role", "C0_mean_sd", "C1_mean_sd", "kw_stat", "kw_p_value"]
            ]
            st.dataframe(prof_sub, use_container_width=True, hide_index=True)

        st.markdown("---")
        c_cal, c_imp = st.columns(2)
        with c_cal:
            st.markdown("#### GMM Posterior Calibration vs. Unseen Clinical Outcomes (Wilson 95% CIs)")
            if art["cal_df"] is not None:
                cal_plot = art["cal_df"].dropna(subset=["mean_pred_prob"])
                fig_cal = go.Figure()
                if "unseen_dx_diabetes_pct" in cal_plot.columns:
                    fig_cal.add_trace(
                        go.Scatter(
                            x=cal_plot["posterior_band"],
                            y=cal_plot["unseen_dx_diabetes_pct"],
                            error_y=dict(
                                type="data",
                                symmetric=False,
                                array=cal_plot["unseen_dx_diabetes_ci95_high"] - cal_plot["unseen_dx_diabetes_pct"],
                                arrayminus=cal_plot["unseen_dx_diabetes_pct"] - cal_plot["unseen_dx_diabetes_ci95_low"],
                            ),
                            mode="lines+markers",
                            name="Unseen Dx Diabetes (DIQ010)",
                            line=dict(color="#2b5c8f", width=3),
                        )
                    )
                if "unseen_elevated_crp_pct" in cal_plot.columns:
                    fig_cal.add_trace(
                        go.Scatter(
                            x=cal_plot["posterior_band"],
                            y=cal_plot["unseen_elevated_crp_pct"],
                            error_y=dict(
                                type="data",
                                symmetric=False,
                                array=cal_plot["unseen_elevated_crp_ci95_high"] - cal_plot["unseen_elevated_crp_pct"],
                                arrayminus=cal_plot["unseen_elevated_crp_pct"] - cal_plot["unseen_elevated_crp_ci95_low"],
                            ),
                            mode="lines+markers",
                            name="Unseen Elevated hs-CRP ≥ 3 mg/L",
                            line=dict(color="#d95f02", width=3),
                        )
                    )
                if "unseen_dx_hypertension_pct" in cal_plot.columns:
                    fig_cal.add_trace(
                        go.Scatter(
                            x=cal_plot["posterior_band"],
                            y=cal_plot["unseen_dx_hypertension_pct"],
                            mode="lines+markers",
                            name="Unseen Dx Hypertension (BPQ020)",
                            line=dict(color="#1b9e77", width=2.5, dash="dash"),
                        )
                    )
                fig_cal.update_layout(
                    xaxis_title="Predicted GMM High-Risk Posterior Band P(C1 | x)",
                    yaxis_title="Observed Unseen Clinical Rate (%)",
                    height=350,
                )
                st.plotly_chart(fig_cal, use_container_width=True)
                st.dataframe(art["cal_df"], use_container_width=True, hide_index=True)

        with c_imp:
            st.markdown("#### Global Held-Out GMM Feature Importance")
            if art["gmm_imp_df"] is not None:
                fig_imp = px.bar(
                    art["gmm_imp_df"].sort_values("mean_abs_delta_prob"),
                    x="mean_abs_delta_prob",
                    y="biomarker",
                    orientation="h",
                    title="Mean |ΔP(C1)| When Neutralizing Each Biomarker (n = 1,055)",
                    labels={
                        "mean_abs_delta_prob": "Mean Absolute Shift in P(C1)",
                        "biomarker": "Biomarker",
                    },
                    color_discrete_sequence=["#2b5c8f"],
                    height=350,
                )
                st.plotly_chart(fig_imp, use_container_width=True)
                st.dataframe(art["gmm_imp_df"], use_container_width=True, hide_index=True)

        if art["paired_auc_df"] is not None:
            st.markdown("#### Paired Bootstrap AUROC: GMM P(C1) vs. Single Continuous Biomarkers")
            st.dataframe(art["paired_auc_df"], use_container_width=True, hide_index=True)
        if art["ext_df"] is not None:
            st.markdown("#### Unseen Clinical Diagnoses & Baseline Comparison (AUROC, Wilson & Woolf 95% CIs)")
            st.dataframe(art["ext_df"], use_container_width=True, hide_index=True)
        if art["adj_df"] is not None:
            st.markdown("#### Covariate-Adjusted Unseen Biomarker Checks (Age & BMI Adjustment)")
            st.dataframe(art["adj_df"], use_container_width=True, hide_index=True)
        if art["med_sens_df"] is not None:
            st.markdown("#### Medication-Naive Sensitivity Subgroup (No Diabetes, BP, or Lipid Meds)")
            st.dataframe(art["med_sens_df"], use_container_width=True, hide_index=True)

    # --------------------------------------------------------------------------
    # TAB 3: Sociodemographic & Survey Fairness
    # --------------------------------------------------------------------------
    with tab3:
        st.subheader(
            "Direct Confounding Audit (Demographics-Only Logistic Regression) & Disparity Tests"
        )
        if art["demo_logreg_df"] is not None:
            st.markdown("#### Can Sociodemographics Alone Reconstruct Cluster Membership? (Train → Held-Out Test)")
            st.dataframe(art["demo_logreg_df"], use_container_width=True, hide_index=True)

        st.markdown("#### Sociodemographic Disparity Hypothesis Tests (BH-FDR & Variance Explained V² / ε²)")
        if art["disp_df"] is not None:
            st.dataframe(art["disp_df"], use_container_width=True, hide_index=True)

        col_w1, col_w2 = st.columns(2)
        with col_w1:
            st.markdown("#### NHANES Survey-Weighted National Prevalence (`WTSAFPRP`)")
            if art["w_prev_df"] is not None:
                st.dataframe(art["w_prev_df"], use_container_width=True, hide_index=True)

        with col_w2:
            st.markdown("#### Subgroup High-Risk Cluster (`C1`) Prevalence")
            if art["w_strata_df"] is not None:
                sel_model_w = st.selectbox(
                    "Model for Subgroup Breakdown:", ["GMM (k=2)", "k-Means (k=2)"]
                )
                sel_var_w = st.selectbox(
                    "Sociodemographic Dimension:", ["Education_Level", "Race_Ethnicity"]
                )
                sub_w = art["w_strata_df"][
                    (art["w_strata_df"]["model"] == sel_model_w)
                    & (art["w_strata_df"]["sociodemographic_var"] == sel_var_w)
                ]
                fig_bar = px.bar(
                    sub_w,
                    x="stratum",
                    y=["cluster_1_unweighted_pct", "cluster_1_weighted_pct"],
                    barmode="group",
                    title=f"{sel_model_w}: High-Risk Endotype (C1) % by {sel_var_w}",
                    labels={
                        "value": "Prevalence (%)",
                        "stratum": sel_var_w,
                        "variable": "Estimate Type",
                    },
                )
                st.plotly_chart(fig_bar, use_container_width=True)

    # --------------------------------------------------------------------------
    # TAB 4: Model Benchmarks & Stability Audits
    # --------------------------------------------------------------------------
    with tab4:
        st.subheader(
            "100-Bootstrap Jaccard Stability & Permutation Null Benchmarks (n = 2,460)"
        )
        if art["stab_df"] is not None:
            st.dataframe(art["stab_df"], use_container_width=True, hide_index=True)

        if art["boot_df"] is not None:
            fig_boot = px.box(
                art["boot_df"],
                x="model_family",
                y="mean_jaccard",
                color="model_family",
                title="100-Iteration Bootstrap Cluster Stability (Hungarian-Matched Jaccard Similarity)",
                labels={
                    "model_family": "Model Family",
                    "mean_jaccard": "Mean Jaccard Similarity",
                },
            )
            fig_boot.add_hline(
                y=0.75,
                line_dash="dash",
                line_color="red",
                annotation_text="Hennig Stability Threshold (0.75)",
            )
            st.plotly_chart(fig_boot, use_container_width=True)

        st.subheader("Held-Out Test Set Internal Metrics: Clinical Baselines & Models (n = 1,055)")
        if art["perf_df"] is not None:
            st.dataframe(art["perf_df"], use_container_width=True, hide_index=True)
        if art["paired_df"] is not None:
            st.markdown("#### Paired Bootstrap Silhouette Differences (300x)")
            st.dataframe(art["paired_df"], use_container_width=True, hide_index=True)
        if art["skew_sens_df"] is not None:
            st.markdown("#### GMM Skewness & k=1 vs. k=2 BIC Sensitivity (Raw vs. Log-Transformed TG & HbA1c)")
            st.dataframe(art["skew_sens_df"], use_container_width=True, hide_index=True)
        if art["ari_df"] is not None:
            st.markdown("#### Inter-Model & Clinical Baseline Agreement (Adjusted Rand Index)")
            st.dataframe(art["ari_df"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
