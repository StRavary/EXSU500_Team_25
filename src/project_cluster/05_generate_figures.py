"""
05_generate_figures.py
Generates 300-DPI publication-ready figures for the IEEE manuscript and technical
report into figures/:
  - fig1_model_benchmarks_stability.png
  - fig2_clinical_validation_endotypes.png
  - fig3_interpretability_and_calibration.png
  - fig4_sociodemographic_disparities_weighted.png
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TUNING_DIR = Path("artifacts") / "tuning"
STABILITY_DIR = Path("artifacts") / "stability"
EVAL_DIR = Path("artifacts") / "final_evaluation"
FIGURES_DIR = Path("figures")

BIOMARKERS = [
    "HbA1c_Percent",
    "Triglycerides",
    "Total_Cholesterol",
    "HDL_Cholesterol",
    "BMI",
    "Systolic_BP",
]

PRETTY_BIOMARKER = {
    "HbA1c_Percent": "HbA1c (%)",
    "Triglycerides": "Triglycerides",
    "Total_Cholesterol": "Total Chol.",
    "HDL_Cholesterol": "HDL Chol.",
    "BMI": "BMI",
    "Systolic_BP": "Systolic BP",
}

COLOR_LOW = "#2b5c8f"
COLOR_HIGH = "#d95f02"
COLOR_NEUTRAL = "#4d4d4d"
COLOR_AE = "#7570b3"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)


def plot_fig1_benchmarks_and_stability() -> None:
    """2-panel figure: (A) 5-Fold CV Silhouette across k=2..6; (B) 100x Bootstrap Jaccard Stability."""
    cv_df = pd.read_csv(TUNING_DIR / "cv_summary.csv")
    boot_df = pd.read_csv(STABILITY_DIR / "bootstrap_jaccard_iterations.csv")
    stab_df = pd.read_csv(STABILITY_DIR / "stability_and_null_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Panel A: 5-Fold CV Silhouette vs k, all families in the same ambient 6D space.
    # The Autoencoder's latent-space Silhouette (its selection metric) is not comparable
    # with the other families' 6D values, so it is drawn faintly and labelled as such.
    has_ambient = "mean_val_silhouette_ambient" in cv_df.columns
    ae_2d = cv_df[(cv_df["model_family"] == "Autoencoder") & (cv_df["bottleneck_dim"] == 2.0)]
    ae_3d = cv_df[(cv_df["model_family"] == "Autoencoder") & (cv_df["bottleneck_dim"] == 3.0)]
    mean_col = "mean_val_silhouette_ambient" if has_ambient else "mean_val_silhouette"
    sd_col = "sd_val_silhouette_ambient" if has_ambient else "sd_val_silhouette"
    series = [
        ("k-Means", cv_df[cv_df["model_family"] == "k-Means"], COLOR_LOW, "o", "-", 1.0),
        ("GMM (full cov)", cv_df[cv_df["model_family"] == "GMM"], COLOR_HIGH, "s", "-", 1.0),
    ]
    if has_ambient:
        series += [
            ("Autoencoder 2D (6D Silhouette)", ae_2d, COLOR_AE, "^", "--", 1.0),
            ("Autoencoder 3D (6D Silhouette)", ae_3d, "#1b9e77", "D", ":", 1.0),
        ]
    for label, sub, color, marker, ls, alpha in series:
        sub = sub.sort_values("k")
        ax1.errorbar(
            sub["k"],
            sub[mean_col],
            yerr=sub[sd_col],
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=1.8,
            capsize=3,
            alpha=alpha,
        )
    # Latent-space values: shown for transparency, visually de-emphasised
    for label, sub, color, marker in [
        ("Autoencoder 2D (latent space, not comparable)", ae_2d, COLOR_AE, "^"),
        ("Autoencoder 3D (latent space, not comparable)", ae_3d, "#1b9e77", "D"),
    ]:
        sub = sub.sort_values("k")
        ax1.plot(
            sub["k"],
            sub["mean_val_silhouette"],
            color=color,
            marker=marker,
            markerfacecolor="none",
            linestyle=(0, (1, 3)),
            linewidth=1.0,
            alpha=0.45,
            label=label,
        )
    ax1.set_xticks([2, 3, 4, 5, 6])
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel(
        "5-Fold Validation Silhouette, 6D Space (Mean ± SD)"
        if has_ambient
        else "5-Fold Validation Silhouette (Mean ± SD)"
    )
    ax1.set_title("A. 5-Fold CV Cluster Selection (Train n = 2,460)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(
        frameon=False, fontsize=7.0, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14)
    )

    # Panel B: 100-Bootstrap Jaccard Stability
    order = ["GMM", "k-Means", "Autoencoder"]
    data = [boot_df[boot_df["model_family"] == m]["mean_jaccard"].to_numpy() for m in order]
    bp = ax2.boxplot(
        data,
        tick_labels=["GMM\n(k=2)", "k-Means\n(k=2)", "Autoencoder\n(k=2, 2D)"],
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color="black", linewidth=1.6),
    )
    for patch, col in zip(bp["boxes"], [COLOR_HIGH, COLOR_LOW, COLOR_AE]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    ax2.axhline(0.75, color="#c0392b", linestyle="--", linewidth=1.4, label="Hennig Stability Threshold (0.75)")
    for idx, m in enumerate(order, start=1):
        row = stab_df[stab_df["model_family"] == m].iloc[0]
        pct75 = f" · {row['boot_jaccard_pct_ge75']:.0f}%≥.75" if "boot_jaccard_pct_ge75" in row else ""
        c1_txt = (
            f"\nC1 {row['boot_jaccard_C1_mean']:.3f} · {row['boot_jaccard_C1_pct_ge75']:.0f}%≥.75"
            if "boot_jaccard_C1_mean" in row and pd.notna(row["boot_jaccard_C1_mean"])
            else ""
        )
        if m == "GMM" and "perm_p_bic" in row and pd.notna(row["perm_p_bic"]):
            lbl_txt = f"Mean {row['boot_jaccard_mean']:.3f}{pct75}{c1_txt}\nSil p={row['perm_p_ambient']:.3f}\nBIC p≤{row['perm_p_bic']:.3f}"
        else:
            lbl_txt = f"Mean {row['boot_jaccard_mean']:.3f}{pct75}{c1_txt}\nSil p={row['perm_p_ambient']:.3f}"
        ax2.text(
            idx,
            0.11,
            lbl_txt,
            ha="center",
            va="bottom",
            fontsize=6.8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )
    ax2.set_ylim(0.08, 1.06)
    ax2.set_ylabel("Hungarian-Matched Jaccard Similarity (100x)")
    ax2.set_title("B. Bootstrap Assignment Stability & Permutation Null")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.3, loc="center left")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_model_benchmarks_stability.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_clinical_validation() -> None:
    """2-panel figure: (A) GMM & k-Means High-Risk Z-score shift; (B) Unseen Clinical Reference Validation."""
    test_df = pd.read_parquet(EVAL_DIR / "test_set_cluster_assignments.parquet")
    scaler_stats = pd.read_json(Path("artifacts") / "prepared" / "split_manifest.json", typ="series")
    means = scaler_stats["train_means"]
    stds = scaler_stats["train_stds"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Panel A: Mean Standardized Z-score profiles for GMM C0 vs C1 on held-out test
    z_c0 = []
    z_c1 = []
    for bm in BIOMARKERS:
        z_vals = (test_df[bm] - means[bm]) / stds[bm]
        z_c0.append(z_vals[test_df["cluster_gmm"] == 0].mean())
        z_c1.append(z_vals[test_df["cluster_gmm"] == 1].mean())

    y_pos = np.arange(len(BIOMARKERS))
    bar_h = 0.36
    ax1.barh(y_pos + bar_h / 2, z_c0, height=bar_h, color=COLOR_LOW, label="GMM C0: Lower Risk (n=832)")
    ax1.barh(y_pos - bar_h / 2, z_c1, height=bar_h, color=COLOR_HIGH, label="GMM C1: High-Risk Endotype (n=223)")
    ax1.axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([PRETTY_BIOMARKER[b] for b in BIOMARKERS])
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Standardized Biomarker Z-Score (Held-Out Test)")
    ax1.set_title("A. Held-Out Biomarker Separation (GMM k=2, n = 1,055)")
    ax1.set_ylim(len(BIOMARKERS) - 0.1, -0.6)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.2, loc="lower right")

    # Panel B: External Clinical Validation on Unseen Biomarkers (normalized % change C1 vs C0)
    unseen_vars = [
        ("Inflammation_CRP", "hs-CRP\n(mg/L)"),
        ("Diastolic_BP", "Diastolic BP\n(mmHg)"),
        ("eGFR", "eGFR\n(mL/min/1.73m²)"),
        ("LDL_Cholesterol", "LDL Chol.\n(mg/dL)"),
    ]
    gmm_pct_diff = []
    km_pct_diff = []
    for col, _ in unseen_vars:
        g0 = test_df.loc[test_df["cluster_gmm"] == 0, col].dropna().mean()
        g1 = test_df.loc[test_df["cluster_gmm"] == 1, col].dropna().mean()
        gmm_pct_diff.append((g1 - g0) / g0 * 100.0)

        k0 = test_df.loc[test_df["cluster_kmeans"] == 0, col].dropna().mean()
        k1 = test_df.loc[test_df["cluster_kmeans"] == 1, col].dropna().mean()
        km_pct_diff.append((k1 - k0) / k0 * 100.0)

    x_pos = np.arange(len(unseen_vars))
    w = 0.35
    b1 = ax2.bar(x_pos - w / 2, gmm_pct_diff, width=w, color=COLOR_HIGH, label="GMM (k=2) C1 vs. C0")
    b2 = ax2.bar(x_pos + w / 2, km_pct_diff, width=w, color=COLOR_LOW, label="k-Means (k=2) C1 vs. C0")
    ax2.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl for _, lbl in unseen_vars])
    ax2.set_ylabel("Relative Mean Shift in High-Risk C1 vs. C0 (%)")
    ax2.set_ylim(-15, 134)
    ax2.set_title("B. External Validation on Unclustered Clinical Markers")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, fontsize=8.3, loc="upper right")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 2.0 if h >= 0 else -2.0
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + offset,
                f"{h:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.8,
            )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_clinical_validation_endotypes.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_interpretability_and_calibration() -> None:
    """2-panel figure: (A) Global GMM Feature Attribution; (B) GMM Posterior Calibration vs Unseen Clinical Risk."""
    imp_df = pd.read_csv(EVAL_DIR / "test_gmm_feature_importance.csv").sort_values(
        "mean_abs_delta_prob", ascending=True
    )
    cal_df = pd.read_csv(EVAL_DIR / "test_gmm_posterior_calibration.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Global GMM Feature Importance (mean |Delta P(C1)|)
    bars = ax1.barh(
        [PRETTY_BIOMARKER[b] for b in imp_df["biomarker"]],
        imp_df["mean_abs_delta_prob"] * 100.0,
        color=COLOR_LOW,
        alpha=0.88,
    )
    for bar, val in zip(bars, imp_df["mean_abs_delta_prob"] * 100.0):
        ax1.text(
            val + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=8.3,
        )
    ax1.set_xlim(0, max(imp_df["mean_abs_delta_prob"] * 100.0) * 1.22)
    ax1.set_xlabel("Mean Absolute Shift in P(C1) Upon Mean-Neutralization (%)")
    ax1.set_title("A. Global GMM Interpretability: Biomarker Attribution")
    ax1.grid(axis="x", alpha=0.25)

    # Panel B: GMM Posterior Calibration vs. TRULY UNSEEN Clinical Outcomes (with Wilson 95% CIs)
    valid_cal = cal_df.dropna(subset=["mean_pred_prob"]).copy()
    x = np.arange(len(valid_cal))

    def _err(vals, lo, hi):
        return [np.maximum(0.0, vals - lo), np.maximum(0.0, hi - vals)]

    ax2.errorbar(
        x - 0.06,
        valid_cal["unseen_dx_diabetes_pct"],
        yerr=_err(
            valid_cal["unseen_dx_diabetes_pct"],
            valid_cal["unseen_dx_diabetes_ci95_low"],
            valid_cal["unseen_dx_diabetes_ci95_high"],
        ),
        marker="s",
        linewidth=2.1,
        capsize=3,
        color=COLOR_LOW,
        label="Unseen Dx Diabetes (AUROC 0.866)",
    )
    ax2.errorbar(
        x,
        valid_cal["unseen_elevated_crp_pct"],
        yerr=_err(
            valid_cal["unseen_elevated_crp_pct"],
            valid_cal["unseen_elevated_crp_ci95_low"],
            valid_cal["unseen_elevated_crp_ci95_high"],
        ),
        marker="o",
        linewidth=2.1,
        capsize=3,
        color=COLOR_HIGH,
        label="Unseen hs-CRP ≥ 3 mg/L (AUROC 0.702)",
    )
    ax2.errorbar(
        x + 0.06,
        valid_cal["unseen_dx_hypertension_pct"],
        yerr=_err(
            valid_cal["unseen_dx_hypertension_pct"],
            valid_cal["unseen_dx_hypertension_ci95_low"],
            valid_cal["unseen_dx_hypertension_ci95_high"],
        ),
        marker="^",
        linewidth=1.8,
        linestyle="--",
        capsize=3,
        color="#1b9e77",
        label="Unseen Dx Hypertension (AUROC 0.640)",
    )
    ax2_twin = ax2.twinx()
    ax2_twin.bar(
        x,
        valid_cal["cohort_pct"],
        width=0.48,
        color="#bdc3c7",
        alpha=0.30,
        label="Test Cohort Share (%)",
    )
    ax2_twin.set_ylabel("Held-Out Test Cohort Share (%)", color="#666666")
    ax2_twin.set_ylim(0, 100)
    ax2_twin.spines["top"].set_visible(False)

    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [f"{b}\n(n={n})" for b, n in zip(valid_cal["posterior_band"], valid_cal["n_patients"])],
        fontsize=8.0,
    )
    ax2.set_xlabel("Predicted GMM High-Risk Posterior Band P(C1 | x)")
    ax2.set_ylabel("Unseen Clinical Outcome Rate (% ± Wilson 95% CI)")
    ax2.set_ylim(0, 108)
    ax2.set_title("B. Unseen Outcome Rates by GMM Posterior Band (n = 1,055)")
    ax2.grid(axis="y", alpha=0.25)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_interpretability_and_calibration.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_sociodemographic_disparities() -> None:
    """2-panel figure: Unweighted vs NHANES Survey-Weighted High-Risk GMM (k=2) C1 Prevalence by Education & Race."""
    w_df = pd.read_csv(EVAL_DIR / "test_survey_weighted_disparities.csv")
    gmm_w = w_df[w_df["model"] == "GMM (k=2)"].copy()

    # Panel titles are computed from the (unweighted) BH-FDR disparity tests, not hard-coded
    disp_df = pd.read_csv(EVAL_DIR / "test_sociodemographic_disparities.csv")

    def _test_label(var: str) -> str:
        r = disp_df[(disp_df["model"] == "GMM (k=2)") & (disp_df["variable"] == var)]
        if r.empty:
            return ""
        r = r.iloc[0]
        return f"({r['effect_size']}, unweighted q = {r['fdr_q_value']:.2g})"

    edu_order = [
        "Less than 9th grade",
        "9-11th grade (Includes 12th grade with no diploma)",
        "High school graduate/GED or equivalent",
        "Some college or AA degree",
        "College graduate or above",
    ]
    edu_short = [
        "< 9th Grade",
        "9–11th Grade",
        "High School / GED",
        "Some College / AA",
        "College Grad+",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # Panel A: Education Level
    edu_sub = (
        gmm_w[gmm_w["sociodemographic_var"] == "Education_Level"]
        .set_index("stratum")
        .reindex(edu_order)
        .reset_index()
    )
    y_e = np.arange(len(edu_sub))
    h = 0.36
    ax1.barh(y_e - h / 2, edu_sub["cluster_1_unweighted_pct"], height=h, color="#95a5a6", label="Unweighted Test (%)")
    ax1.barh(y_e + h / 2, edu_sub["cluster_1_weighted_pct"], height=h, color=COLOR_HIGH, label="NHANES Survey-Weighted (%)")
    ax1.set_yticks(y_e)
    ax1.set_yticklabels(edu_short)
    ax1.invert_yaxis()
    ax1.set_xlabel("High-Risk Endotype (GMM C1) Prevalence (%)")
    ax1.set_title(f"A. Educational Attainment {_test_label('Education_Level')}", fontsize=9.5)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(frameon=False, fontsize=8.3, loc="lower right")

    # Panel B: Race / Ethnicity
    race_sub = gmm_w[gmm_w["sociodemographic_var"] == "Race_Ethnicity"].sort_values(
        "cluster_1_weighted_pct", ascending=False
    )
    y_r = np.arange(len(race_sub))
    race_labels = [
        s.replace("Other Race - Including Multi-Racial", "Other / Multi-Racial")
        for s in race_sub["stratum"]
    ]
    ax2.barh(y_r - h / 2, race_sub["cluster_1_unweighted_pct"], height=h, color="#95a5a6", label="Unweighted Test (%)")
    ax2.barh(y_r + h / 2, race_sub["cluster_1_weighted_pct"], height=h, color=COLOR_LOW, label="NHANES Survey-Weighted (%)")
    ax2.set_yticks(y_r)
    ax2.set_yticklabels(race_labels)
    ax2.invert_yaxis()
    ax2.set_xlim(
        0,
        float(np.nanmax(race_sub[["cluster_1_unweighted_pct", "cluster_1_weighted_pct"]].to_numpy())) * 1.25,
    )
    ax2.set_xlabel("High-Risk Endotype (GMM C1) Prevalence (%)")
    ax2.set_title(f"B. Race / Ethnicity {_test_label('Race_Ethnicity')}", fontsize=9.5)
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.2, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_sociodemographic_disparities_weighted.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_benchmarks_and_stability()
    plot_fig2_clinical_validation()
    plot_fig3_interpretability_and_calibration()
    plot_fig4_sociodemographic_disparities()
    print(f"Saved 4 publication-ready 300-DPI figures to {FIGURES_DIR}/")


if __name__ == "__main__":
    main()
