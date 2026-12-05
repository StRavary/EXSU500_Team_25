"""
01_prepare_cohort.py
Cohort filtering, automatic CDC survey-design merging (WTSAFPRP, SDMVSTRA, SDMVPSU),
leakage-free stratified 70/30 partitioning, and training-only Z-score scaling
for the NHANES 2017–March 2020 cardiometabolic phenotyping study.
"""

from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------------------
# Configuration & Constants
# ------------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.30
EXPECTED_N_COHORT = 3515  # N reported in the manuscript for the 2017-March 2020 release

DATA_DIR = Path("data")
RAW_CSV_PATH = DATA_DIR / "Nhanes_Phenotype_Analytical_Matrix.csv"
SURVEY_CACHE_PATH = DATA_DIR / "nhanes_survey_weights_cache.parquet"
CLINICAL_OUTCOMES_CACHE_PATH = DATA_DIR / "nhanes_clinical_outcomes_cache.parquet"
ARTIFACTS_DIR = Path("artifacts") / "prepared"

CDC_BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"
CDC_P_DEMO_URL = f"{CDC_BASE_URL}/P_DEMO.xpt"
CDC_P_TRIGLY_URL = f"{CDC_BASE_URL}/P_TRIGLY.xpt"
CDC_P_DIQ_URL = f"{CDC_BASE_URL}/P_DIQ.xpt"
CDC_P_BPQ_URL = f"{CDC_BASE_URL}/P_BPQ.xpt"
CDC_P_MCQ_URL = f"{CDC_BASE_URL}/P_MCQ.xpt"
CDC_P_BMX_URL = f"{CDC_BASE_URL}/P_BMX.xpt"
CDC_P_GLU_URL = f"{CDC_BASE_URL}/P_GLU.xpt"

BIOMARKERS = [
    "HbA1c_Percent",
    "Triglycerides",
    "Total_Cholesterol",
    "HDL_Cholesterol",
    "BMI",
    "Systolic_BP",
]

SOCIODEMOGRAPHICS = [
    "Gender",
    "Race_Ethnicity",
    "Education_Level",
    "Income_Poverty_Ratio",
]

SECONDARY_CLINICAL = [
    "eGFR",
    "Inflammation_CRP",
    "Diastolic_BP",
    "LDL_Cholesterol",
]

SURVEY_DESIGN_COLS = [
    "WTSAFPRP",
    "SDMVSTRA",
    "SDMVPSU",
]


def load_survey_design_weights(cache_path: Path) -> pd.DataFrame:
    """
    Retrieve WTSAFPRP (fasting subsample weight), SDMVSTRA (stratum), and SDMVPSU (PSU)
    directly from CDC 2017-March 2020 XPT files and cache locally for reproducibility.
    """
    if cache_path.exists():
        print(f"Loading cached NHANES survey design weights from {cache_path}...")
        return pd.read_parquet(cache_path)

    print("Fetching NHANES 2017-March 2020 survey design variables from CDC...")
    demo = pd.read_sas(CDC_P_DEMO_URL, format="xport")[["SEQN", "SDMVSTRA", "SDMVPSU"]]
    trig = pd.read_sas(CDC_P_TRIGLY_URL, format="xport")[["SEQN", "WTSAFPRP"]]

    survey_df = demo.merge(trig, on="SEQN", how="left").rename(columns={"SEQN": "ID"})
    survey_df["ID"] = survey_df["ID"].astype("int64")
    survey_df["SDMVSTRA"] = survey_df["SDMVSTRA"].astype("int64")
    survey_df["SDMVPSU"] = survey_df["SDMVPSU"].astype("int64")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    survey_df.to_parquet(cache_path, index=False)
    print(f"Cached survey design weights to {cache_path}")
    return survey_df


def load_external_clinical_outcomes(cache_path: Path) -> pd.DataFrame:
    """
    Retrieve unseen CDC NHANES 2017-March 2020 clinical diagnoses (diabetes, hypertension,
    CVD), medication status, waist circumference, and fasting glucose for external
    validation, NCEP ATP III baseline comparison, and medication-naive sensitivity checks.
    """
    if cache_path.exists():
        print(f"Loading cached NHANES external clinical outcomes from {cache_path}...")
        return pd.read_parquet(cache_path)

    print("Fetching NHANES 2017-March 2020 external clinical & medication files from CDC...")
    diq = pd.read_sas(CDC_P_DIQ_URL, format="xport")[["SEQN", "DIQ010", "DIQ050", "DIQ070"]]
    bpq = pd.read_sas(CDC_P_BPQ_URL, format="xport")[
        ["SEQN", "BPQ020", "BPQ050A", "BPQ080", "BPQ090D", "BPQ100D"]
    ]
    mcq = pd.read_sas(CDC_P_MCQ_URL, format="xport")[
        ["SEQN", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]
    ]
    bmx = pd.read_sas(CDC_P_BMX_URL, format="xport")[["SEQN", "BMXWAIST"]]
    glu = pd.read_sas(CDC_P_GLU_URL, format="xport")[["SEQN", "LBXGLU"]]

    out = (
        diq.merge(bpq, on="SEQN", how="outer")
        .merge(mcq, on="SEQN", how="outer")
        .merge(bmx, on="SEQN", how="outer")
        .merge(glu, on="SEQN", how="outer")
        .rename(columns={"SEQN": "ID", "BMXWAIST": "Waist_cm", "LBXGLU": "Fasting_Glucose"})
    )
    out["ID"] = out["ID"].astype("int64")

    out["Dx_Diabetes"] = np.where(
        out["DIQ010"] == 1.0, 1.0, np.where(out["DIQ010"].isin([2.0, 3.0]), 0.0, np.nan)
    )
    out["Dx_Hypertension"] = np.where(
        out["BPQ020"] == 1.0, 1.0, np.where(out["BPQ020"] == 2.0, 0.0, np.nan)
    )
    out["Dx_High_Cholesterol"] = np.where(
        out["BPQ080"] == 1.0, 1.0, np.where(out["BPQ080"] == 2.0, 0.0, np.nan)
    )

    cvd_cols = ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]
    any_cvd_yes = (out[cvd_cols] == 1.0).any(axis=1)
    any_cvd_valid = out[cvd_cols].isin([1.0, 2.0]).any(axis=1)
    out["Dx_CVD"] = np.where(any_cvd_yes, 1.0, np.where(any_cvd_valid, 0.0, np.nan))

    out["Med_Diabetes"] = np.where(
        (out["DIQ050"] == 1.0) | (out["DIQ070"] == 1.0),
        1.0,
        np.where(out["DIQ010"].isin([1.0, 2.0, 3.0]), 0.0, np.nan),
    )
    out["Med_BP"] = np.where(
        out["BPQ050A"] == 1.0, 1.0, np.where(out["BPQ020"].isin([1.0, 2.0]), 0.0, np.nan)
    )
    out["Med_Cholesterol"] = np.where(
        out["BPQ100D"] == 1.0, 1.0, np.where(out["BPQ080"].isin([1.0, 2.0]), 0.0, np.nan)
    )
    med_cols = ["Med_Diabetes", "Med_BP", "Med_Cholesterol"]
    out["Any_Cardiometabolic_Med"] = np.where(
        (out[med_cols] == 1.0).any(axis=1),
        1.0,
        np.where(out[med_cols].notna().all(axis=1), 0.0, np.nan),
    )

    keep = [
        "ID",
        "Waist_cm",
        "Fasting_Glucose",
        "Dx_Diabetes",
        "Dx_Hypertension",
        "Dx_High_Cholesterol",
        "Dx_CVD",
        "Med_Diabetes",
        "Med_BP",
        "Med_Cholesterol",
        "Any_Cardiometabolic_Med",
    ]
    out = out[keep]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache_path, index=False)
    print(f"Cached external clinical outcomes to {cache_path}")
    return out


def load_and_clean_matrix(csv_path: Path) -> pd.DataFrame:
    """Load the curated NHANES matrix, clean spurious columns, and attach survey weights."""
    if not csv_path.exists():
        alt_path = csv_path.parent / "nhanes_phenotype_analytical_matrix.csv"
        if alt_path.exists():
            csv_path = alt_path
        else:
            raise FileNotFoundError(
                f"Curated dataset not found at {csv_path} or {alt_path}. "
                "Place the CSV generated by data_curation_pipeline.R inside data/."
            )

    df = pd.read_csv(csv_path)

    # Drop any spurious unnamed indicator columns if present
    unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    # Clean non-informative survey responses in Education_Level for downstream testing
    if "Education_Level" in df.columns:
        # Case-insensitive: nhanesA labels have used both "Don't Know" and "Don't know"
        edu_norm = df["Education_Level"].astype("string").str.strip().str.lower()
        df.loc[edu_norm.isin(["don't know", "refused"]), "Education_Level"] = np.nan

    # Attach NHANES survey design variables if not already present in the CSV
    missing_survey_cols = [c for c in SURVEY_DESIGN_COLS if c not in df.columns]
    if missing_survey_cols:
        survey_df = load_survey_design_weights(SURVEY_CACHE_PATH)
        df = df.merge(survey_df[["ID"] + missing_survey_cols], on="ID", how="left")

    # Attach unseen NHANES clinical outcomes & medication flags (never used for clustering)
    if "Dx_Diabetes" not in df.columns:
        outcomes_df = load_external_clinical_outcomes(CLINICAL_OUTCOMES_CACHE_PATH)
        new_cols = [c for c in outcomes_df.columns if c == "ID" or c not in df.columns]
        df = df.merge(outcomes_df[new_cols], on="ID", how="left")

    return df


def filter_analytical_cohort(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Restrict to adults >= 20 years with complete fasting panel across the 6 biomarkers.
    Returns (cohort, excluded_adults) so the complete-case selection can be described.
    """
    n_total = len(df)
    adults = df[df["Age_Years"] >= 20].copy()
    n_adults = len(adults)

    complete_mask = adults[BIOMARKERS].notna().all(axis=1)
    cohort = adults[complete_mask].reset_index(drop=True)
    excluded = adults[~complete_mask].reset_index(drop=True)
    n_final = len(cohort)

    print(f"Total NHANES participants loaded:          {n_total:,}")
    print(f"Adults aged >= 20 years:                   {n_adults:,}")
    print(f"Complete-case 6-biomarker cohort (N):      {n_final:,}")
    print(f"Adults excluded (incomplete panel):        {len(excluded):,}")

    if n_final != EXPECTED_N_COHORT:
        warnings.warn(
            f"Complete-case cohort has N={n_final:,}, not the N={EXPECTED_N_COHORT:,} reported "
            "in the manuscript. The NHANES source files or nhanesA version may have changed; "
            "downstream numbers will differ from the published tables.",
            stacklevel=2,
        )

    # Fasting-subsample check: triglycerides are measured only in the morning fasting
    # subsample, and WTSAFPRP is the weight for that subsample. A missing or zero weight
    # means the participant cannot contribute to the survey-weighted estimates.
    if "WTSAFPRP" in cohort.columns:
        w = cohort["WTSAFPRP"]
        n_missing_w = int(w.isna().sum())
        n_zero_w = int((w == 0).sum())
        print(f"Cohort with missing fasting weight:        {n_missing_w:,}")
        print(f"Cohort with zero fasting weight:           {n_zero_w:,}")
        if n_missing_w + n_zero_w > 0:
            warnings.warn(
                f"{n_missing_w + n_zero_w} cohort participants have a missing or zero WTSAFPRP "
                "fasting weight. They are kept in the unweighted analyses but contribute nothing "
                "to the survey-weighted estimates.",
                stacklevel=2,
            )

    return cohort, excluded


def summarise_characteristics(groups: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Descriptive Table 1: continuous variables as mean (SD) and median [IQR] with missing counts,
    categorical variables as n (%) of non-missing. Aggregate-only; no participant-level rows.
    """
    continuous = ["Age_Years", "Income_Poverty_Ratio"] + BIOMARKERS + SECONDARY_CLINICAL
    categorical = ["Gender", "Race_Ethnicity", "Education_Level"]
    rows = []
    for name, g in groups.items():
        rows.append({"group": name, "variable": "N", "level": "", "value": f"{len(g):,}"})
        for var in continuous:
            if var not in g.columns:
                continue
            x = g[var].dropna()
            n_miss = int(g[var].isna().sum())
            if len(x) == 0:
                val = f"all missing (n={n_miss:,})"
            else:
                val = (
                    f"{x.mean():.2f} ({x.std():.2f}); median {x.median():.2f} "
                    f"[{x.quantile(0.25):.2f}-{x.quantile(0.75):.2f}]; missing n={n_miss:,}"
                )
            rows.append(
                {
                    "group": name,
                    "variable": var,
                    "level": "mean (SD); median [IQR]",
                    "value": val,
                }
            )
        for var in categorical:
            if var not in g.columns:
                continue
            counts = g[var].value_counts(dropna=True)
            total = int(counts.sum())
            for level, n in counts.items():
                rows.append(
                    {
                        "group": name,
                        "variable": var,
                        "level": str(level),
                        "value": f"{int(n):,} ({n / total * 100.0:.1f}%)" if total else "0",
                    }
                )
    long_df = pd.DataFrame(rows)
    return long_df.pivot_table(
        index=["variable", "level"], columns="group", values="value", aggfunc="first"
    ).reset_index()


def partition_and_scale(cohort: pd.DataFrame, excluded: pd.DataFrame | None = None) -> None:
    """Perform stratified 70/30 split by age decile and fit StandardScaler on train only."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Create age deciles for stratification
    age_deciles = pd.qcut(cohort["Age_Years"], q=10, duplicates="drop")

    train_df, test_df = train_test_split(
        cohort,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=age_deciles,
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(f"Training split (70%):                      {len(train_df):,}")
    print(f"Held-out test split (30%):                 {len(test_df):,}")

    # Fit Z-score scaler exclusively on training set to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_df[BIOMARKERS])
    X_test_scaled = scaler.transform(test_df[BIOMARKERS])

    train_scaled_df = pd.DataFrame(X_train_scaled, columns=BIOMARKERS)
    train_scaled_df.insert(0, "ID", train_df["ID"].values)

    test_scaled_df = pd.DataFrame(X_test_scaled, columns=BIOMARKERS)
    test_scaled_df.insert(0, "ID", test_df["ID"].values)

    # Save partitioned datasets (stored under artifacts/, which is git-ignored)
    train_df.to_parquet(ARTIFACTS_DIR / "train_raw.parquet", index=False)
    test_df.to_parquet(ARTIFACTS_DIR / "test_raw.parquet", index=False)
    train_scaled_df.to_parquet(ARTIFACTS_DIR / "train_scaled.parquet", index=False)
    test_scaled_df.to_parquet(ARTIFACTS_DIR / "test_scaled.parquet", index=False)

    # Persist fitted scaler and split manifest
    joblib.dump(scaler, ARTIFACTS_DIR / "biomarker_scaler.joblib")

    # Table 1: cohort characteristics for the manuscript (train vs test, and the
    # adults dropped by complete-case selection, to show what that selection did)
    groups = {
        "1_Analytical cohort": cohort,
        "2_Train": train_df,
        "3_Test": test_df,
    }
    if excluded is not None and len(excluded) > 0:
        groups["4_Excluded adults (incomplete panel)"] = excluded
    table1 = summarise_characteristics(groups)
    table1.to_csv(ARTIFACTS_DIR / "cohort_characteristics_table1.csv", index=False)
    print(f"Saved cohort characteristics (Table 1) to {ARTIFACTS_DIR / 'cohort_characteristics_table1.csv'}")

    manifest = {
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "n_total_cohort": int(len(cohort)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "biomarkers": BIOMARKERS,
        "sociodemographics": SOCIODEMOGRAPHICS,
        "secondary_clinical": SECONDARY_CLINICAL,
        "survey_design_cols": SURVEY_DESIGN_COLS,
        "train_means": dict(zip(BIOMARKERS, scaler.mean_.round(4).tolist())),
        "train_stds": dict(zip(BIOMARKERS, scaler.scale_.round(4).tolist())),
        "secondary_missingness_full_cohort": cohort[SECONDARY_CLINICAL]
        .isna()
        .sum()
        .to_dict(),
        "survey_weight_missingness_cohort": cohort[SURVEY_DESIGN_COLS]
        .isna()
        .sum()
        .to_dict(),
    }

    with open(ARTIFACTS_DIR / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved prepared splits, scaler, and manifest to {ARTIFACTS_DIR}/")


def main() -> None:
    df = load_and_clean_matrix(RAW_CSV_PATH)
    cohort, excluded = filter_analytical_cohort(df)
    partition_and_scale(cohort, excluded)


if __name__ == "__main__":
    main()
