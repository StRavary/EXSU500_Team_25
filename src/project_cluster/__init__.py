"""
project_cluster: Unsupervised cardiometabolic phenotyping and sociodemographic
disparity auditing pipeline for NHANES 2017-March 2020 (EXSU 500 Team 25).
"""

__version__ = "1.0.0"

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

SOCIODEMOGRAPHICS = [
    "Gender",
    "Race_Ethnicity",
    "Education_Level",
    "Income_Poverty_Ratio",
]

SURVEY_DESIGN_COLS = [
    "WTSAFPRP",
    "SDMVSTRA",
    "SDMVPSU",
]
