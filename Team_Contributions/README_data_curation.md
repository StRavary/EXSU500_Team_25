# Data curation: NHANES 2017–March 2020

Builds the analytical matrix for **Biology or Background? Unsupervised cardiometabolic phenotyping vs sociodemographic confounding** (EXSU 500, Team 25).

- **Script:** `data_curation_pipeline.R`
- **Author:** Krisen Jean Julien (data lead)
- **Full methodology:** see `Data Engineering Methodology Summary.docx`

## What it does

Downloads nine CDC NHANES 2017–March 2020 pre-pandemic component files with the `nhanesA` package, averages the oscillometric blood pressure readings, computes eGFR (2021 race-free CKD-EPI), joins everything on participant ID (`SEQN`), and exports a 16-variable matrix with descriptive column names and a metadata manifest. All 15,560 participants are kept; the adult, fasting and complete-case restrictions are applied in the downstream analysis code.

## Data are not in this repository

As required by the course, the dataset is not committed. The script is the download and preparation step. To recreate the data, run it from the repository folder (internet connection required):

```r
source("data_curation_pipeline.R")
```

It writes `nhanes_phenotype_analytical_matrix.csv`, `.rds` and `metadata_data_curation_manifest.txt` to the current working directory. The script contains no absolute paths; if it saves somewhere unexpected, set the working directory to the repository folder first.

## Software

- R 4.6.1
- `nhanesA` 1.4.1 (installed automatically if missing)

## Data source

Centers for Disease Control and Prevention, National Center for Health Statistics. National Health and Nutrition Examination Survey (NHANES), 2017–March 2020 Pre-Pandemic Data Files. U.S. Department of Health and Human Services, Hyattsville, MD. Cycle overview: https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?Cycle=2017-2020

The component files (`P_DEMO`, `P_BMX`, `P_GHB`, `P_BIOPRO`, `P_TCHOL`, `P_HDL`, `P_TRIGLY`, `P_BPXO`, `P_HSCRP`) are downloaded directly from the CDC at run time through the `nhanesA` R package.

## Use of generative AI

Google Gemini 1.5 Pro was used to map CDC variable codes to descriptive headers, debug the table merges, write the eGFR and blood pressure code, draft the metadata profiling script and edit the methodology. Anthropic Claude (Sonnet 5.5) was used to review the script and suggest corrections. All code was run, tested and audited by the author, who takes full responsibility for the content.
