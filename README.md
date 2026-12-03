# ECG Anomaly Detection

Unsupervised anomaly detection on 12-lead ECGs. The models learn what a normal ECG looks like from healthy recordings only, then score new ECGs by how far they deviate. The analysis covers cohort definition, an interpretable baseline, a deep model that shows *where* an ECG looks abnormal, and evaluation by diagnostic group, age and sex.

> **Research and demonstration only. Not a medical device.** Not for diagnosis or patient care.

## Status
Work in progress.

## Approach
- **Data:** [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) v1.0.3, 100 Hz, 10-second 12-lead ECGs. Models train only on records whose sole diagnostic class is NORM, using the official patient-level folds (1–8 train, 9 validation, 10 test).
- **Models:**
  - Isolation Forest on clinical features (heart rate, HRV, QRS/PR/QT intervals), as a baseline.
  - 1-D convolutional autoencoder on the filtered signal. Its reconstruction error is the anomaly score and gives per-lead, per-time-step heatmaps.
- **Alert threshold:** split conformal calibration on validation normals, targeting a false-alarm rate of 5% or less.
- **Evaluation:** AUROC and AUPRC, normal vs. abnormal overall and for each diagnostic group (MI, STTC, CD, HYP), with bootstrap confidence intervals; sensitivity at the alert threshold; subgroup analysis by age and sex; error analysis.

## Results
To be added.

## Setup
Requires [uv](https://docs.astral.sh/uv/).

```powershell
uv venv .venv --python 3.12
uv pip sync --python .venv\Scripts\python.exe requirements.txt
```

Download PTB-XL v1.0.3 from PhysioNet and place `records100/`, `ptbxl_database.csv` and `scp_statements.csv` in `data/raw/`.

## Project layout
```
notebooks/  the analysis, in order: cohort and EDA, baseline, autoencoder, evaluation
src/        reusable code: data, preprocessing, features, models, evaluation
app/        small Streamlit demo
tests/      unit tests
reports/    figures and results
```

## Limitations
To be completed. Known so far: a single dataset, 100 Hz resolution, and 12-lead 10-second input only.

## Data and license
PTB-XL is published under CC BY 4.0. Wagner, P. et al. (2020). *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data 7, 154.
