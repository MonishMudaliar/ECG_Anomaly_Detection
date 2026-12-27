# ECG Anomaly Detection

Unsupervised anomaly detection on 12-lead ECGs. The models learn what a normal ECG looks like from healthy recordings only, then score new ECGs by how far they deviate. The analysis covers cohort definition, an interpretable baseline, a deep model that shows *where* an ECG looks abnormal, and evaluation by diagnostic group, age and sex.

> **Research and demonstration only. Not a medical device.** Not for diagnosis or patient care.

## Status
Work in progress. The cohort and exploration are in [notebooks/01_cohort_and_eda.ipynb](notebooks/01_cohort_and_eda.ipynb). The Isolation Forest baseline is in [notebooks/02_baseline_isolation_forest.ipynb](notebooks/02_baseline_isolation_forest.ipynb). The autoencoder and its error heatmaps are in [notebooks/03_autoencoder.ipynb](notebooks/03_autoencoder.ipynb). The final evaluation on the test fold is next.

## Approach
- **Data:** [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) v1.0.3, 100 Hz, 10-second 12-lead ECGs. Models train only on records whose sole diagnostic class is NORM, using the official patient-level folds (1–8 train, 9 validation, 10 test).
- **Models:**
  - Isolation Forest on clinical features (heart rate, HRV, QRS/PR/QT intervals), as a baseline.
  - 1-D convolutional autoencoder on the filtered signal. Its reconstruction error is the anomaly score and gives per-lead, per-time-step heatmaps.
- **Alert threshold:** split conformal calibration on validation normals, targeting a false-alarm rate of 5% or less.
- **Evaluation:** AUROC and AUPRC, normal vs. abnormal overall and for each diagnostic group (MI, STTC, CD, HYP), with bootstrap confidence intervals; sensitivity at the alert threshold; subgroup analysis by age and sex; error analysis.

## Cohort
![Cohort flow diagram](reports/figures/cohort_diagram.png)

- **Classes:** only SCP codes marked `diagnostic` count, mapped to their superclass. Codes with likelihood 0 count too, because PTB-XL uses 0 for "likelihood not stated".
- **Strict normal:** NORM is the only diagnostic class. **Abnormal:** at least one of MI, STTC, CD or HYP, and no NORM. Records with both are never used for fitting and are reported separately.
- **Excluded:** records with no diagnostic class, or with a flat or saturated lead. Records with noise noted by the annotators are kept.
- **Age is a confounder:** abnormal records come from older patients (median 67 vs. 54), and age alone separates the groups with an AUROC of 0.72 on the training folds. Model results have to be read against that.

## Results
Validation fold only; the test fold is kept for the final evaluation. AUROC against strict normals, with 95% CI:

| | Autoencoder (MSE) | Autoencoder (relative error) | Isolation Forest | Age alone |
|---|---|---|---|---|
| Any abnormal | 0.79 (0.77–0.81) | 0.82 (0.80–0.84) | 0.77 (0.74–0.78) | 0.78 (0.76–0.80) |
| MI | 0.81 (0.78–0.83) | 0.88 (0.86–0.89) | 0.79 (0.77–0.82) | 0.81 (0.79–0.84) |
| STTC | 0.79 (0.76–0.81) | 0.83 (0.80–0.85) | 0.75 (0.72–0.78) | 0.79 (0.76–0.81) |
| CD | 0.86 (0.84–0.88) | 0.87 (0.85–0.89) | 0.82 (0.79–0.84) | 0.82 (0.79–0.84) |
| HYP | 0.91 (0.89–0.93) | 0.79 (0.76–0.83) | 0.88 (0.85–0.90) | 0.77 (0.74–0.81) |

- **Age alone is a strong baseline**, because abnormal records come from older patients. The planned score (MSE) is not clearly better than age overall. Relative error is, but it was added after seeing validation results, so the test fold has to confirm it.
- **Neither MSE nor the Isolation Forest score is a stand-in for age:** they do not rise with age among normals, and they separate the groups within every age band.
- **The heatmaps show wide or tall QRS complexes well, but not ST changes.** In STTC records, error in the ST-T part of the beat is only about 1.1 times normal.

![Conduction disturbance: the model expects a narrow QRS where the recording has a broad one](reports/figures/heatmap_cd.png)

## Setup
Requires [uv](https://docs.astral.sh/uv/).

```powershell
uv venv .venv --python 3.12
uv pip sync --python .venv\Scripts\python.exe requirements.txt
```

Then download the data and build the model inputs:

```powershell
.venv\Scripts\python.exe -m src.download      # PTB-XL v1.0.3 at 100 Hz, checksum-verified; resumable
.venv\Scripts\python.exe -m src.preprocess    # filter, normalize and cache in data/processed/
.venv\Scripts\python.exe -m src.features      # clinical features for train and validation
.venv\Scripts\python.exe -m src.train         # autoencoder, three seeds; uses the GPU if PyTorch finds one
.venv\Scripts\python.exe -m pytest -q
```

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
