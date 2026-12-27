# ECG Anomaly Detection

Unsupervised anomaly detection on 12-lead ECGs. The models learn what a normal ECG looks like from healthy recordings only, then score new ECGs by how far they deviate. The analysis covers cohort definition, an interpretable baseline, a deep model that shows *where* an ECG looks abnormal, and evaluation by diagnostic group, age and sex.

**[Live demo](https://ecganomalydetection-monish.streamlit.app/)**

> **Research and demonstration only. Not a medical device.** Not for diagnosis or patient care.

## Status
Complete. Start with the results below, then the notebooks. The [model card](MODEL_CARD.md) covers intended use, subgroups and limits.

| Notebook | Question |
|---|---|
| [01 Cohort and exploration](notebooks/01_cohort_and_eda.ipynb) | Who is in the data, and what could mislead a model? |
| [02 Isolation Forest](notebooks/02_baseline_isolation_forest.ipynb) | How far do ordinary clinical measurements get us? |
| [03 Autoencoder](notebooks/03_autoencoder.ipynb) | Does the full signal do better, and can it show where? |
| [04 Evaluation](notebooks/04_evaluation.ipynb) | How well does it work on unseen patients, and for whom does it fail? |

## Approach
- **Data:** [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) v1.0.3, 100 Hz, 10-second 12-lead ECGs. Models train only on records whose sole diagnostic class is NORM, using the official patient-level folds (1–8 train, 9 validation, 10 test).
- **Models:**
  - Isolation Forest on clinical features (heart rate, HRV, QRS/PR/QT intervals), as a baseline.
  - 1-D convolutional autoencoder on the filtered signal. Its reconstruction error is the anomaly score and gives per-lead, per-time-step heatmaps.
- **Alert threshold:** split conformal calibration on validation normals, targeting a false-alarm rate of 5% or less.
- **Evaluation:** AUROC and AUPRC, normal vs. abnormal overall and for each diagnostic group (MI, STTC, CD, HYP), with bootstrap confidence intervals that resample patients; sensitivity at the alert threshold; subgroup analysis by age and sex; error analysis.

## Cohort
![Cohort flow diagram](reports/figures/cohort_diagram.png)

- **Classes:** only SCP codes marked `diagnostic` count, mapped to their superclass. Codes with likelihood 0 count too, because PTB-XL uses 0 for "likelihood not stated".
- **Strict normal:** NORM is the only diagnostic class. **Abnormal:** at least one of MI, STTC, CD or HYP, and no NORM. Records with both are never used for fitting and are reported separately.
- **Excluded:** records with no diagnostic class, or with a flat or saturated lead. Records with noise noted by the annotators are kept.
- **Age is a confounder:** abnormal records come from older patients (median 67 vs. 54), and age alone separates the groups with an AUROC of 0.72 on the training folds. Model results have to be read against that.

## Results
Test fold, scored once after the [analysis plan](notes/PHASE4_PLAN.md) was fixed. The main score is the autoencoder's mean squared error (MSE). AUROC against strict normals, with 95% CI:

| | Autoencoder (MSE), main | Autoencoder (relative error) | Isolation Forest | Age alone |
|---|---|---|---|---|
| **Any abnormal** | **0.78 (0.76–0.80)** | 0.81 (0.79–0.83) | 0.77 (0.75–0.79) | 0.78 (0.76–0.80) |
| MI | 0.80 (0.78–0.83) | 0.85 (0.83–0.87) | 0.79 (0.76–0.81) | 0.81 (0.79–0.83) |
| STTC | 0.79 (0.76–0.81) | 0.82 (0.79–0.84) | 0.77 (0.74–0.79) | 0.80 (0.77–0.82) |
| CD | 0.84 (0.81–0.87) | 0.86 (0.84–0.89) | 0.83 (0.80–0.85) | 0.79 (0.76–0.82) |
| HYP | 0.90 (0.88–0.92) | 0.80 (0.77–0.84) | 0.88 (0.85–0.90) | 0.79 (0.76–0.82) |
| Any abnormal, same age only | 0.76 (0.73–0.78) | 0.76 (0.73–0.79) | 0.74 (0.71–0.76) | 0.55 (0.52–0.58) |

![ROC curves by class](reports/figures/roc_by_class.png)

- **Age is a strong baseline.** Overall, the main score does no better than knowing the patient's age. But when patients are compared only with others of the same age, the autoencoder still reaches 0.76 while age drops to 0.55, so it does detect something in the ECG itself.
- **At the alert threshold** (target: 5% false alarms), it gives 5.4% false alarms and catches 41% of abnormal ECGs, against 33% for the Isolation Forest.
- **It catches large changes and misses subtle ones:** every complete left bundle branch block, but only 31% of inferior infarctions and 14% of non-diagnostic T-wave changes.
- **It is less reliable at the extremes of age:** AUROC is 0.63 below 40, and the false-alarm rate is 13% (5–22%) at 75 and over. Results for men and women are similar.
- **The heatmaps are not dependable explanations.** Some are convincing, such as the one below. But by an automatic check, the error was highest in the expected part of the beat in only 9 of 20 randomly drawn records.

![Conduction disturbance: the model expects a narrow QRS where the recording has a broad one](reports/figures/heatmap_cd.png)

## Demo app
**[Open the live demo](https://ecganomalydetection-monish.streamlit.app/)** (it may take a minute to wake up)

![The demo app showing a flagged ECG](reports/figures/app.png)

Shows the score, the alert, the error heatmap and out-of-range measurements for six bundled examples (including a missed case and a false alarm) or an uploaded CSV. It needs no dataset download; with the dataset in `data/raw`, any PTB-XL test record can be chosen too. To run it locally:

```powershell
.venv\Scripts\streamlit.exe run app\app.py --server.address localhost
```

## Setup
Requires [uv](https://docs.astral.sh/uv/).

```powershell
uv venv .venv --python 3.12
uv pip sync --python .venv\Scripts\python.exe requirements.txt
```

The trained weights are in `models/`, so the app works straight away. To rebuild the data and run the notebooks:

```powershell
.venv\Scripts\python.exe -m src.download      # PTB-XL v1.0.3 at 100 Hz, checksum-verified; resumable
.venv\Scripts\python.exe -m src.preprocess    # filter, normalize and cache in data/processed/
.venv\Scripts\python.exe -m src.features      # clinical features for train and validation
.venv\Scripts\python.exe -m src.features --test
.venv\Scripts\python.exe -m src.train         # optional: retrain (three seeds; uses the GPU if PyTorch finds one)
.venv\Scripts\python.exe -m pytest -q
```

## Project layout
```
notebooks/  the analysis, in order: cohort and EDA, baseline, autoencoder, evaluation
src/        reusable code: data, preprocessing, features, models, evaluation
app/        small Streamlit demo with example ECGs
models/     trained weights, normalization statistics and the alert threshold
tests/      unit tests
reports/    figures and results
```

## Limitations
- **Not good enough for clinical use.** At the alert threshold, more than half of abnormal ECGs are missed.
- **One dataset,** recorded between 1984 and 2001, with no external validation. Performance on modern devices or other populations is unknown.
- **Labels come from ECG reports** and are imperfect. Some "normal" records have extra beats or atrial fibrillation, because NORM describes the diagnosis and not the rhythm.
- **One threshold does not fit all ages.** The false-alarm target holds overall, not within each age group.
- **The false-alarm guarantee is approximate,** because the calibration normals were also used to stop training and choose the bottleneck size.
- **Resolution and format:** 100 Hz limits timing to 10 ms, and only 10-second 12-lead recordings are supported. The QRS durations used by the baseline run short.

## Data and license
PTB-XL is published under CC BY 4.0. Wagner, P. et al. (2020). *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data 7, 154.
