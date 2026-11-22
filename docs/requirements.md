# Requirements

Copied from `ECG_Anomaly_Detection_Project_Plan.docx` (sections 2.3 and 3). Keep the IDs stable: commit messages and the decision log refer to them.

## Objectives

| ID | Objective | Measure | Target |
|---|---|---|---|
| OBJ-1 | Build and compare four anomaly-detection paradigms | Models evaluated on the same test split | 4 of 4 by end of week 4 |
| OBJ-2 | Detect abnormal ECGs without training on them | AUROC, normal vs. abnormal, test fold | Best model ≥ 0.80 (provisional; revised at the Phase 1 gate) |
| OBJ-3 | Control false alarms with a statistical guarantee | False-alarm rate on normal test ECGs | ≤ 5% via conformal calibration |
| OBJ-4 | Localize anomalies | Heatmaps reviewed on 20 abnormal cases | ≥ 60% highlight the relevant region |
| OBJ-5 | Stay laptop-feasible | Runtime and peak memory | < 8 GB RAM; full pipeline on CPU |

## Business requirements

| ID | Requirement | Rationale |
|---|---|---|
| BR-1 | Flag ECGs that deviate from normal patterns without training on abnormal examples | Must generalize to unfamiliar abnormalities |
| BR-2 | Alerts have a controllable, guaranteed false-alarm rate | Clinicians ignore noisy alert tools |
| BR-3 | Every flag comes with a visual explanation | Trust and reviewability |
| BR-4 | Results reproduce from a single command | Credibility with technical reviewers |

## Functional requirements

| ID | Requirement | Traces to | Module |
|---|---|---|---|
| FR-1 | Load PTB-XL records and metadata; parse diagnostic statements into superclasses | BR-1 | `src/data/load.py`, `src/data/labels.py` |
| FR-2 | Define the strictly normal training set: labelled NORM with no other diagnostic superclass | BR-1 | `src/data/labels.py` |
| FR-3 | Preprocess signals: band-pass filtering, baseline-wander removal, per-lead normalization | BR-1 | `src/data/preprocess.py` |
| FR-4 | Extract clinical features: heart rate, HRV, QRS duration, PR and QT intervals | BR-1 | `src/features/clinical.py` |
| FR-5 | Train and score an Isolation Forest on the features | BR-1 | `src/models/iforest.py` |
| FR-6 | Train and score a 1-D convolutional autoencoder and a VAE on raw signals | BR-1 | `src/models/autoencoder.py`, `src/models/vae.py` |
| FR-7 | Train and score Deep SVDD | BR-1 | `src/models/svdd.py` |
| FR-8 | Score zero-shot with MOMENT-small | BR-1 | `src/models/moment_zs.py` |
| FR-9 | Calibrate a conformal threshold on normal validation ECGs for a chosen false-alarm rate | BR-2 | `src/calibration/conformal.py` |
| FR-10 | Produce per-lead, per-timestep error heatmaps | BR-3 | `src/evaluation/heatmaps.py` |
| FR-11 | Report AUROC and AUPRC overall and per superclass (MI, STTC, CD, HYP) | BR-1 | `src/evaluation/metrics.py` |
| FR-12 | Streamlit app: pick an ECG and model; see score, alert status, heatmap | BR-2, BR-3 | `app/streamlit_app.py` |
| FR-13 | Run the whole pipeline with one command | BR-4 | `src/pipeline.py` |

## Non-functional requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-1 | Performance | Each model trains in under 60 minutes on CPU; test-set scoring under 10 minutes |
| NFR-2 | Resources | Peak memory under 8 GB |
| NFR-3 | Reproducibility | Fixed seeds, pinned environments, every run logged in MLflow |
| NFR-4 | Data integrity | Patient-level separation of train, validation and test; no test data used for tuning or thresholds |
| NFR-5 | Maintainability | Modular code in `src/`, unit tests on preprocessing, linting via pre-commit |
| NFR-6 | Ethics | Clear "not a medical device" disclaimer in app and report; dataset license respected |

## Data requirements

Use PTB-XL's recommended stratified folds (`strat_fold`), which keep each patient within a single split.

| Split | Folds | Records used | Purpose |
|---|---|---|---|
| Train | 1–8 | Strictly normal records only | Model fitting |
| Validation | 9 | All records; normal records only for calibration | Early stopping, tuning, conformal calibration |
| Test | 10 | All records | Final evaluation, touched once per final model |
