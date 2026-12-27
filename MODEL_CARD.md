# Model card: ECG anomaly detector

Structure after Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model
- **Type:** 1-D convolutional autoencoder, 1.19 million parameters, 32-number bottleneck. Trained on normal ECGs only.
- **Input:** one 12-lead ECG, 10 seconds, 100 Hz, in mV. Filtered at 0.5–40 Hz and standardized per lead.
- **Output:** an anomaly score (mean squared reconstruction error), an alert if the score is above 0.646, and the error per lead and time step.
- **Version:** December 2026, seed 0. Weights in `models/autoencoder_final_seed0.pt`.
- **Comparison model:** an Isolation Forest on 31 clinical measurements.

## Intended use
Research, education and demonstration of anomaly detection on ECGs.

**Not for:** diagnosis, triage, screening or any other patient care; reassurance that an ECG is normal; patients under 18 (87 of the training normals); recordings with fewer leads, other lengths or other sampling rates. It is not a medical device and has no regulatory approval.

## Data
[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) v1.0.3: 21,799 ECGs from 18,869 patients, recorded between 1984 and 2001. Split by patient.

| Use | Records |
|---|---|
| Training | 7,242 strict normals (folds 1–8) |
| Early stopping, settings, threshold | Fold 9, including 914 strict normals |
| Test, scored once | 912 strict normals and 1,195 abnormal (fold 10) |

"Strict normal" means that NORM is the only diagnostic class. It describes the diagnosis, not the rhythm, so some have extra beats. Labels come from ECG reports.

## Results on the test fold
95% confidence intervals from 1,000 resamples of patients.

| | Autoencoder | Isolation Forest | Age alone |
|---|---|---|---|
| AUROC, any abnormal | 0.78 (0.76–0.80) | 0.77 (0.75–0.79) | 0.78 (0.76–0.80) |
| AUROC, same age only | 0.76 (0.73–0.78) | 0.74 (0.71–0.76) | 0.55 (0.52–0.58) |
| False-alarm rate at the threshold | 5% (4–7%) | 5% (4–6%) | |
| Abnormal ECGs caught at the threshold | 41% (38–44%) | 33% (30–36%) | |

**Subgroups (autoencoder)**

| Group | Normal / abnormal | AUROC | False-alarm rate | Caught |
|---|---|---|---|---|
| Age below 40 | 218 / 48 | 0.63 (0.54–0.73) | 7% (4–11%) | 29% (17–42%) |
| Age 40–59 | 374 / 251 | 0.70 (0.65–0.75) | 4% (2–7%) | 23% (17–28%) |
| Age 60–74 | 252 / 439 | 0.80 (0.77–0.83) | 3% (1–5%) | 37% (32–42%) |
| Age 75 and over | 68 / 457 | 0.80 (0.74–0.85) | 13% (5–22%) | 57% (52–62%) |
| Female | 427 / 601 | 0.77 (0.74–0.80) | 6% (4–9%) | 42% (37–46%) |
| Male | 485 / 594 | 0.80 (0.78–0.83) | 5% (3–6%) | 41% (36–45%) |

Full analysis: [notebooks/04_evaluation.ipynb](notebooks/04_evaluation.ipynb).

## Limitations
- **It misses more than half of abnormal ECGs,** above all subtle ones: 14% of non-diagnostic T-wave changes and 31% of inferior infarctions are caught.
- **Overall it is no better than knowing the patient's age.** What it adds shows when patients of the same age are compared (0.76 against 0.55).
- **The score partly reflects signal size.** Large but otherwise normal signals cause false alarms.
- **The heatmap is not a reliable explanation.** By an automatic check, the error was highest in the expected part of the beat in 9 of 20 cases.
- **The false-alarm target holds on average,** not in every group, and only for patients similar to the calibration set. That set was also used for early stopping and settings.
- **No external validation.** Results on other devices, hospitals or populations are unknown.

## Ethical considerations
- **False reassurance** is the main risk: "not flagged" does not mean healthy. The demo app says so next to the result.
- **Uneven errors:** people aged 75 and over get more false alarms, and disease in people under 60 is missed more often.
- **Ethnicity is not recorded in the dataset,** so performance across ethnic groups cannot be checked.
- **Privacy:** the data is public and de-identified. Do not upload identifiable recordings to the demo.
