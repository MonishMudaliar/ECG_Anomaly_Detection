# Unsupervised Anomaly Detection on 12-Lead ECGs

Learns what a healthy ECG looks like from PTB-XL normal records only, then scores every ECG for how abnormal it is.
Four model families are compared (Isolation Forest, AE/VAE, Deep SVDD, zero-shot MOMENT), with conformal alert thresholds and error heatmaps.

> **Not a medical device.** For research and learning only.

## Status
Phase 0 (setup) in progress.

## Setup (Windows, PowerShell)
See `IMPLEMENTATION_GUIDE.md`, Phase 0. This README gets full reproduction steps in Phase 5.

## Docs
- `IMPLEMENTATION_GUIDE.md`: what to build, phase by phase
- `docs/learning_path.md`: what to learn, and when
- `docs/requirements.md`: requirement IDs
- `docs/decision_log.md`: decisions and the parking lot

## Data
PTB-XL v1.0.3 (PhysioNet), CC BY 4.0. Not included in this repository; download it into `data/raw/`.
