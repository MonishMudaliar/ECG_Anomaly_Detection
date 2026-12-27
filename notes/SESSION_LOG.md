# Claude Code session log

Newest first. One entry per session: what was done, decisions, problems, next step. This is a summary, not a transcript. Leave out credentials and personal details, because this file is pushed to GitHub.

## 2026-12-27: App prepared for Streamlit Community Cloud
**Device:** the same Windows 11 laptop, same day
**Asked for:** put the demo app online.

**Done**
- `app/requirements.txt`: only what the app needs, pinned to the main versions, for Linux with CPU PyTorch.
- Removed the localhost address from `.streamlit/config.toml`, in case it blocks hosting; local runs pass `--server.address localhost` instead.
- The upload note now says not to upload real patient data.
- Tested from the Git files alone in a clean Windows environment: all six examples work without the dataset. Linux could not be tested here, only the availability of its packages.

**Problem:** the first cloud build failed while installing packages. The visible log did not show the cause. Most likely the app was created with a Python other than 3.12, which the PyTorch pin could not handle (reproduced for 3.13 and 3.14). It now lists one PyTorch file per version, and the app runs on 3.12, 3.13 and 3.14.

**Result:** after the fix the app built and runs online at https://ecganomalydetection-monish.streamlit.app/ (linked in the README).

**Decisions**
- Streamlit Community Cloud, not Vercel, because Streamlit needs a server that stays on and PyTorch is large.
- The online app offers the six examples and CSV upload only. PTB-XL test records need the dataset, which is not in Git.

**Next:** work through [CHECKLIST.md](../CHECKLIST.md).

## 2026-12-27: Phase 5 built, project complete
**Device:** the same Windows 11 laptop, same day
**Asked for:** complete the remaining phases, write a checklist of what to review, push everything.

**Done**
- `src/predict.py` and `app/app.py`: demo app with six examples (median-scoring test records, including a miss and a false alarm), test records and CSV upload. 9 new tests, 60 in total, all passing. Viewed in a browser.
- [MODEL_CARD.md](../MODEL_CARD.md), [CHECKLIST.md](../CHECKLIST.md), README final version, [interview/phase_5_communication.md](interview/phase_5_communication.md).
- `models/` is now tracked, so the app and notebooks work from a clone without retraining.
- Fresh-clone check: rebuilt everything in a new folder on the CPU. All tests and notebooks ran, and all 96 results matched to within 0.0001.

**Problems found and fixed**
- The app could crash because matplotlib tried to use a desktop window. It now draws without one.
- Streamlit was reachable from the network by default. Local runs now use `--server.address localhost`.

**Open:** everything in the checklist, above all the review of the 20 heatmaps and whether `notes/` should be public.

**Next:** external validation on another ECG dataset, if you extend the project.

## 2026-12-27: Phase 4 built, study notes added
**Device:** the same Windows 11 laptop, same day
**Asked for:** Phase 4 with the MSE autoencoder; a glossary of all terms and models; interview preparation for each phase.

**Done**
- Wrote [PHASE4_PLAN.md](PHASE4_PLAN.md) first, rehearsed the notebook on validation split in two, then scored fold 10 once.
- `src/calibrate.py`, `src/final.py`, more in `src/evaluate.py`; 9 new tests, 51 in total, all passing.
- `notebooks/04_evaluation.ipynb`, `reports/final_scores.csv`, `reports/subgroups.csv`, `reports/heatmap_review.pdf`.
- README: final results and limitations.
- [textbook/glossary.md](textbook/glossary.md) and [interview/](interview/README.md), one file per phase.

**Results (test):** AUROC 0.78 (0.76–0.80), the same as age alone; 0.76 against 0.55 at the same age. 5.4% false alarms, 41% of abnormal ECGs caught (Isolation Forest 33%). Weak below age 40, 13% false alarms from 75, misses subtle T-wave changes. Heatmap error in the expected part in 9 of 20.

**Open:** a person has not yet reviewed the 20 heatmaps.

**Next:** Phase 5, model card and demo app.

## 2026-12-27: Phase 3 built
**Device:** the same Windows 11 laptop, same day
**Asked for:** read the detailed implementation plan and build the autoencoder.

**Done**
- Read the autoencoder parts of the original plan (.docx). Its VAE, Deep SVDD and MOMENT models were left out, because the lean guide replaces that plan.
- Installed the CUDA build of PyTorch (2.15.0+cu132) in `.venv`, following the guide. About 2 s per epoch on the GPU, 13 to 16 s on the CPU.
- Autoencoder in `src/models.py`, training and settings sweep in `src/train.py`, heatmaps in `src/plots.py`; 7 new tests, 42 in total, all passing.
- `notebooks/03_autoencoder.ipynb`, training logs in `reports/training/`, results added to `reports/results.csv`.

**Results (validation):** AUROC 0.79 with MSE, 0.025 above the Isolation Forest (CI 0.007 to 0.041), not clearly above age alone (0.78). Relative error gives 0.82, which is clearly above age.

**Problems found**
- MSE follows signal size (rank correlation 0.70 among normals). Relative error was added as a second score.
- Heatmaps miss ST changes, and error rises at the recording edges. Both are described in the notebook.

**Decisions:** see the table and the open question in [PROGRESS.md](PROGRESS.md). Fold 10 was not used.

**Next:** review Phase 3, decide on the main score, then Phase 4.

## 2026-12-27: Phase 2 built
**Device:** the same Windows 11 laptop, same day
**Asked for:** proceed to the next phase.

**Done**
- `src/features.py`, `src/models.py`, `src/evaluate.py`; 14 new tests, 35 in total, all passing.
- `notebooks/02_baseline_isolation_forest.ipynb` and `reports/results.csv`.
- Result on validation: AUROC 0.77 (0.74–0.78) overall, best for HYP (0.88), weakest for STTC (0.75). Age alone gives 0.78.

**Decisions:** see the table in [PROGRESS.md](PROGRESS.md). Measurement choices were made on training records only. Fold 10 was not used.

**Problems found and fixed**
- Lead II alone gave false rhythm irregularity in about 3% of regular normals. Combining all leads into one signal did not help and hurt QRS; taking the steadier of II and V5 did.
- neurokit2's ECG simulator never returned, which hung the tests. Replaced with a hand-built signal.

**Not solved:** QRS durations run short, and no estimate tried could detect RBBB well.

**Next:** review Phase 2, then Phase 3 (autoencoder).

## 2026-12-27: Phase 1 built
**Device:** Windows 11 laptop, RTX 3050 (4 GB), CPU build of PyTorch
**Asked for:** read the files and start implementing the guide; install packages in the venv; add a progress log and a session log for working on several devices.

**Done**
- Built `.venv` (Python 3.12.16) from `requirements.txt`. `uv` was not installed on this device, so it was added inside `.venv` (`.venv\Scripts\uv.exe`). `uv pip sync` removes it, because it is not in `requirements.txt`.
- `src/download.py`: resumable, checksum-verified download. All 43,600 files verified.
- `src/data.py`, `src/preprocess.py`, `src/cohort.py`, `src/plots.py`, and 21 passing tests.
- `notebooks/01_cohort_and_eda.ipynb`: cohort diagram, Table 1, examples per class, age confounding, preprocessing, findings.
- `CLAUDE.md`, `notes/PROGRESS.md` and this log.

**Decisions:** see the table in [PROGRESS.md](PROGRESS.md).

**Checked and changed**
- Longer filter padding made no difference to edge effects, so SciPy's default is used.
- The flat-lead rule finds the same 3 records at any threshold from 1 to 5 s. No saturated leads were found.
- The first "normal" example was bradycardic, so it was replaced with ecg_id 374.

**Not done:** Table 1 is built with pandas, not the `tableone` package the learning path mentions. No CUDA build of PyTorch installed; that is optional and only matters in Phase 3.

**Next:** review Phase 1, then Phase 2.1 (clinical features with neurokit2).
