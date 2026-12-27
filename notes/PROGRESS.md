# Progress

Where the project stands now. Read this first on any device; the history is in [SESSION_LOG.md](SESSION_LOG.md).

**Last updated:** 2026-12-27
**Now:** All phases built, waiting for your review. **The test fold has been used: retune nothing.**
**Next:** your review, using [CHECKLIST.md](../CHECKLIST.md). After that, the best extension is external validation.

| Phase | Status |
|---|---|
| 0 Setup | Done |
| 1 Cohort and exploration | Built; to be reviewed |
| 2 Isolation Forest baseline | Built; to be reviewed. Validation AUROC 0.77 (0.74–0.78) |
| 3 Autoencoder and heatmaps | Built; to be reviewed. Validation AUROC 0.79 (0.77–0.81) with MSE, 0.82 (0.80–0.84) with relative error |
| 4 Clinical evaluation (only use of fold 10) | Built; to be reviewed. Test AUROC 0.78 (0.76–0.80); 41% caught at 5.4% false alarms |
| 5 README, model card, demo app | Built; to be reviewed |

## Set up another device
`data/` and `.venv` are not in Git (`models/` is, with the final weights), so each device builds its own (about 0.5 GB raw data, 2 GB of caches):

```powershell
git pull
uv venv .venv --python 3.12
uv pip sync --python .venv\Scripts\python.exe requirements.txt
.venv\Scripts\python.exe -m src.download      # about 6 min on 2026-12-27
.venv\Scripts\python.exe -m src.preprocess    # a few minutes the first time
.venv\Scripts\python.exe -m src.features      # about 1.5 min
.venv\Scripts\python.exe -m src.features --test
.venv\Scripts\python.exe -m pytest -q         # expect 60 passed, none skipped
```

`requirements.txt` installs the CPU build of PyTorch. For a GPU, run this after every `uv pip sync` (the laptop with the RTX 3050 has it):

```powershell
uv pip install --python .venv\Scripts\python.exe "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132 --no-deps
```

**Do not delete `reports/final_scores.csv` or rerun `src.final`.** It holds the one scoring of the test fold, and notebook 04 reads it. Notebook 04 also needs `data/processed/features_test.parquet`.

When you stop work, commit and push. When you start on another device, pull first.

## Hosted app
Live since 2026-12-27 on Streamlit Community Cloud: https://ecganomalydetection-monish.streamlit.app/ The "PTB-XL test record" option appears only where the dataset is in `data/raw`, so not online. It installs `app/requirements.txt`, a short Linux list with CPU PyTorch, instead of the main one. When a main pin changes, recompile it with the command in `app/requirements.in`. A push to `main` updates the hosted app.

## For you to do
Everything is in [CHECKLIST.md](../CHECKLIST.md).

## Decisions
| Decision | Why |
|---|---|
| SCP codes with likelihood 0 count | PTB-XL uses 0 for "not stated". Affects 127 records. |
| NORM + another class (445) is its own group | Ambiguous label. Not fitted on, left out of the main comparison, reported separately. Leaving them out can make results look slightly better, so Phase 4 must show them. |
| Exclude only flat or saturated leads (3 records) | Annotator-noted noise is kept, because real recordings are noisy. |
| Ages masked as 300 are set to 90 | They mean "above 89". Use medians. |
| Strict normals keep rhythm codes such as PVC or AF | Follows the strict-normal rule, but the reference group is less pure. |
| Intervals use neurokit2's `prominence` method on lead II | Separated 1st-degree AV block and LBBB better than the default `dwt` on training records. |
| Rhythm comes from the steadier of leads II and V5 | Lead II alone missed or doubled beats in about 3% of regular normals; now 0.3%. |
| Per-lead mean is not a feature | Filtering makes it about zero. |
| Bootstrap resamples patients, not records | ECGs from one patient are not independent. |
| Age alone is reported next to every model | It is the number to beat. |
| Autoencoder: bottleneck 32, no input noise | Rule fixed before the sweep: best validation AUROC, or a smaller bottleneck without noise if within 0.01 (0.792 vs. 0.796). |
| Seed 0 is the reported model | Fixed in advance. Seeds 1 and 2 show stability (SD 0.002). Trained on the RTX 3050. |
| Main score is MSE | Chosen by the owner on 2026-12-27, before the test fold was scored. Relative error is secondary. |
| Phase 4 plan written before scoring | [PHASE4_PLAN.md](PHASE4_PLAN.md). Nothing was changed afterwards. |

## Keep in mind
- **Age alone gives AUROC 0.72 on train and 0.78 on validation.** The Isolation Forest does not beat it overall, but does within age bands (0.70–0.78 vs. 0.52–0.67).
- `qrs` runs short (normal median 70 ms), so never apply the clinical 120 ms limit to it. RBBB is barely visible to it.
- `nk.ecg_simulate` hangs with the pinned packages. Tests build their own synthetic ECG.
- On test, MSE is not better than age overall (0.78 each), but is at the same age (0.76 vs. 0.55). Always report both.
- After filtering, the first and last 0.5 s have about 17% higher RMS than the middle, and autoencoder error more than doubles in the last 0.25 s. Do not read colour there as clinical.
- Heatmaps do not show ST changes well (STTC error in ST-T is 1.1 times normal), and QRS lights up even in normals. Expect this in the Phase 4 heatmap review.
- 25 records peak above 10 mV and are kept. Check them if they dominate the anomaly scores.
- `wfdb.rdsamp` works in the pinned version but is deprecated in favour of `read_signals`.
