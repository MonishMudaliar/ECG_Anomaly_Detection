# Progress

Where the project stands now. Read this first on any device; the history is in [SESSION_LOG.md](SESSION_LOG.md).

**Last updated:** 2026-12-27
**Now:** Phases 1 to 3 built, waiting for your review against their exit gates.
**Next:** Phase 4, the only use of fold 10. Settle the open question below first.

| Phase | Status |
|---|---|
| 0 Setup | Done |
| 1 Cohort and exploration | Built; to be reviewed |
| 2 Isolation Forest baseline | Built; to be reviewed. Validation AUROC 0.77 (0.74–0.78) |
| 3 Autoencoder and heatmaps | Built; to be reviewed. Validation AUROC 0.79 (0.77–0.81) with MSE, 0.82 (0.80–0.84) with relative error |
| 4 Clinical evaluation (only use of fold 10) | Not started |
| 5 README, model card, demo app | Not started |

## Set up another device
`data/`, `models/` and `.venv` are not in Git, so each device builds its own (about 0.5 GB raw data, 2 GB of caches):

```powershell
git pull
uv venv .venv --python 3.12
uv pip sync --python .venv\Scripts\python.exe requirements.txt
.venv\Scripts\python.exe -m src.download      # about 6 min on 2026-12-27
.venv\Scripts\python.exe -m src.preprocess    # a few minutes the first time
.venv\Scripts\python.exe -m src.features      # about 1.5 min
.venv\Scripts\python.exe -m src.train         # about 3.5 min on an RTX 3050; roughly 13 s per epoch on CPU
.venv\Scripts\python.exe -m pytest -q         # expect 42 passed, none skipped
```

`requirements.txt` installs the CPU build of PyTorch. For a GPU, run this after every `uv pip sync` (the laptop with the RTX 3050 has it):

```powershell
uv pip install --python .venv\Scripts\python.exe "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132 --no-deps
```

Run notebook 02 before 03, because 03 loads the Isolation Forest that 02 saves.

When you stop work, commit and push. When you start on another device, pull first.

## Open question before Phase 4
Which autoencoder score is the main one? The guide says MSE. Relative error did better on validation, but was chosen after seeing those results. Current plan: MSE stays the main score and relative error is reported beside it. Decide **before** touching fold 10.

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

## Keep in mind
- **Age alone gives AUROC 0.72 on train and 0.78 on validation.** The Isolation Forest does not beat it overall, but does within age bands (0.70–0.78 vs. 0.52–0.67).
- `qrs` runs short (normal median 70 ms), so never apply the clinical 120 ms limit to it. RBBB is barely visible to it.
- `nk.ecg_simulate` hangs with the pinned packages. Tests build their own synthetic ECG.
- Test-fold features are not built yet. In Phase 4: `build("test", final=True)`.
- After filtering, the first and last 0.5 s have about 17% higher RMS than the middle, and autoencoder error more than doubles in the last 0.25 s. Do not read colour there as clinical.
- Heatmaps do not show ST changes well (STTC error in ST-T is 1.1 times normal), and QRS lights up even in normals. Expect this in the Phase 4 heatmap review.
- 25 records peak above 10 mV and are kept. Check them if they dominate the anomaly scores.
- `wfdb.rdsamp` works in the pinned version but is deprecated in favour of `read_signals`.
