# ECG Anomaly Detection: Implementation Guide

Private study notes. Git ignores this folder. **You write all the code.** The public face of the project is `README.md` plus the notebooks.

**Goal (revised 2026-12-03):** a portfolio piece for **medical data analyst / data scientist** roles. The engineering stays simple. What it shows is:
- turning raw clinical data into a well-defined **cohort**
- understanding the **clinical meaning** of the signals and labels
- **sound evaluation**: confidence intervals, subgroups, no leakage
- **interpretable** results a clinician could follow
- **clear communication**: a report, figures and honest limitations

The original six-week, four-model plan is in `ECG_Anomaly_Detection_Project_Plan.docx`. Use it for reference only; where the two differ, this guide wins.

---

## 0. The project in one paragraph

Using PTB-XL (21,799 twelve-lead ECGs, 10 s, 100 Hz), learn what a **normal** ECG looks like from healthy recordings only, then score every ECG for how abnormal it is. There are two models: an **Isolation Forest** on clinical features (HR, HRV, QRS/PR/QT), which is an interpretable baseline, and a **1-D convolutional autoencoder** on the signal, which also shows *where* an ECG deviates. Evaluate both on a held-out test fold, overall and per diagnostic group, with confidence intervals and subgroup analysis by age and sex. Choose an alert threshold with a guaranteed false-alarm rate (conformal calibration). Present it all in a report notebook, a README and a small demo app. Research only, not a medical device.

## What a hiring manager should see
| Signal | Where it appears |
|---|---|
| Cohort definition with inclusion and exclusion counts | Cohort flow diagram (Phase 1) |
| Baseline characteristics ("Table 1") | Phase 1 |
| Clinical understanding | Feature choice, heatmap review against ECG physiology (Phases 2–4) |
| Statistical rigor | Patient-level splits, bootstrap CIs, label-shuffle check, a single test-fold run (Phase 4) |
| Bias and generalization awareness | AUROC by age band and sex (Phase 4) |
| Operating-point thinking | Sensitivity at a fixed 5% false-alarm rate (Phase 4) |
| Communication | Report notebook, README, model card (Phase 5) |

## Workflow for every phase
**Plan → Learning → Building → Review.** Read the phase's part of `learning_path.md`, build it, then get the work reviewed against the exit gate.

## Ground rules
1. **Strict-normal rule:** map only `scp_codes` whose `scp_statements.csv` row has `diagnostic == 1` to `diagnostic_class`. A record is a strict normal if its set of classes is exactly `{NORM}`. Decide whether a code with likelihood 0 counts, and state the rule in the README.
2. **Splits:** `strat_fold` 1–8 is train, 9 is validation, 10 is test. These are patient-level.
3. **Test-fold discipline:** fold 10 is used **once**, in Phase 4. Enforce it in code: a split function that refuses fold 10 unless called with `final=True`.
4. **Normalization statistics** are computed after filtering, on train strict normals only, and saved. Everything downstream reuses them.
5. **Seeds** are fixed for anything random.

---

## Environment: one venv, two machines

**One environment**, `.venv` with Python 3.12, defined by `requirements.in` / `requirements.txt`. That's all.

**Laptop (CPU):** everything works. The autoencoder is small, about 7k training records, so CPU training should take minutes to tens of minutes. Try it here first.

**GPU machine (optional, for faster training):**
1. Clone the repo from GitHub. You'll want a GitHub repo for the portfolio anyway.
2. Install uv, then `uv venv .venv --python 3.12` and `uv pip sync` from `requirements.txt`, exactly as on the laptop.
3. Replace the CPU build of PyTorch with a CUDA build. Get the exact command from the selector at pytorch.org → Get Started: choose your OS, *pip*, and the CUDA version your driver supports. Then run it via uv, e.g. `uv pip install --python <venv python> torch --index-url https://download.pytorch.org/whl/<cuXXX> --reinstall`.
4. Check with `python -c "import torch; print(torch.cuda.is_available())"`, which should print `True`.
5. Re-run step 3 after any later `uv pip sync`, in case the sync swapped torch back.
6. Get the data there: either download PTB-XL again into `data/raw/`, or copy your cached `data/processed/*.npy` files.

**Code that runs on both machines (build it in from the start):**
- `device = "cuda" if torch.cuda.is_available() else "cpu"`. Move the model and each batch `.to(device)`.
- Use paths relative to the project root. Never hard-code `C:\Users\...`.
- Save weights with `torch.save(model.state_dict(), path)`. Load them anywhere with `torch.load(path, map_location="cpu")`.
- Bring the trained weights back to the laptop (small files, copy or commit) for evaluation, notebooks and the app.
- Results can differ slightly between GPU and CPU. That's fine, but say which machine trained the reported model.

## Repo layout
```
ECG_Anomaly/
|-- notebooks/              the story, numbered and run top to bottom
|   |-- 01_cohort_and_eda.ipynb
|   |-- 02_baseline_isolation_forest.ipynb
|   |-- 03_autoencoder.ipynb
|   `-- 04_evaluation.ipynb   final results; the centrepiece
|-- src/                    reusable code the notebooks import
|   |-- data.py             load, labels, splits
|   |-- preprocess.py       filter, normalize
|   |-- features.py         clinical features
|   |-- models.py           Isolation Forest wrapper, autoencoder
|   |-- evaluate.py         metrics, bootstrap CIs, subgroups
|   |-- calibrate.py        conformal threshold
|   `-- train.py            autoencoder training script (the one thing you run on the GPU)
|-- app/app.py              small demo (Phase 5)
|-- models/                 trained weights (small; commit the final ones)
|-- reports/figures/        exported figures used in the README
|-- reports/results.csv     every metric, one row each
|-- tests/
|-- requirements.in / .txt
|-- pyproject.toml
`-- README.md
```
**Notebooks tell the story, `src/` does the work.** Logic that's used more than once, or that must be correct (labels, splits, preprocessing, metrics), goes in `src/` and gets a test. Notebooks import it and show the results.

`models/` is in `.gitignore` for now. When you have final weights, remove that line or commit them with `git add -f`.

## Everyday commands (PowerShell, project root)
```powershell
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\ruff.exe check . --fix
.venv\Scripts\ruff.exe format .
.venv\Scripts\python.exe -m src.train          # autoencoder training
.venv\Scripts\jupyter.exe lab
.venv\Scripts\streamlit.exe run app\app.py --server.address localhost
```

---

## Phase 0: Setup ✅
uv, `.venv` (with JupyterLab), `requirements.txt`, PTB-XL in `data/raw/`, git, README.

---

## Phase 1: Cohort and exploration
**Learning:** Parts B and C. **Output:** `01_cohort_and_eda.ipynb`, `src/data.py`, `src/preprocess.py`.

### 1.1 Load (`src/data.py`)
- Read `ptbxl_database.csv` (`index_col="ecg_id"`).
- `wfdb.rdsamp(str(Path("data/raw") / filename_lr))` returns `(signal, meta)`. The path has no extension. The signal is (1000, 12) in mV, and lead names are in `meta["sig_name"]`.
- Plot one record's 12 leads stacked, with a shared x-axis in seconds.
- Load all records into a float32 array `(N, 1000, 12)` in metadata row order, and cache it as `.npy` in `data/interim/`.
- **Test:** a loaded record has shape (1000, 12) and 12 lead names.

### 1.2 Labels and splits (`src/data.py`)
- `scp_codes` is a **string** holding a dict, so parse it with `ast.literal_eval`.
- Map codes to superclasses, then compute `is_strict_normal`, `is_abnormal`, one bool per class (MI, STTC, CD, HYP) and `no_superclass`.
- **Test:** no `patient_id` appears in more than one split.

### 1.3 Cohort flow diagram ⭐
Count records at each step and draw it as a simple box diagram (matplotlib, or a table):
```
All PTB-XL records (n = 21,799)
 ├─ excluded: no diagnostic superclass (n = ?)
 ├─ excluded: quality flags, if you drop any (n = ?)
 └─ analysed (n = ?)
     ├─ strict normal (n = ?)  → train / val / test counts
     ├─ abnormal (n = ?)       → val / test counts, by class
     └─ NORM + another class (n = ?) → excluded from training; say how you treat them in evaluation
```

### 1.4 Table 1: baseline characteristics ⭐
Strict normal vs. abnormal: n, age (median and IQR), % female, % of each class, and recording quality flags (`baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`). Add a column per split. Clinical papers always open with this table.

### 1.5 Exploration
- Counts per class and per fold.
- Example 12-lead plots per class, annotated with what a clinician would look for.
- The age difference between normal and abnormal records, a **confounder** to come back to in Phase 4.
- Finish the notebook with 5–10 bullet-point findings.

### 1.6 Preprocessing (`src/preprocess.py`)
- 4th-order Butterworth band-pass, 0.5–40 Hz, `fs=100`, using `output="sos"` and `sosfiltfilt` along the time axis.
- Per-lead z-score from train-normal statistics, saved to disk.
- Quality flags for flat or saturated leads. Decide whether to keep or drop flagged records, and report the decision in the cohort diagram.
- **Tests:** shape unchanged, no NaNs, train mean ≈ 0 and std ≈ 1, and a 0.1 Hz sine is attenuated.

**Exit gate:** cohort diagram, Table 1 and findings are in the notebook, and all tests pass.

---

## Phase 2: Interpretable baseline
**Learning:** Parts C3 and D. **Output:** `02_baseline_isolation_forest.ipynb`, `src/features.py`, `src/evaluate.py`.

### 2.1 Clinical features (`src/features.py`)
- Run neurokit2 on lead II (index 1): `ecg_peaks`, then `ecg_delineate`.
- Per record: mean HR, SDNN, RMSSD, QRS duration, PR and QT intervals (also QTc, Bazett), plus per-lead mean/std/range.
- Delineation sometimes fails. Catch the error, fill with the **train median**, and add `*_missing` flags. Report the failure rate.
- **Sanity check:** feature distributions in strict normals should fall in textbook normal ranges (HR 60–100, QRS < 120 ms, …). If they don't, investigate before going further.
- Cache the feature table as Parquet.

### 2.2 Isolation Forest
- Scaler and `IsolationForest(n_estimators=300, max_samples=256, random_state=SEED)`, fitted on **train strict normals**.
- Score = `-score_samples(X)`.

### 2.3 Evaluation module (`src/evaluate.py`), reused for everything
- AUROC and AUPRC, normal vs. any abnormal, and AUROC per class.
- Bootstrap 95% CIs (1000 resamples).
- Label-shuffle check: AUROC ≈ 0.5.
- `subgroup_auroc(scores, labels, groups)` for age bands and sex (used in Phase 4).
- Append each result to `reports/results.csv`.

### 2.4 Interpretation ⭐
- For the 20 highest-scoring validation records, which features are out of range? Do they make clinical sense? A long QRS fits CD, and so on.
- Plot feature distributions for normal vs. each class.

**Exit gate:** validation AUROC with CIs, plus a short clinical interpretation.

---

## Phase 3: Autoencoder and heatmaps
**Learning:** Part E. **Output:** `03_autoencoder.ipynb`, `src/models.py`, `src/train.py`. GPU optional.

### 3.1 Model
- Input (N, 12, 1000).
- Encoder: Conv1d 12 → 32 → 64 → 128, kernel 7, stride 2, padding 3, then BatchNorm and ReLU. The time axis shrinks 1000 → 500 → 250 → 125. Flatten, then Linear to a latent of 32–64.
- Decoder: a mirror image using ConvTranspose1d. **The output length must be exactly 1000.**
- Start small, and grow the model only if needed.

### 3.2 Training (`src/train.py`, the script you can run on the GPU)
- MSE loss, Adam with lr 1e-3, batch size 64. Train on train normals and early-stop on validation-normal loss (patience 10). Save the best `state_dict` to `models/`.
- Log each epoch's train and validation loss to a CSV, and plot the curves in the notebook.
- Run 3 seeds for the final configuration and report mean ± std.
- If abnormal ECGs reconstruct too well, shrink the latent or add input noise during training only.

### 3.3 Scores and heatmaps
- Score = mean squared error per record. Keep the per-lead, per-time-step error.
- Heatmap: the 12 leads stacked, with squared error as a colour overlay on a fixed colour scale.
- **Per-lead error by class** ⭐: which leads carry the most error for MI vs. STTC vs. CD vs. HYP? Does that fit the physiology?

**Exit gate:** AE vs. IF validation AUROC, loss curves, and example heatmaps per class.

---

## Phase 4: Clinical evaluation (the centrepiece)
**Learning:** Part F. **Output:** `04_evaluation.ipynb`, `src/calibrate.py`. **This is the only phase that touches fold 10, and only once.**

### 4.1 Operating point: conformal threshold
1. Take the scores of fold-9 **strict normals**: s₁…sₙ. With α = 0.05, k = ⌈(n+1)(1−α)⌉, and τ is the k-th smallest score (∞ if k > n).
2. Flag a record if its score > τ.
- **Test:** with uniform random scores, the false-alarm rate ≈ α.

### 4.2 Final results on fold 10
- **Headline table:** both models, AUROC and AUPRC with 95% CIs, overall and per class.
- **At τ:** observed false-alarm rate on test normals (should be ≤ 5% ± sampling error), plus sensitivity per class. This is the number a clinician cares about.
- ROC curves per class, both models.

### 4.3 Subgroup analysis ⭐
- AUROC by **age band** (e.g. < 40, 40–60, 60–75, > 75) and by **sex**, with CIs.
- **Age as a confounder:** abnormal patients are older. Does the score partly measure age? Correlate score with age *within* strict normals, and compare AUROC age-matched vs. overall.

### 4.4 Error analysis ⭐
- **Missed abnormals:** which classes are missed, and are they the subtle ones?
- **False alarms:** do they have quality flags, such as noise or baseline drift?
- **Heatmap review:** 20 abnormal test cases across classes. Does the high-error region match where the condition should show (ST/T for STTC, QRS for CD, Q waves/ST for MI, QRS amplitude for HYP)? Report the share that match.

**Exit gate:** final results table, subgroup table, error analysis. Retune nothing after this.

---

## Phase 5: Communicate
**Learning:** Parts G and H.

### 5.1 README (what recruiters read)
In this order:
1. One-paragraph summary.
2. Headline results table.
3. Two or three key figures: cohort diagram, ROC per class, a heatmap.
4. Data and the cohort definition.
5. Methods, briefly.
6. Subgroup findings.
7. Limitations.
8. How to reproduce.
9. The disclaimer.

### 5.2 Model card
Use Mitchell et al. (2019) as a guide. Short sections: intended use (research and education only), data, metrics, subgroup results, limitations, ethical considerations. It can be a section in the README or a separate `MODEL_CARD.md`.

### 5.3 Small demo app (`app/app.py`)
- Pick a PTB-XL test record, or upload a 12-lead CSV (100 Hz, 10 s, one column per lead).
- Show the 12-lead plot with the error heatmap, the score, τ and the alert, plus the IF features that are out of range.
- Disclaimer on screen.
- Running it locally is enough. Deploying to Streamlit Community Cloud is a nice bonus, not a requirement. Record a short GIF for the README.

### 5.4 Polish
- Notebooks run top to bottom without errors, with outputs saved and clear markdown between the steps.
- A fresh clone plus the README steps gives the same numbers.
- Optionally, a short write-up or blog post, which helps in interviews.

**Exit gate:** a README you'd be happy to show in an interview.

---

## Optional extensions (after Phase 5)
| Extension | Why |
|---|---|
| Lead-II-only model | Relevant to monitors and wearables (1–3 leads) |
| VAE | Probabilistic score; reuses AE code |
| SHAP on the IF features | Per-record feature explanations |
| Survival or outcome angle | Not available in PTB-XL. Mention it as future work with other datasets (e.g. MIMIC-IV-ECG) |
| External validation | Test on another ECG dataset (e.g. the Chapman–Shaoxing or Georgia sets from PhysioNet), the strongest possible addition |

## Top risks
| Risk | Guard |
|---|---|
| Patient leakage | Official folds, plus the overlap test |
| Tuning on test | Fold 10 only in Phase 4, behind a `final=True` guard |
| Score really measures age | Subgroup and age-matched analysis |
| AE reconstructs abnormal ECGs too well | Tight latent, denoising |
| Overclaiming | Limitations, model card, disclaimer |

## Progress checklist
- [x] Phase 0: setup and data
- [ ] Phase 1: load, labels, splits, cohort diagram, Table 1, EDA, preprocessing + tests (built 2026-12-27, to be reviewed)
- [ ] Phase 2: features, Isolation Forest, evaluation module, interpretation (built 2026-12-27, to be reviewed)
- [ ] Phase 3: autoencoder, loss curves, heatmaps, per-lead error by class (built 2026-12-27, to be reviewed)
- [ ] Phase 4: conformal τ, final fold-10 results, subgroups, error analysis (built 2026-12-27; your 20-heatmap review is still open)
- [ ] Phase 5: README, model card, demo app, fresh-clone check (built 2026-12-27; see [CHECKLIST.md](../CHECKLIST.md))
