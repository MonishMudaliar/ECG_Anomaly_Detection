# ECG Anomaly Detection: What to Do and How (Self-Build Guide)

> Working notes made from `ECG_Anomaly_Detection_Project_Plan.docx`.
> This guide contains **no starter code and no project skeleton**. It tells you what to build, in what order, how each piece works, and what to check before moving on. You write all of it yourself.

---

## 0. The project in one paragraph

Train models **only on healthy ECGs** (PTB-XL, 100 Hz, 12 leads × 1000 samples). Each model gives every ECG an **anomaly score** (higher means less normal). Compare four kinds of model: Isolation Forest, Autoencoder/VAE, Deep SVDD and zero-shot MOMENT. Turn scores into yes/no alerts with **conformal prediction**, which guarantees a false-alarm rate of 5% or less. Show **where** the anomaly is with error heatmaps. Finish with a Streamlit demo and a write-up. Plan: 6 weeks at 10–15 h/week, CPU laptop.

---

## 1. Things to decide or fix before you start

These are gaps or traps in the plan that I noticed:

1. **You're on Windows (decided).** The plan's commands are written for Linux/macOS. This guide uses Windows/PowerShell throughout:
   - **No Makefile.** The one-command runner is a small Python CLI in `src/pipeline.py` with argparse subcommands: `python -m src.pipeline data|features|train|evaluate|calibrate|app|all`. Log this as decision **D-002**.
   - **Don't activate. Call the venv's Python directly**, e.g. `.venv\Scripts\python.exe` and `.venv-moment\Scripts\python.exe`. This avoids PowerShell's ExecutionPolicy block on `Activate.ps1`. If you do want to activate, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then `.venv\Scripts\Activate.ps1`.
   - **Quote paths.** The project folder name (`ECG Anomaly`) contains a space.
2. **"Strictly normal" needs a precise rule.** `scp_codes` mixes *diagnostic* statements with *form* and *rhythm* statements. Map only the codes where `scp_statements.csv` has `diagnostic == 1` to `diagnostic_class`. Then a record is strictly normal if the resulting set is exactly `{NORM}`. You also need to decide whether a code with likelihood 0 counts. Write down your rule.
3. **Deep SVDD and BatchNorm.** The plan says to remove biases from the encoder. BatchNorm's affine shift is also a bias. Use `affine=False` or drop BatchNorm in the SVDD network, or the network can collapse to a trivial solution.
4. **Normalization statistics.** Compute per-lead mean/std **after** filtering, on **train normals only**, and save them to disk. Every other split and the app must reuse those saved numbers.
5. **Test fold (10) discipline.** Touch it only in Phase 3 (final comparison) and Phase 4 (coverage check). One way to enforce this is a loader that refuses to return fold 10 unless you pass a `final=True` flag.

---

## 2. Phase-by-phase plan

> **Windows cheat sheet**
> - Main env Python: `.venv\Scripts\python.exe`. MOMENT env Python: `.venv-moment\Scripts\python.exe`. Tools installed in a venv live next to it, e.g. `.venv\Scripts\mlflow.exe` and `.venv\Scripts\pre-commit.exe`.
> - Quote any path with a space: `cd "$HOME\Desktop\Monish\ECG Anomaly"`.
> - In PowerShell, `curl` is an alias for `Invoke-WebRequest`. Type `curl.exe` to get real curl.
> - Windows ships `tar.exe` (bsdtar), which can also extract `.zip` files.
> - PowerShell 5.1 has no `&&`. Run commands on separate lines, or use `cmd1; if ($?) { cmd2 }`.
> - In `python -c "..."` one-liners, use single quotes inside the Python code. PowerShell 5.1 mangles nested double quotes.

### Phase 0: Setup (days 1–3)

Run everything from the project root in PowerShell, one step at a time. Don't move on until the step's **Check** passes.

> **Status (2026-11-22): the skeleton has been created.** Done: Steps 1 and 2, the files in Steps 3 and 6 (`requirements/*.in`, `pyproject.toml`, `.pre-commit-config.yaml`), and Step 7 (docs). Every `src/` and `tests/` file is a docstring describing what to build. **Left for you:** Step 0, the commands in Step 3, Step 4, Step 5, the commands in Step 6, and Step 8. See `docs/learning_path.md` → "What to do right now".

#### Step 0. Install uv and the two Pythons
```powershell
winget install --id astral-sh.uv -e
# fallback if winget fails:
# powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
Close and reopen the terminal so `uv` is on PATH, then:
```powershell
uv python install 3.12 3.11
```
**Check:** `uv python list --only-installed` shows 3.12 and 3.11. Your system Python 3.14 stays as it is and isn't used by the project.

#### Step 1. Git repo and folders
```powershell
cd "$HOME\Desktop\Monish\ECG Anomaly"
git init
mkdir data\raw, docs, src\data, tests, requirements
```
Create the other folders only when a phase needs them. The planned layout is the plan's section 5.3, adjusted for Windows:
```
ECG Anomaly/
|-- data/                  # git-ignored: raw/, interim/, processed/
|-- src/
|   |-- data/              # load.py, labels.py, preprocess.py
|   |-- features/          # clinical.py
|   |-- models/            # iforest, autoencoder, vae, svdd, moment_zs (.py)
|   |-- calibration/       # conformal.py
|   |-- evaluation/        # metrics.py, heatmaps.py
|   `-- pipeline.py        # CLI: data | features | train | evaluate | calibrate | app | all
|-- app/                   # streamlit_app.py
|-- tests/
|-- notebooks/             # exploration only, never the source of truth
|-- reports/
|-- docs/                  # decision_log.md, requirements.md
|-- configs/               # one YAML per model
|-- requirements/          # main.in/main.txt, moment.in/moment.txt
|-- pyproject.toml         # ruff + pytest config
`-- .pre-commit-config.yaml
```
Keep the plan docx and this guide at the root, or move them into `docs\`. Either is fine.

**Check:** `git status` works.

#### Step 2. `.gitignore`
Create `.gitignore` at the root with:
```
data/
mlruns/
mlflow.db
.venv*/
__pycache__/
.pytest_cache/
.ruff_cache/
.ipynb_checkpoints/
~$*
```
(`~$*` covers the lock files Word creates while the docx is open.)

**Check:** after you create the venvs and download the data, `git status` doesn't list `data/` or `.venv/`.

#### Step 3. Two pinned environments (NFR-3)
Write the top-level dependencies into `.in` files, then let uv pin exact versions into `.txt` files. Commit both.

`requirements\main.in`:
```
wfdb
numpy
pandas
pyarrow
scipy
neurokit2
scikit-learn
pyod
torch
mlflow
matplotlib
plotly
streamlit
pyyaml
pytest
ruff
pre-commit
```
`requirements\moment.in`:
```
momentfm
pandas
pyarrow
```
Then:
```powershell
# main (3.12)
uv venv .venv --python 3.12
uv pip compile requirements\main.in -o requirements\main.txt --python-version 3.12
uv pip sync --python .venv\Scripts\python.exe requirements\main.txt

# MOMENT (3.11)
uv venv .venv-moment --python 3.11
uv pip compile requirements\moment.in -o requirements\moment.txt --python-version 3.11
uv pip sync --python .venv-moment\Scripts\python.exe requirements\moment.txt
```
Notes:
- Torch from PyPI on Windows is the CPU build. That's what the plan assumes (a CPU laptop).
- momentfm pins old versions of `transformers`, `numpy` and `torch`. That's the reason it has its own environment. If the MOMENT compile fails, copy the error into the decision log before you try to fix it.
- To add a package later, edit the `.in` file and re-run the compile and sync lines. Never `pip install` straight into a venv.

**Check:**
```powershell
.venv\Scripts\python.exe -c "import wfdb, torch, mlflow, neurokit2, pyod; print(torch.__version__)"
```

#### Step 4. Download PTB-XL v1.0.3 (100 Hz only)
PhysioNet offers the dataset as a single zip of about 1.7 GB, which includes `records500/`. Download it once, extract only what you need, then delete the zip. That way `records500/` never ends up on disk.
```powershell
mkdir data\download
curl.exe -L -o data\download\ptbxl.zip https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip
tar -xf data\download\ptbxl.zip -C data\raw --strip-components=1 "*/records100/*" "*/ptbxl_database.csv" "*/scp_statements.csv"
Remove-Item data\download\ptbxl.zip
```
Fallback if the big download keeps failing: fetch each record's `.hea` and `.dat` from `https://physionet.org/files/ptb-xl/1.0.3/<filename_lr>`, using the paths in the CSV. That's about 43,600 small requests, so it's much slower. Use it only if you have to.

**Check:**
```powershell
(Get-ChildItem data\raw\records100 -Recurse -Filter *.dat).Count   # 21799
(Import-Csv data\raw\ptbxl_database.csv).Count                      # 21799
Test-Path data\raw\scp_statements.csv                              # True
```

#### Step 5. MLflow (local SQLite file)
MLflow tracks runs in a single local file, `mlflow.db` (decision D-006). SQLite is built into Python, so there's nothing to install. The older file store (`./mlruns` as the tracking URI) now raises an error. Always set the URI explicitly to `sqlite:///mlflow.db` and run from the project root. Smoke test:
```powershell
.venv\Scripts\python.exe -c "import mlflow; mlflow.set_tracking_uri('sqlite:///mlflow.db'); mlflow.set_experiment('phase0-smoke'); r = mlflow.start_run(); mlflow.log_param('hello', 1); mlflow.log_metric('x', 0.5); mlflow.end_run(); print('ok')"
.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```
The first run may print database setup messages. Open http://127.0.0.1:5000 and stop the server with Ctrl+C. Saved artifacts (plots, weights) go into `mlruns\`. Both are in `.gitignore`.

**Check:** the `phase0-smoke` run shows up in the UI.

#### Step 6. pre-commit (ruff + pytest)
`pyproject.toml` (tool config only, not a package definition):
```toml
[tool.ruff]
target-version = "py312"
line-length = 100

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```
`.pre-commit-config.yaml`:
```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.8.0          # run `pre-commit autoupdate` to bump to the latest
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
  - repo: local
    hooks:
      - id: pytest
        name: pytest
        entry: .venv/Scripts/python.exe -m pytest -q
        language: system
        pass_filenames: false
        always_run: true
```
```powershell
.venv\Scripts\pre-commit.exe autoupdate
.venv\Scripts\pre-commit.exe install
```
**Gotcha:** pytest exits with code 5 ("no tests collected") when `tests\` has no real tests, and that blocks every commit. In the skeleton's `.pre-commit-config.yaml`, the pytest hook is therefore **commented out**. Uncomment it once you've written your first test in Step 8.

**Check:** `.venv\Scripts\pre-commit.exe run --all-files` passes.

#### Step 7. Docs
- `docs\requirements.md`: copy BR-1–4, FR-1–13, NFR-1–6 and the train/validation/test split table from sections 3.1–3.4 of the plan. Keep the IDs, because commit messages and the decision log refer to them.
- `docs\decision_log.md`: one entry per decision, with **ID, date, decision, why, alternatives considered**. Start with:
  - **D-001** Environments managed with uv (two venvs, pinned with `uv pip compile`).
  - **D-002** Python CLI (`python -m src.pipeline …`) instead of a Makefile, because the project runs on Windows.
  - **D-003** Download the full PTB-XL zip once and extract only `records100/` plus the two CSVs.
  - **D-004** MLflow local file store (later superseded by **D-006**: SQLite at `sqlite:///mlflow.db`).
  - Add a **Parking lot** section at the bottom (see section 4).

#### Step 8. Exit gate (you write this code)
- Read the CSV with pandas and pick any row. Its `filename_lr` column (e.g. `records100/00000/00001_lr`) is the record path **without an extension**.
- `signal, meta = wfdb.rdsamp(str(Path("data/raw") / filename_lr))`. `signal.shape` should be `(1000, 12)`. Lead names are in `meta["sig_name"]` and the sampling rate is in `meta["fs"]` (100).
- Plot all 12 leads stacked: 12 matplotlib subplots, a shared x-axis in seconds (`np.arange(1000) / 100`), and each lead's name as its y-label.
- Put the loading function in `src\data\load.py`. Wire up `python -m src.pipeline data` to load and plot one record. For now, `pipeline.py` only needs the one `data` subcommand.
- First test, `tests\test_load.py`: the loaded record has shape `(1000, 12)` and 12 lead names.
- Check MOMENT in its own environment:
  ```powershell
  .venv-moment\Scripts\python.exe -c "import momentfm; print('momentfm ok')"
  ```
  Optional: also call `MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small", ...)`, which downloads about 150 MB of weights. On Windows, Hugging Face may warn that symlinks aren't supported. That warning is harmless.
- Then make your first commit:
  ```powershell
  git add .
  git commit -m "chore: phase 0 setup"
  ```

**Exit gate:** `.venv\Scripts\python.exe -m src.pipeline data` loads one record and plots all 12 leads, `import momentfm` works in `.venv-moment`, `pre-commit run --all-files` passes, and the MLflow smoke run is visible in the UI.

---

### Phase 1: Data foundation and baseline (week 1)

#### Step 1. Labels (FR-1, FR-2)
- Load `ptbxl_database.csv`. `scp_codes` is a **string** holding a dict, so parse it with `ast.literal_eval`.
- Build a mapping from code to superclass using `scp_statements.csv` rows where `diagnostic == 1`.
- For each record, compute its **set of superclasses**.
- Derive these columns: `is_strict_normal`, `is_abnormal`, one boolean per superclass, and `no_superclass` (to exclude and count).
- Splits: folds 1–8 are train, fold 9 is validation, fold 10 is test.
- **Test to write:** no `patient_id` appears in more than one split.

#### Step 2. Exploration (plan section 4.4)
- Counts per superclass and per fold.
- How many NORM records also carry another superclass. These are excluded from training.
- Quality columns in the metadata: `baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`.
- Age and sex for normal vs. abnormal records. This is the confounder to mention later.
- Five random 12-lead plots per superclass.
- Write a short summary in `reports/` or the decision log.

#### Step 3. Preprocessing (FR-3)
- Use a 4th-order Butterworth band-pass filter, 0.5–40 Hz, with `fs=100`. Build it with `scipy.signal.butter(..., output='sos')` and apply it with `sosfiltfilt` along the time axis (zero phase).
- Apply per-lead z-score normalization using the saved training statistics.
- Store the result as a float32 array of shape `(N, 1000, 12)` in an `.npy` file. Transpose it to `(N, 12, 1000)` only when feeding PyTorch.
- Quality flags: a lead is flat if its std is near 0, and saturated if many samples sit at the min/max value. Decide whether to keep or drop flagged records, and log the decision.
- **Tests to write:** output shape is unchanged; there are no NaNs; after normalization, the train mean is about 0 and the std is about 1; a pure 0.1 Hz sine wave is strongly attenuated.

#### Step 4. Clinical features (FR-4)
- Run neurokit2 on **lead II** (index 1): use `nk.ecg_peaks` for R-peaks and `nk.ecg_delineate` for wave boundaries.
- Per record, compute mean HR, SDNN, RMSSD, QRS duration, PR interval, QT interval, plus mean/std/range for each lead.
- With 10 s at 100 Hz there are only about 10 beats, so delineation will sometimes fail. Wrap it in try/except. Fill missing values with the **train median** and add a `*_missing` indicator column.
- Cache the feature table as Parquet. This step is slow, so run it only once.

#### Step 5. Isolation Forest (FR-5)
- Standardize the features using a scaler fitted on train normals.
- `IsolationForest(n_estimators=300, max_samples=256, random_state=SEED)`, fitted on **train strict normals only**.
- Score = `-model.score_samples(X)`, so higher means more anomalous.

#### Step 6. Evaluation module (FR-11)
This module is reused by every later model, so build it carefully once. It should take scores plus the label table and return:
- AUROC and AUPRC for strict-normal vs. any-abnormal.
- AUROC for strict-normal vs. each of MI, STTC, CD and HYP.
- Bootstrap 95% CIs with 1000 resamples.
- A label-shuffle sanity check, where AUROC should be about 0.5.

Log every result to MLflow.

**Exit gate:** baseline per-group AUROC recorded and the patient-overlap test passing. **Decision:** keep or revise the OBJ-2 target of 0.80.

---

### Phase 2: Reconstruction models (weeks 2–3)

#### Autoencoder (FR-6)
- Start with the **smallest model that trains**, then add complexity.
- Encoder: Conv1d with channels 12 → 32 → 64 → 128, kernel 7, stride 2, padding 3, then BatchNorm and ReLU. The time axis shrinks 1000 → 500 → 250 → 125. Flatten, then a Linear layer down to a latent of size 32–64.
- Decoder: a Linear layer back up, reshape, then ConvTranspose1d layers that mirror the encoder. **Check that the output length is exactly 1000**; adjust `output_padding` or crop if it isn't.
- Training: MSE loss, Adam with lr 1e-3, batch size 64. Train on train normals and early-stop on **validation-normal** loss (patience 10). Save the best weights.
- Score = mean squared error per record. Also keep the **per-lead, per-time-step error array** for the heatmaps.
- If abnormal ECGs reconstruct too well, shrink the latent size or add Gaussian noise to the input during training only (a denoising AE).

#### VAE
- Same network, but the encoder outputs `mu` and `logvar`. Sample with the reparameterization trick: `z = mu + exp(0.5*logvar) * eps`.
- Loss = reconstruction + β·KL, where KL = `-0.5 * sum(1 + logvar - mu² - exp(logvar))`.
- KL warm-up: increase β linearly from 0 to 1 over the first 10 epochs.
- Scores to compare: (a) reconstruction error averaged over about 10 latent samples, and (b) negative ELBO.

#### Conventions for both
- Name runs `{model}-{window}-{latent}-{date}`. Tune on fold 9 only. Run three seeds for the final configuration.

**Exit gate:** at least one of AE/VAE beats Isolation Forest on overall AUROC, or you document why it doesn't. Training must finish in under 60 minutes and use under 8 GB.

---

### Phase 3: One-class and foundation models (week 4)

#### Deep SVDD (FR-7)
1. Take your trained AE encoder and make a **bias-free** copy: `bias=False` in Conv and Linear layers, and no affine BatchNorm (see section 1).
2. Run one forward pass over train normals. The centre **c** is the mean embedding. Replace any coordinate with |c_i| < ε by ±ε. Then fix c.
3. Loss = mean ‖φ(x) − c‖², with weight decay. Score = ‖φ(x) − c‖².
4. Collapse check: if every distance is about 0, the model has learned a trivial solution.
5. Cross-check your numbers against `pyod.models.deep_svdd.DeepSVDD`. PyOD expects flat vectors, so give it features or flattened signals.

#### MOMENT zero-shot (FR-8), in the 3.11 environment
- Load `MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small", model_kwargs={"task_name": "reconstruction"})` and call `.init()`. Check the current model card, because the API may change.
- Input is **univariate, 512 steps**. For each record and each lead, take windows at offsets 0 and 488. Input shape is `(batch, 1, 512)`.
- Per-step error = (input − reconstruction)². Combine the two windows over the overlap, then aggregate to a record score by mean (also try max).
- Save the scores to `.npy`/Parquet. The **main** environment reads them back for evaluation. The two environments only exchange files.
- Run it with `.venv-moment\Scripts\python.exe -m src.models.moment_zs`. Keep that module self-contained: it must not import anything from `src` that needs main-environment-only packages (scikit-learn, mlflow and so on), because those aren't installed in `.venv-moment`.
- Runtime: about 2,000 test records × 12 leads × 2 windows is about 48k forward passes. Batch them, and time a small sample first.

#### Final comparison
Run all four models once on fold 10 and freeze the results in MLflow with a "champion" tag. Build the per-superclass comparison chart.

---

### Phase 4: Trust layer (week 5, first half)

#### Conformal threshold (FR-9)
1. Collect the scores of fold-9 **strict normals**: s₁…sₙ.
2. Set α = 0.05 and k = ⌈(n+1)(1−α)⌉. The threshold τ is the k-th smallest score. If k > n, τ = ∞.
3. Flag a record if its score is greater than τ.
4. **Coverage check:** measure the false-alarm rate on fold-10 strict normals. It should be ≤ α, allowing for sampling error (about ±2√(α(1−α)/n_test)).
5. Report sensitivity at τ for each disease group.
- **Unit test:** with uniform random scores, the empirical false-alarm rate is about α over many trials.

#### Heatmaps (FR-10)
- For the AE, VAE and MOMENT, plot the 12 leads stacked with the squared error as a colour overlay. `imshow` behind the trace or `pcolormesh` both work.
- Choose 20 abnormal test cases spread across superclasses. For each, write down whether the high-error region matches where the condition should show: ST segment/T wave for STTC, QRS for CD, Q waves/ST for MI, QRS amplitude for HYP. Target: at least 12/20.

---

### Phase 5: Productization and closure (weeks 5–6)

- **Streamlit app (FR-12):** select a record and a model, then show the score, the alert based on τ, and the heatmap. Load **precomputed** scores, errors and τ from disk so the app is fast. Put the "not a medical device" disclaimer on screen.
- **One command (FR-13):** `.venv\Scripts\python.exe -m src.pipeline all` runs data → features → train → evaluate → calibrate. Each stage also runs on its own, e.g. `python -m src.pipeline train`. `python -m src.pipeline app` launches Streamlit. The MOMENT step runs separately in `.venv-moment` (see Phase 3), and `all` reads its saved scores.
- **README:** setup (the Phase 0 PowerShell steps), data download and reproduction steps. Then test them in a **fresh clone** in a new folder.
- **Write-up (4–6 pages):** problem, data/labels, the four methods plus conformal, results (overall, per group, calibration, heatmaps), limitations, future work.
- **Retrospective.**

---

## 3. Order of learning (if a topic is new to you)

Short version below. For the full path, with sources, exercises and self-check questions per topic, see **`docs/learning_path.md`**.

| When | Read or learn first |
|---|---|
| Phase 0–1 | WFDB format, PTB-XL paper (label structure), Butterworth filters/`sosfiltfilt`, neurokit2 delineation basics |
| Phase 1 | Isolation Forest idea, AUROC vs. AUPRC, bootstrap CIs |
| Phase 2 | Conv1d/ConvTranspose1d shape arithmetic, AE vs. VAE, reparameterization trick, KL warm-up |
| Phase 3 | Deep SVDD paper (Ruff 2018) sections 3–4, MOMENT paper/model card |
| Phase 4 | Angelopoulos & Bates, *Gentle Intro to Conformal Prediction*, sections 1–2 |

---

## 4. Weekly routine (from the plan)

- **Monday (15 min):** choose the requirement IDs for the week and write them at the top of the decision log.
- **Friday (30 min):** compare your work against the phase exit gate, log decisions and update risks.
- **Definition of done for every task:** code is in `src/` (not only in a notebook), the run is logged to MLflow, preprocessing changes are tested, the commit message names the FR ID, and decisions are logged.
- **Parking lot:** new ideas (diffusion, transformer AE and so on) go into the decision log and are looked at only at a passed gate.

---

## 5. Top risks to keep in mind

| Risk | What to do |
|---|---|
| Patient leakage between splits | Use the official `strat_fold` and an automated overlap test |
| Tuning or thresholds on the test fold | Use fold 10 only in Phases 3 and 4 |
| AE reconstructs abnormal ECGs too well | Use a tight latent, a denoising AE, and compare with SVDD |
| SVDD collapse | No biases (including BatchNorm affine), fixed c, PyOD cross-check |
| MOMENT environment clash | Separate venv and file-based exchange |
| Age confounding | Report AUROC by age band in the limitations |
| Scope creep | Parking lot |

---

## 6. Progress checklist

- [ ] Phase 0: repo, 2 pinned envs, data downloaded, one record plotted, MOMENT imports, pre-commit passes, MLflow smoke run
- [ ] Labels and strict-normal filter, with patient-overlap test
- [ ] Exploration summary
- [ ] Preprocessing, with unit tests
- [ ] Clinical features cached
- [ ] Isolation Forest, with evaluation module, logged in MLflow
- [ ] **Gate 1:** OBJ-2 target confirmed or revised
- [ ] Autoencoder (minimal, then tuned)
- [ ] VAE with KL warm-up
- [ ] Three-seed runs and AE vs. VAE table
- [ ] **Gate 2**
- [ ] Deep SVDD, with PyOD cross-check
- [ ] MOMENT zero-shot scores
- [ ] Frozen four-model comparison on fold 10
- [ ] **Gate 3**
- [ ] Conformal τ and coverage report
- [ ] Heatmap gallery and 20-case review
- [ ] **Gate 4**
- [ ] Streamlit app with disclaimer
- [ ] One-command pipeline
- [ ] README, verified in a fresh clone
- [ ] Write-up and retrospective
