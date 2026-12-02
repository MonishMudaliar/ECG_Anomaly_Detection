# Learning path

What to learn for this project, in the order you need it. Each topic lists **why it matters here**, **what to read or do**, and **self-check questions**. If you can answer the self-check without looking anything up, skip the topic.

Time estimates assume you already write basic Python. Total is roughly 25–35 hours spread over the 6 weeks, front-loaded in week 1. Learn a topic just before the phase that needs it; don't try to learn everything up front.

---

## How to use this with the implementation guide

| Phase | Learn first (this file) | Then build (`IMPLEMENTATION_GUIDE.md`) |
|---|---|---|
| 0 Setup | Part A (tools) | Phase 0, Steps 0–8 |
| 1 Data + baseline | Parts B, C, D | Phase 1, Steps 1–6 |
| 2 AE / VAE | Part E | Phase 2 |
| 3 SVDD / MOMENT | Part F | Phase 3 |
| 4 Trust layer | Part G | Phase 4 |
| 5 Product | Part H | Phase 5 |

---

## Part A. Tools and engineering (Phase 0, ~4 h)

📘 **Textbook chapter: [textbook/part_a_tools.md](textbook/part_a_tools.md)**, with explanations, examples, exercises and answers. The outline below is its summary. Do guide Step 0 (install uv) first, because the exercises need it.

### A1. Git basics (1 h)
- **Why:** every task's "definition of done" includes a commit that names its FR ID.
- **Learn:** `init`, `status`, `add`, `commit`, `log`, `diff`, `.gitignore`, branches. *Pro Git* (free online at git-scm.com/book), chapters 1–3.
- **Self-check:** Why must `data/` be in `.gitignore` before your first `git add .`? How do you undo a staged file?

### A2. Virtual environments and uv (45 min)
- **Why:** you run two Pythons (3.12 main, 3.11 MOMENT). Mixing them up is the most common setup bug.
- **Learn:** uv docs (docs.astral.sh/uv): "Python versions", "pip interface" (`uv venv`, `uv pip compile`, `uv pip sync`).
- **Self-check:** What's the difference between `main.in` and `main.txt`? Which file do you edit to add a package? How do you know which Python a command ran under? (`python -c "import sys; print(sys.executable)"`)

### A3. PowerShell survival (30 min)
- **Why:** all commands in the guide are PowerShell.
- **Learn:** the Windows cheat sheet at the top of guide section 2; `cd`, `ls`, `mkdir`, `Remove-Item`, `Test-Path`, quoting paths with spaces.
- **Self-check:** Why does `curl` behave oddly in PowerShell, and what do you type instead?

### A4. pytest, ruff, pre-commit (1 h)
- **Why:** NFR-5 requires tests on preprocessing and linting on every commit.
- **Learn:** pytest docs "Get started" (writing `test_*` functions, `assert`, `pytest.approx`, fixtures, `tmp_path`); ruff docs "Tutorial"; pre-commit.com "Quick start".
- **Self-check:** Why does pytest exit with code 5 on an empty `tests/` folder? What does `pytest.approx` solve when comparing floats?

### A5. MLflow tracking (45 min)
- **Why:** NFR-3: every run logged with parameters, metrics and artifacts; the final comparison is "frozen" in MLflow.
- **Learn:** MLflow docs, "Tracking" quickstart: `set_tracking_uri`, `set_experiment`, `start_run` (as a context manager), `log_param(s)`, `log_metric(s)`, `log_artifact`, `set_tag`.
- **Self-check:** What's the difference between a param, a metric and a tag? How would you find all runs of the VAE with latent size 32?

---

## Part B. ECG and the dataset (Phase 1, ~5 h)

### B1. ECG basics (2–3 h) — the most important domain topic
- **Why:** you need it to sanity-check plots, choose features (FR-4), and judge heatmaps (OBJ-4).
- **Learn:**
  - The 12 leads: limb leads I, II, III, aVR, aVL, aVF and chest leads V1–V6, and roughly which part of the heart each one "looks at".
  - The waves: P wave, QRS complex, T wave; the PR interval, QRS duration, QT interval, ST segment; typical normal ranges.
  - Heart rate from RR intervals; what HRV (SDNN, RMSSD) measures.
  - What the four abnormal superclasses look like:
    - MI: Q waves, ST elevation
    - STTC: ST/T changes
    - CD (conduction disturbance): wide QRS, bundle branch blocks
    - HYP (hypertrophy): large QRS amplitudes
- **Read:** the *LITFL ECG Library* (litfl.com, "ECG basics" pages); *The ECG Made Easy* by John Hampton (chapters 1–3) if you prefer a book.
- **Self-check:** At 100 Hz, how many samples is a normal QRS (~80–100 ms)? (About 8–10, which tells you how coarse 100 Hz is.) Which abnormality should show up mainly in the ST segment?

### B2. PTB-XL and WFDB (1.5 h)
- **Why:** label parsing is the foundation; a mistake here silently ruins every result.
- **Learn:**
  - Wagner et al. (2020), *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data. Read the sections on SCP statements, likelihoods, superclasses and `strat_fold`.
  - WFDB Python docs (wfdb.readthedocs.io): `rdsamp`, `rdrecord`, the `.hea`/`.dat` format.
  - Open `ptbxl_database.csv` and `scp_statements.csv` in pandas and look at 20 rows of each.
- **Optional context:** Strodthoff et al. (2021), *Deep learning for ECG analysis: benchmarks and insights from PTB-XL* (IEEE JBHI). It shows what supervised models reach on this data.
- **Self-check:** Why is `scp_codes` a string and not a dict? What's the difference between diagnostic, form and rhythm statements? Why do the official folds prevent patient leakage?

### B3. pandas and NumPy for this project (1 h, if rusty)
- **Learn:** `apply`, boolean masks, `groupby`, `value_counts`, `crosstab`, Parquet I/O; NumPy shapes and axes, `transpose`, `float32` vs. `float64`, `.npy` save/load, broadcasting for per-lead stats.
- **Self-check:** For an array of shape `(N, 1000, 12)`, which axis do you average over to get one mean per lead? (`axis=(0, 1)`)

---

## Part C. Signal processing (Phase 1, ~3 h)

### C1. Sampling, frequency and filtering
- **Why:** FR-3 is a band-pass filter; filter mistakes distort the ST segment, which is exactly where STTC shows up.
- **Learn:**
  - Sampling rate and the Nyquist frequency (100 Hz → 50 Hz max), and why powerline noise at 50/60 Hz is mostly gone at this rate.
  - What a frequency spectrum is (FFT, no maths beyond intuition).
  - High-pass removes baseline wander (< 0.5 Hz); low-pass removes muscle noise (> 40 Hz).
  - Butterworth filters, the order, and why to use `output="sos"` (numerical stability).
  - Zero-phase filtering (`sosfiltfilt`): forward plus backward, so wave timing doesn't shift.
- **Read:** SciPy docs for `scipy.signal.butter`, `sosfiltfilt` and `sosfreqz`; Allen Downey's *Think DSP* (free), chapters 1–3 and the filtering chapter.
- **Do:** filter a synthetic signal (a 1 Hz "heartbeat" sine + a 0.1 Hz drift + noise), then plot it before and after, and plot the frequency response.
- **Self-check:** Why would a causal filter (`sosfilt`) be a bad choice for interval measurements? What happens if you set the high cut above 50 Hz at `fs=100`?

### C2. Normalization and data leakage
- **Why:** computing stats on all data leaks test information (NFR-4).
- **Self-check:** Why compute mean/std *after* filtering, and only on train normals? What breaks in the app if you don't save the stats?

### C3. neurokit2 delineation (1 h)
- **Learn:** neurokit2 docs, the "ECG" examples: `ecg_clean`, `ecg_peaks`, `ecg_delineate`, `hrv_time`. Makowski et al. (2021), *NeuroKit2* (Behavior Research Methods) for background.
- **Self-check:** Why does delineation fail more often on 10-second, 100 Hz signals? How do you handle a record where it fails? (Train-median imputation plus a missing-indicator column.)

---

## Part D. Classical anomaly detection and evaluation (Phase 1, ~4 h)

### D1. Anomaly detection framing (45 min)
- **Learn:** one-class or "novelty" detection (train on normals only) vs. outlier detection (contaminated training data). Pang et al. (2021), *Deep Learning for Anomaly Detection: A Review* (ACM Computing Surveys), sections 1–2.
- **Self-check:** Why is training only on strict normals better than training on all records here?

### D2. Isolation Forest (45 min)
- **Learn:** Liu, Ting & Zhou (2008), *Isolation Forest* (ICDM), sections 1–4; scikit-learn's IsolationForest user guide.
- **Self-check:** Why are anomalies isolated in fewer splits? Why negate `score_samples`? Why leave `contamination="auto"` when conformal sets the threshold?

### D3. Evaluation metrics (1.5 h) — used by every model
- **Learn:**
  - ROC curve and AUROC (a ranking metric, threshold-free).
  - The precision-recall curve and AUPRC. Read Saito & Rehmsmeier (2015), *The Precision-Recall Plot Is More Informative than the ROC Plot…* (PLOS ONE).
  - Sensitivity and false-alarm rate at a fixed threshold.
  - scikit-learn's `roc_auc_score` and `average_precision_score`.
- **Self-check:** What does AUROC = 0.5 mean? Why does AUPRC depend on class balance while AUROC doesn't?

### D4. Bootstrap confidence intervals (1 h)
- **Learn:** resample the test set with replacement, recompute the metric 1000 times, and take the 2.5th and 97.5th percentiles. Efron & Tibshirani, *An Introduction to the Bootstrap*, chapters 1–2 (or any good blog explanation of the percentile bootstrap).
- **Do:** bootstrap the mean of 100 random numbers and compare with the textbook standard error.
- **Self-check:** If two models' 95% CIs overlap heavily, what can you conclude? Why should a label-shuffle give AUROC ≈ 0.5?

---

## Part E. Deep learning for reconstruction (Phase 2, ~8 h)

### E1. PyTorch fundamentals (3 h, skip if you have trained a model before)
- **Learn:** the PyTorch official "Learn the Basics" tutorial series: tensors, `Dataset`/`DataLoader`, `nn.Module`, autograd, optimizers, the training loop, saving and loading `state_dict`, `model.eval()` and `torch.no_grad()`, seeding.
- **Self-check:** Why call `model.eval()` before validation when the model has BatchNorm? What does `optimizer.zero_grad()` prevent?

### E2. 1-D convolutions and shape arithmetic (1.5 h)
- **Learn:** `nn.Conv1d` / `nn.ConvTranspose1d` docs (the output-length formulas); Dumoulin & Visin (2016), *A guide to convolution arithmetic for deep learning* (the stride, padding and transposed sections).
- **Do:** by hand, compute 1000 → 500 → 250 → 125 for kernel 7, stride 2, padding 3, then check it with a dummy tensor. Find the `output_padding` that brings the decoder back to exactly 1000.
- **Self-check:** Why does PyTorch want `(N, 12, 1000)` and not `(N, 1000, 12)`?

### E3. Autoencoders (1.5 h)
- **Learn:** Goodfellow, Bengio & Courville, *Deep Learning*, chapter 14 (free online), especially undercomplete and denoising autoencoders.
- **Self-check:** Why does a too-large latent space hurt anomaly detection? How does adding input noise help?

### E4. Variational autoencoders (2 h)
- **Learn:** Doersch (2016), *Tutorial on Variational Autoencoders* (arXiv), sections 1–2; optionally Kingma & Welling (2013), *Auto-Encoding Variational Bayes*. On KL warm-up/annealing: Bowman et al. (2016), *Generating Sentences from a Continuous Space*, section 3.1.
- **Self-check:** Why is the reparameterization trick needed for backprop? What is "posterior collapse", and how does warm-up help? What's the ELBO, in one sentence?

### E5. Training hygiene (30 min)
- **Learn:** early stopping, three seeds and reporting mean ± spread, tuning only on fold 9, timing and memory measurement (`time.perf_counter`, Task Manager or `psutil`).
- **Self-check:** Why can't you pick the latent size by looking at test AUROC?

---

## Part F. One-class and foundation models (Phase 3, ~4 h)

### F1. Deep SVDD (2 h)
- **Learn:** Ruff et al. (2018), *Deep One-Class Classification* (ICML), sections 3–4, especially the proposition on why bias terms allow a trivial solution. PyOD docs for `DeepSVDD`.
- **Self-check:** Why must c be fixed and not learned? Why does BatchNorm's affine shift count as a bias? How do you detect collapse?

### F2. MOMENT and time-series foundation models (2 h)
- **Learn:** Goswami et al. (2024), *MOMENT: A Family of Open Time-series Foundation Models* (ICML): the abstract, the method (patching and masked reconstruction) and the anomaly-detection section. Also the `AutonLab/MOMENT-1-small` model card on Hugging Face and the momentfm GitHub README (the API may have changed since the plan was written).
- **Self-check:** Why does MOMENT take univariate 512-step windows, and how do you cover 1000 steps? What does "zero-shot" mean here, and why is it a fair but hard comparison?

---

## Part G. Trust layer (Phase 4, ~3 h)

### G1. Conformal prediction (2 h)
- **Why:** OBJ-3 is a statistical guarantee, so you must understand where it comes from to explain it in the write-up.
- **Learn:** Angelopoulos & Bates (2021), *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* (arXiv), sections 1–2 and the part on conformal outlier detection or the split-conformal quantile.
- **Do:** simulate it. Draw 500 calibration and 5000 test values from the same distribution, set τ with the k formula, and measure the false-alarm rate. Repeat 1000 times.
- **Self-check:** Why `(n + 1)` and not `n`? What assumption (exchangeability) could break between fold 9 and fold 10, or in a real hospital? Why isn't the guarantee about sensitivity?

### G2. Visualizing errors on ECGs (1 h)
- **Learn:** matplotlib `imshow` with `extent` and `aspect="auto"`, `pcolormesh`, colormaps and colorbars, and stacked subplots with `sharex=True`.
- **Self-check:** How do you make the colour scale comparable across records (a fixed `vmin`/`vmax`)?

---

## Part H. Product and write-up (Phase 5, ~3 h)

### H1. Streamlit (1.5 h)
- **Learn:** Streamlit docs, "Get started" plus "Caching" (`st.cache_data`), and widgets (`selectbox`, `slider`), `st.pyplot` or `st.plotly_chart`.
- **Self-check:** Why load precomputed scores instead of running models in the app?

### H2. Reproducibility and writing (1.5 h)
- **Learn:** how to write a README someone else can follow; test it in a fresh clone. For the write-up, follow plan section 12.1 and look at the structure of the Strodthoff et al. paper.
- **Self-check:** Could a stranger reproduce your fold-10 numbers using only the README?

---

## Optional depth (only after a passed gate; see the parking lot)
- Chandola, Banerjee & Kumar (2009), *Anomaly Detection: A Survey*, for broad background.
- Transformer autoencoders and diffusion models for time series.
- Age-confounding analysis: stratify AUROC by age band (needed in the limitations section anyway).

---

## What to do right now (Phase 0 checklist)

The skeleton is already in place: the folders, `.gitignore`, `pyproject.toml`, `.pre-commit-config.yaml`, `requirements/*.in`, `configs/*.yaml`, `docs/requirements.md`, `docs/decision_log.md`, `README.md`, and docstring-only module and test files. A git repo is initialised, with no commits yet. What's left for you:

1. **Learn:** Part A (about 4 h).
2. **Guide Step 0:** install uv and Pythons 3.12 and 3.11.
3. **Guide Step 3:** run the compile and sync commands for both environments. The `.in` files are already written.
4. **Guide Step 4:** download and extract PTB-XL, then run the checks.
5. **Guide Step 5:** MLflow smoke run.
6. **Guide Step 6:** `pre-commit autoupdate`, then `pre-commit install`, then `pre-commit run --all-files`.
7. **Guide Step 8:** write `src/data/load.py`, the `data` subcommand in `src/pipeline.py`, and `tests/test_load.py`, then uncomment the pytest hook.
8. **First commit:** `git add .` then `git commit -m "chore: phase 0 setup"`.
9. **Start learning Part B1 (ECG basics)** before Phase 1.
