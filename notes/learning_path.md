# Learning path (lean scope)

What to learn, in the order the project needs it. Each topic says **why it matters here**, **what to read or do**, and gives **self-check questions**. If you can answer a self-check without looking anything up, skip that topic.

Learn each part just before its phase in `IMPLEMENTATION_GUIDE.md`. Revised 2026-12-03 for the portfolio goal (medical data analyst / scientist roles).

| Phase | Learn first | Time |
|---|---|---|
| 0 Setup | **Part A: tools** ✅ done → [textbook/part_a_tools.md](textbook/part_a_tools.md) | — |
| 1 Cohort and EDA | Parts B and C (C1–C2) | ~9 h |
| 2 Interpretable baseline | Parts C3 and D | ~5 h |
| 3 Autoencoder | Part E | ~8 h |
| 4 Clinical evaluation | Part F | ~5 h |
| 5 Communicate | Parts G and H | ~4 h |

**Also in these notes:** the [glossary](textbook/glossary.md) defines every term used in the project, and [interview/](interview/README.md) has questions and answers for each phase.

---

## Where to study (links)
All free unless marked 📕 (book).

| Part | Topic | Where |
|---|---|---|
| B1 | ECG basics | LITFL ECG Library: https://litfl.com/ecg-library/ (start with "ECG basics"), ECG Waves free textbook: https://ecgwaves.com/, Khan Academy (search "EKG basics"), 📕 *The ECG Made Easy* (Hampton), chapters 1–3 |
| B2 | PTB-XL | Paper: https://www.nature.com/articles/s41597-020-0495-6, dataset page: https://physionet.org/content/ptb-xl/1.0.3/ |
| B2 | WFDB | https://wfdb.readthedocs.io/ |
| B3 | Table 1 | `tableone`: https://github.com/tompollard/tableone (README + example notebook) |
| B3 | Reporting / cohort diagrams | TRIPOD+AI: https://www.tripod-statement.org/, STROBE (observational studies): https://www.strobe-statement.org/ |
| B4 | pandas / NumPy | https://pandas.pydata.org/docs/user_guide/10min.html, https://numpy.org/doc/stable/user/absolute_beginners.html |
| C1 | Signal processing | *Think DSP*: https://greenteapress.com/wp/think-dsp/, SciPy signal tutorial: https://docs.scipy.org/doc/scipy/tutorial/signal.html |
| C3 | neurokit2 | https://neuropsychology.github.io/NeuroKit/ (ECG examples) |
| D | Anomaly detection overview | Pang et al. review: https://arxiv.org/abs/2007.02500 |
| D | Isolation Forest, metrics | scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html ("Novelty and Outlier Detection", "Model evaluation") |
| D | PR vs. ROC | Saito & Rehmsmeier: https://doi.org/10.1371/journal.pone.0118432 |
| E | PyTorch | "Learn the Basics": https://pytorch.org/tutorials/beginner/basics/intro.html |
| E | Deep learning | *Dive into Deep Learning*: https://d2l.ai/, *Deep Learning* book (ch. 14 autoencoders): https://www.deeplearningbook.org/ |
| E | Conv arithmetic | https://arxiv.org/abs/1603.07285 |
| F | Conformal prediction | Angelopoulos & Bates: https://arxiv.org/abs/2107.07511 |
| G | Streamlit | https://docs.streamlit.io/ ("Get started") |
| H | Model cards | Mitchell et al.: https://arxiv.org/abs/1810.03993 |

**Optional courses** (good for medical data roles): *AI for Medicine* (DeepLearning.AI, Coursera), covering diagnosis, evaluation and interpretation; *Clinical Data Science* specialization (University of Colorado, Coursera), covering clinical data, cohorts and EHR basics. You can audit Coursera courses for free.

---

## Part A. Tools ✅
Done. The textbook chapter covers Git, uv, PowerShell, pytest/ruff, pre-commit and MLflow. The project now uses only Git, uv, pytest and ruff. The pre-commit and MLflow sections stay as general knowledge.

---

## Part B. ECG, the dataset and cohorts (Phase 1, ~6.5 h)

### B1. ECG basics (2–3 h), the most important domain topic
- **Why:** you need it to sanity-check plots, choose features, judge heatmaps, and talk credibly about the project.
- **Learn:**
  - The 12 leads: limb leads I, II, III, aVR, aVL, aVF; chest leads V1–V6; roughly which part of the heart each one sees.
  - The P wave, QRS complex and T wave; the PR interval, QRS duration, QT interval and ST segment; typical normal ranges.
  - Heart rate from RR intervals, and what HRV (SDNN, RMSSD) measures.
  - What the abnormal classes look like: MI (Q waves, ST elevation), STTC (ST/T changes), CD (wide QRS, bundle branch blocks), HYP (large QRS amplitudes).
  - The difference between a 12-lead diagnostic ECG and a 1–3-lead bedside monitor strip.
- **Read:** the LITFL ECG Library (litfl.com), "ECG basics" pages, or *The ECG Made Easy* by John Hampton, chapters 1–3.
- **Self-check:** At 100 Hz, how many samples is a normal QRS? Which abnormality shows mainly in the ST segment? Why can't a 12-lead model score a lead-II monitor strip?

### B2. PTB-XL and WFDB (1.5 h)
- **Why:** label parsing is the foundation. A mistake here silently ruins every result.
- **Learn:**
  - Wagner et al. (2020), *PTB-XL, a large publicly available electrocardiography dataset* (Scientific Data): SCP statements, likelihoods, superclasses and `strat_fold`.
  - The WFDB Python docs: `rdsamp`, and the `.hea`/`.dat` format.
  - Open both CSVs in pandas and read 20 rows of each.
- **Optional:** Strodthoff et al. (2021), *Deep learning for ECG analysis: benchmarks and insights from PTB-XL* (IEEE JBHI).
- **Self-check:** Why is `scp_codes` a string? What separates diagnostic statements from form and rhythm statements? Why do the official folds prevent patient leakage?

### B3. Cohorts and "Table 1" (1.5 h) ⭐ core analyst skill
- **Why:** every clinical study starts by defining who's in the analysis and describing them. Recruiters for medical roles look for this.
- **Learn:**
  - Inclusion and exclusion criteria, and cohort (flow) diagrams.
  - "Table 1": baseline characteristics by group, with median (IQR) for skewed variables and n (%) for categories.
  - The `tableone` Python package (Pollard et al., 2018, JAMIA Open) for building it.
  - Skim the TRIPOD+AI reporting guideline (Collins et al., BMJ 2024), the checklist for reporting clinical prediction models. You'll reuse its headings in the README.
- **Self-check:** Why report median (IQR) instead of mean (SD) for age in some cohorts? What belongs in a cohort diagram?

### B4. pandas and NumPy refresher (1 h, if rusty)
- `apply`, boolean masks, `groupby`, `value_counts`, `crosstab`, Parquet; array shapes and axes, `transpose`, float32, `.npy`, broadcasting.
- **Self-check:** for an array of shape `(N, 1000, 12)`, which axes do you average over to get one mean per lead?

---

## Part C. Signal processing (C1–C2 Phase 1, C3 Phase 2; ~3 h)

### C1. Sampling, frequency and filtering
- **Why:** filter mistakes distort the ST segment, which is exactly where STTC shows up.
- **Learn:**
  - Sampling rate and the Nyquist frequency (100 Hz gives at most 50 Hz).
  - The frequency spectrum, at an intuitive level.
  - High-pass filtering removes baseline wander; low-pass removes muscle noise.
  - Butterworth filters and `output="sos"`; zero-phase filtering with `sosfiltfilt`.
  - **Resampling** with `resample_poly`, which uploaded files from other devices will need.
- **Read:** SciPy docs for `butter`, `sosfiltfilt`, `sosfreqz` and `resample_poly`; Allen Downey's *Think DSP* (free), chapters 1–3 and the filtering chapter.
- **Do:** filter a synthetic signal (a 1 Hz "beat" + a 0.1 Hz drift + noise). Plot it before and after, and plot the frequency response. Resample a 500 Hz signal to 100 Hz and overlay the two.
- **Self-check:** Why is a causal filter (`sosfilt`) bad for interval measurement? What goes wrong if you resample a 500 Hz signal by just keeping every 5th sample?

### C2. Normalization and leakage
- **Self-check:** Why compute the mean and std after filtering, and only on train normals? What breaks in the app if those stats aren't saved?

### C3. neurokit2 delineation (1 h)
- **Learn:** the neurokit2 ECG examples: `ecg_clean`, `ecg_peaks`, `ecg_delineate`, `hrv_time`.
- **Self-check:** Why does delineation fail more on 10 s, 100 Hz signals? How do you handle a failed record?

---

## Part D. Anomaly detection and evaluation (Phase 2, ~4 h)

### D1. Framing (45 min)
- **Learn:** novelty detection (training on normals only) vs. outlier detection. Pang et al. (2021), *Deep Learning for Anomaly Detection: A Review* (ACM Computing Surveys), sections 1–2.
- **Self-check:** Why train only on strict normals here?

### D2. Isolation Forest (45 min)
- **Learn:** Liu, Ting & Zhou (2008), *Isolation Forest* (ICDM), sections 1–4, and the scikit-learn user guide.
- **Self-check:** Why are anomalies isolated in fewer splits? Why negate `score_samples`?

### D3. Metrics (1.5 h)
- **Learn:** ROC and AUROC, precision-recall and AUPRC (Saito & Rehmsmeier, 2015, PLOS ONE), and sensitivity and false-alarm rate at a threshold; scikit-learn's `roc_auc_score` and `average_precision_score`.
- **Self-check:** What does AUROC = 0.5 mean? Why does AUPRC depend on class balance?

### D4. Bootstrap CIs (1 h)
- **Learn:** the percentile bootstrap (Efron & Tibshirani, *An Introduction to the Bootstrap*, chapters 1–2, or a good tutorial).
- **Do:** bootstrap the mean of 100 random numbers and compare it with the textbook standard error.
- **Self-check:** If two models' CIs overlap heavily, what can you conclude?

---

## Part E. Deep learning (Phase 3, ~8 h)

### E1. PyTorch fundamentals (3 h; skip if you've trained a model before)
- **Learn:** PyTorch's "Learn the Basics" tutorials: tensors, `Dataset`/`DataLoader`, `nn.Module`, autograd, optimizers, the training loop, `state_dict`, `eval()`/`no_grad()`, seeding.
- **Self-check:** Why call `model.eval()` before validation when the model has BatchNorm?

### E2. Conv1d shape arithmetic (1.5 h)
- **Learn:** the output-length formulas in the `nn.Conv1d` and `nn.ConvTranspose1d` docs; Dumoulin & Visin (2016), *A guide to convolution arithmetic for deep learning*.
- **Do:** compute 1000 → 500 → 250 → 125 by hand, check it with a dummy tensor, and find the `output_padding` that gets the decoder back to 1000.
- **Self-check:** Why does PyTorch want `(N, 12, 1000)`?

### E3. Autoencoders (1.5 h)
- **Learn:** Goodfellow, Bengio & Courville, *Deep Learning*, chapter 14 (free online): undercomplete and denoising autoencoders.
- **Self-check:** Why does a large latent hurt anomaly detection? How does input noise help?

### E4. Training hygiene (1 h)
- Early stopping, three seeds with mean ± std, tuning only on fold 9, and measuring time and memory.
- CPU/GPU portability: `device` selection, `.to(device)`, `torch.load(..., map_location="cpu")`.
- **Self-check:** Why can't you pick the latent size from test AUROC? Why load weights with `map_location="cpu"` on the laptop?

---

## Part F. Clinical evaluation (Phase 4, ~5 h)

F2 (heatmaps) is also needed in Phase 3.

### F1. Conformal prediction (2 h)
- **Learn:** Angelopoulos & Bates (2021), *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* (arXiv), sections 1–2.
- **Do:** simulate 500 calibration and 5000 test values from one distribution, set τ, measure the false-alarm rate, and repeat 1000 times.
- **Self-check:** Why `(n + 1)`? Which assumption (exchangeability) could break in a real hospital? Why is there no guarantee about sensitivity?

### F2. Error heatmaps (1 h)
- **Learn:** matplotlib `imshow` (`extent`, `aspect="auto"`), colormaps, colorbars, and stacked subplots with `sharex`.
- **Self-check:** How do you keep colours comparable across records?

### F3. Subgroups, confounding and operating points (2 h) ⭐ core analyst skill
- **Why:** a model that "detects abnormality" may partly detect *age*. Showing that you checked is what separates analysis from model-fitting.
- **Learn:**
  - Confounding: what it is, with age as the classic example. Stratification and matching as simple checks.
  - Subgroup performance: AUROC by age band and sex, with CIs, and why small subgroups give wide intervals.
  - Sensitivity, specificity, PPV and NPV at a fixed threshold, and why PPV depends on prevalence.
  - Optional: Obermeyer et al. (2019), *Dissecting racial bias in an algorithm used to manage the health of populations* (Science), a famous example of what subgroup analysis can reveal.
- **Self-check:** If AUROC drops sharply when cases and controls are age-matched, what does that say about the model? Why might PPV in a screening clinic be much lower than in PTB-XL?

---

## Part G. Communicating results (Phase 5, ~2.5 h)

### G1. Notebooks as reports (1 h)
- **Learn:** structuring a notebook as a story: question → data → method → result → interpretation. Markdown between cells, figures with titles, axis labels and units, and "Restart & Run All" before saving.
- **Self-check:** Could someone who skips all the code cells still follow the argument?

### G2. Figures and tables (45 min)
- **Learn:** one message per figure; label everything; ROC curves with the diagonal reference; tables with CIs in the form "0.87 (0.85–0.89)".
- **Self-check:** What's the one message of your cohort diagram? Of your heatmap?

### G3. A small Streamlit demo (45 min)
- **Learn:** Streamlit "Get started", `selectbox`, `file_uploader`, `st.pyplot`, `st.cache_resource`.
- **Self-check:** Why must the app use the same `preprocess.py` and saved stats as training?

---

## Part H. Responsible medical ML (Phase 5, ~1.5 h)

### H1. Medical ML responsibly
- **Learn:**
  - What "software as a medical device" means in principle, and why a research demo must not be used for patient care.
  - Basic data privacy: no identifiable patient data in a public demo.
  - Mitchell et al. (2019), *Model Cards for Model Reporting*: use it to structure the README's limitations section.
- **Self-check:** What three limitations of this project should a clinician hear first?

---

## Optional extensions
Only learn these if you take on the matching extension: VAE (Doersch, 2016, *Tutorial on VAEs*), Deep SVDD (Ruff et al., 2018, *Deep One-Class Classification*), MOMENT (Goswami et al., 2024), single-lead ECG analysis, and Docker / GitHub Actions basics.
