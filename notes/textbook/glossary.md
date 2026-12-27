# Glossary: every term in the project

Each entry gives the textbook meaning, then **Here:** how this project uses it. For interview questions, go to [../interview/](../interview/README.md).

| Section | Topics |
|---|---|
| [1](#1-the-heart-and-the-ecg) | The heart and the ECG |
| [2](#2-diagnoses-and-labels) | Diagnoses and labels |
| [3](#3-dataset-and-cohort) | Dataset and cohort |
| [4](#4-signal-processing) | Signal processing |
| [5](#5-features) | Features |
| [6](#6-machine-learning-basics) | Machine learning basics |
| [7](#7-isolation-forest) | Isolation Forest |
| [8](#8-neural-networks-and-the-autoencoder) | Neural networks and the autoencoder |
| [9](#9-evaluation-metrics) | Evaluation metrics |
| [10](#10-statistics) | Statistics |
| [11](#11-conformal-prediction-and-thresholds) | Conformal prediction and thresholds |
| [12](#12-fairness-explanation-and-responsible-use) | Fairness, explanation and responsible use |
| [13](#13-tools-and-files) | Tools and files |
| [14](#14-models-considered-but-not-built) | Models considered but not built |

---

## 1. The heart and the ECG

**Electrocardiogram (ECG, EKG).** A recording of the heart's electrical activity from electrodes on the skin: voltage (mV) against time.

**Depolarization / repolarization.** Depolarization is the electrical activation that makes heart muscle contract. Repolarization is the recovery before the next beat.

**Conduction system.** The path of the signal: SA node (natural pacemaker) → atria → AV node (short delay) → bundle of His → left and right bundle branches → Purkinje fibres → ventricles.

**Lead.** One "view" of the heart's electrical activity, computed from a set of electrodes. A standard ECG has 12 leads from 10 electrodes.

| Leads | View |
|---|---|
| I, aVL, V5, V6 | Lateral (left side) |
| II, III, aVF | Inferior (underside) |
| V1, V2 | Septal, and close to the right ventricle |
| V3, V4 | Anterior (front) |
| aVR | From the right shoulder; normally upside down |

The limb leads are not independent: III = II − I, and aVR, aVL and aVF are also computed from I and II. So 12 leads carry 8 independent signals.

**P wave.** Depolarization of the atria. Small and rounded, before the QRS.

**QRS complex.** Depolarization of the ventricles. The tall, sharp part. Q is the first downward wave, R the first upward wave, S the downward wave after R.

**T wave.** Repolarization of the ventricles.

**ST segment.** The flat part between the end of the QRS and the start of the T wave. Elevation or depression can mean injury or ischaemia.

**Intervals and normal adult ranges**

| Name | From → to | Normal | What a long one suggests |
|---|---|---|---|
| RR | R peak → next R peak | 600–1000 ms | Slow heart rate |
| PR | Start of P → start of QRS | 120–200 ms | AV block |
| QRS duration | Start → end of QRS | about 70–110 ms (120 or more is wide) | Bundle branch block |
| QT | Start of QRS → end of T | Depends on heart rate | Risk of dangerous arrhythmia |
| QTc | QT corrected for rate | up to about 450 ms (men), 460 ms (women) | As QT |

**Bazett's formula.** QTc = QT / √(RR in seconds). It over-corrects at fast rates and under-corrects at slow ones.

**Sinus rhythm.** The normal rhythm, started by the SA node. **Bradycardia**: under 60 bpm. **Tachycardia**: over 100 bpm.

**Arrhythmia.** Any abnormal rhythm. **Ectopic (extra) beat**: a beat that starts outside the SA node, such as a PVC (ventricles) or PAC (atria). **Bigeminy**: every second beat is ectopic. **Atrial fibrillation (AF)**: chaotic atrial activity, no P waves, irregular RR intervals.

**Baseline wander.** Slow drift of the signal from breathing, movement or poor contact, mostly below 0.5 Hz.

**Muscle noise (EMG) and mains hum.** Fast noise from muscles, and 50 or 60 Hz interference from the power supply.

---

## 2. Diagnoses and labels

**SCP-ECG statements.** Standard codes for ECG findings (Standard Communications Protocol for computer-assisted electrocardiography). PTB-XL uses 71 of them, of three kinds: **diagnostic** (a condition, such as IMI), **form** (a shape, such as Q waves) and **rhythm** (such as AFIB).
**Here:** only diagnostic codes decide the class.

**Likelihood.** A number from 0 to 100 attached to each code, for how sure the report was. **Here:** 0 means "not stated", so the code still counts.

**Superclass.** One of five groups of diagnostic codes.

| Class | Meaning | What it looks like |
|---|---|---|
| **NORM** | Normal ECG | Ordinary P, QRS and T, normal intervals |
| **MI** | Myocardial infarction: heart muscle damaged by blocked blood flow | Q waves, ST elevation, inverted T waves, in the leads facing the damage |
| **STTC** | ST/T changes, including ischaemia | ST depression, flat or inverted T waves |
| **CD** | Conduction disturbance: the signal is delayed or blocked | Wide QRS, long PR, shifted axis |
| **HYP** | Hypertrophy: thickened or enlarged chambers | Tall R waves in V5–V6, deep S waves in V1–V2 |

**Specific diagnoses you will meet in the results**
- **LBBB / RBBB (left / right bundle branch block):** one ventricle is activated late, so the QRS is wide. "Complete" means 120 ms or more; "incomplete" is narrower.
- **LAFB (left anterior fascicular block):** part of the left bundle is blocked. The axis shifts left, but the QRS stays fairly narrow.
- **First-degree AV block:** PR longer than 200 ms.
- **LVH (left ventricular hypertrophy):** a thickened left ventricle, giving large voltages.
- **Inferior / anterior / anteroseptal / lateral MI:** the location of the infarct, seen in the leads facing it.
- **Ischaemia:** too little blood supply, without permanent damage yet.
- **Non-diagnostic T abnormalities:** T waves that look unusual without pointing to one condition.

**Strict normal.** **Here:** NORM is the only diagnostic class. The only records used to fit the models.

**Abnormal.** **Here:** at least one of MI, STTC, CD, HYP, and no NORM.

**Mixed (NORM + another class).** 445 records with both. Never used for fitting; reported separately.

**Label noise.** Errors or disagreement in the labels. Here they come from ECG reports, and about 26% of the records are marked as not validated by a human.

---

## 3. Dataset and cohort

**PTB-XL.** A public set of 21,799 ten-second 12-lead ECGs from 18,869 patients, recorded with Schiller devices. This copy runs from 1984 to 2001. Available at 100 and 500 Hz.

**WFDB.** The file format of PhysioNet: `.hea` is a text header and `.dat` holds the numbers. The Python package `wfdb` reads them.

**Cohort.** The defined group of people or records in a study.

**Inclusion / exclusion criteria.** Rules for who is in or out. **Here:** excluded are 411 records without a diagnostic class and 3 with an unusable lead, leaving 21,385.

**Cohort flow diagram.** A figure with the count at each step, as reporting guidelines ask (STROBE for observational studies, TRIPOD+AI for prediction models).

**Table 1.** The first table of a clinical paper: baseline characteristics of each group.

**Median and IQR.** The middle value, and the range from the 25th to the 75th percentile. Preferred over mean and SD for skewed data. **Here:** also because ages above 89 are masked, which would distort a mean.

**De-identification.** Removing what could identify a person. PTB-XL codes ages above 89 as 300. **Here:** set to 90 with an `age_masked` flag.

**Training, validation and test sets.** Training data fits the model. Validation data chooses settings. Test data gives the final, unbiased estimate and is used once.

**Fold / stratified fold.** One of several equal parts of the data. Stratified means each part has a similar mix of classes, ages and sexes. **Here:** `strat_fold` 1–8 train, 9 validation, 10 test.

**Patient-level split.** All of a patient's records stay in the same split.

**Data leakage.** Information from outside the training set gets into training, so results look better than they are. Examples: the same patient in train and test; normalizing with test statistics; choosing settings on the test set.

**Confounder.** A variable linked to both the input and the outcome that can create a misleading association. **Here:** age. Older people have more abnormal ECGs, and their ECGs also change with age.

**Selection bias / spectrum bias.** Results are distorted because the sample is not like the patients the tool is meant for. Leaving out hard, ambiguous cases makes a test look better.

---

## 4. Signal processing

**Sampling rate (fs).** Measurements per second. **Here:** 100 Hz, so one sample every 10 ms and 1,000 samples per lead.

**Nyquist frequency.** Half the sampling rate, the highest frequency that can be represented. **Here:** 50 Hz.

**Aliasing.** Frequencies above Nyquist show up falsely as lower ones. This is why you filter before downsampling.

**Frequency spectrum.** How much of the signal sits at each frequency. **Welch's method** estimates it by averaging over overlapping windows.

**High-pass / low-pass / band-pass filter.** Keeps frequencies above a limit, below a limit, or between two limits. **Here:** band-pass 0.5–40 Hz. The low limit removes baseline wander; the high limit reduces muscle and mains noise.

**Butterworth filter.** A filter designed to be as flat as possible in the band it keeps. The **order** sets how steeply it cuts off. **Here:** order 4.

**Second-order sections (SOS).** A numerically stable way to compute a filter as a chain of small ones.

**Zero-phase filtering.** Filtering forwards and then backwards (`sosfiltfilt`), so waves are not shifted in time. An ordinary (causal) filter delays waves, which would spoil interval measurements. Two passes also double the attenuation. It needs the whole recording, so it cannot run live.

**Edge effect.** Filter output is less reliable at the ends of a recording. **Here:** error rises there, so the first and last 0.5 s of heatmaps are ignored.

**Normalization (z-score).** (value − mean) / standard deviation. **Here:** one mean and SD per lead, from filtered *training strict normals* only, saved and reused everywhere.

**Flat / saturated lead.** A lead stuck at one value (electrode off), or stuck at the device's limit.

---

## 5. Features

**Feature.** A measured quantity given to a model. **Here:** 38 columns = 31 measurements + 7 "missing" flags.

**R-peak detection.** Finding each beat by its R wave. **Here:** neurokit2 on leads II and V5, taking rhythm from the steadier one.

**Delineation.** Finding where each wave starts and ends. **Here:** neurokit2's `prominence` method on lead II.

**Heart rate.** 60,000 / mean RR in ms.

**Heart rate variability (HRV).** Variation in time between beats.
- **SDNN:** standard deviation of the RR intervals.
- **RMSSD:** root mean square of differences between successive RR intervals.

Clinical HRV uses 5 minutes to 24 hours. **Here:** from 10 s it is only a measure of irregular rhythm.

**Amplitude features.** Standard deviation and range (max − min) of each lead, 24 in all.

**Imputation.** Filling in missing values. **Here:** the median of the training normals, plus a flag that the value was missing.

**Standard scaling.** Z-scoring each feature. An Isolation Forest does not need it, because splits ignore scale; it does no harm and keeps the pipeline general.

**Reference range.** The central 95% of values in healthy people. **Here:** computed from the training normals for *our* measurement method.

---

## 6. Machine learning basics

**Supervised / unsupervised / one-class learning.** Supervised learning uses labels for every class. Unsupervised uses none. One-class learning trains on one class only. **Here:** one-class, often called *semi-supervised* anomaly detection, because labels are used to pick the normals.

**Anomaly detection.** Finding cases that do not fit the usual pattern. **Outlier detection**: the training data may contain anomalies. **Novelty detection**: training data is clean, and new cases are judged against it. **Here:** novelty detection.

**Anomaly score.** A number that rises with abnormality. **Here:** higher always means more abnormal.

**Parameters / hyperparameters.** Parameters are learned (weights). Hyperparameters are chosen beforehand (bottleneck size, learning rate).

**Overfitting / underfitting.** Overfitting: learning quirks of the training data, so new data goes worse. Underfitting: too simple to learn the pattern.

**Generalization.** How well a model works on new data.

**Baseline.** A simple reference a better model must beat. **Here:** the Isolation Forest, and age alone.

**Ablation.** Removing parts of a model to see what each contributes. **Here:** rhythm and intervals only (0.70) against amplitude only (0.75), on validation.

**Random seed.** A starting number that makes random steps repeatable. **Here:** three seeds show how much results depend on chance.

**Pipeline.** Preprocessing and model joined in one object, so exactly the same steps run on new data.

---

## 7. Isolation Forest

**Decision tree.** Splits data by yes/no questions on features.

**Isolation Forest** (Liu, Ting & Zhou, 2008). An ensemble of random trees that isolates points instead of modelling what is normal.

How it works:
1. Take a random subsample (**here** 256 records).
2. Pick a random feature and a random split value between its min and max. Repeat until each point is alone or the depth limit is reached.
3. Build many trees (**here** 300).
4. A point's **path length** is the number of splits needed to isolate it, averaged over trees. Anomalies are few and different, so they are isolated in **fewer** splits.

**Score:** s = 2^(−E[h(x)] / c(n)), where E[h(x)] is the average path length and c(n) is the average path length expected for n points. Close to 1 is anomalous; 0.5 or below is ordinary.
**Here:** scikit-learn's `score_samples` returns −s, so the project negates it.

**Strengths:** fast, few settings, no distance measure, explainable through the features. **Weaknesses:** splits one feature at a time, so it can miss odd *combinations*; it is only as good as its features.

---

## 8. Neural networks and the autoencoder

**Neural network.** Layers of weighted sums followed by nonlinear functions, trained by adjusting the weights.

**Autoencoder.** A network trained to reproduce its input through a narrow middle.
- **Encoder:** compresses the input.
- **Latent space / bottleneck:** the compressed code. **Here:** 32 numbers for 12,000 input values (12 × 1000).
- **Decoder:** rebuilds the input from the code.
- **Undercomplete:** the code is smaller than the input, so the network cannot simply copy.

**Why it detects anomalies.** Trained on normals only, it learns to rebuild normal shapes. Unfamiliar shapes are rebuilt badly.

**Reconstruction error.** Input minus output. **Here:** squared and averaged over leads and time (MSE), the main score.

**Relative error.** **Here:** MSE divided by the recording's own mean square, so signal size cancels out. Secondary score.

**Convolution (Conv1d).** A small filter slides along time and looks for the same pattern everywhere. It uses few weights and finds a wave wherever it occurs.
- **Kernel size:** filter width. **Here:** 7 samples = 70 ms in the first layer.
- **Channels:** number of filters. **Here:** 12 → 32 → 64 → 128.
- **Stride:** step size. **Here:** 2, which halves the length each time.
- **Padding:** zeros added at the ends. **Here:** 3.

**Output length:** floor((L + 2·padding − kernel) / stride) + 1. So 1000 → 500 → 250 → 125.

**Transposed convolution (ConvTranspose1d).** The upsampling counterpart. Output length: (L − 1)·stride − 2·padding + kernel + output_padding. With output_padding = 1: 125 → 250 → 500 → 1000. Without it you would get 249.

**Receptive field.** The stretch of input that one unit can see. **Here:** 43 samples (430 ms) after three layers; the linear layer then sees everything.

**Batch normalization.** Standardizes each channel within a batch, which makes training faster and steadier. In evaluation it uses stored averages, so you must call `model.eval()`.

**ReLU.** max(0, x), a simple nonlinearity. Without nonlinearities, stacked layers equal one linear layer. The output layer has none, because ECG values can be negative.

**Loss function.** What training minimizes. **Here:** mean squared error. A loss of 1 equals predicting the mean, because inputs are standardized. The final model reached 0.284 on validation normals.

**Gradient descent / backpropagation.** Backpropagation computes how each weight affects the loss; gradient descent moves the weights to reduce it.

**Adam.** A gradient method with a step size adapted for each weight. **Learning rate**: the base step size, **here** 0.001.

**Batch / epoch.** A batch is a group of records per update (**here** 64). An epoch is one pass over the training data.

**Early stopping.** Stop when validation loss no longer improves, and keep the best epoch. **Patience**: how long to wait, **here** 10 epochs. It limits overfitting.

**Denoising autoencoder.** Noise is added to the input, but the target stays clean. **Here:** tried, no real difference.

**`state_dict`.** The saved weights of a PyTorch model.

**This model:** 1,189,740 parameters, most of them in the two linear layers around the bottleneck.

---

## 9. Evaluation metrics

**Confusion matrix**

| | Flagged | Not flagged |
|---|---|---|
| **Abnormal** | True positive (TP) | False negative (FN), a miss |
| **Normal** | False positive (FP), a false alarm | True negative (TN) |

| Metric | Formula | Question it answers | Test result (main score) |
|---|---|---|---|
| **Sensitivity** (recall, TPR) | TP / (TP + FN) | Of the abnormal, how many are caught? | 41% |
| **Specificity** | TN / (TN + FP) | Of the normal, how many are left alone? | 95% |
| **False-alarm rate** (FPR) | FP / (FP + TN) = 1 − specificity | Of the normal, how many are flagged? | 5.4% |
| **PPV** (precision) | TP / (TP + FP) | If flagged, how likely is it abnormal? | 91% here; 29% if 5% are abnormal |
| **NPV** | TN / (TN + FN) | If not flagged, how likely is it normal? | 55% here; 97% if 5% are abnormal |

**Prevalence.** The share of people with the condition. PPV and NPV depend on it; sensitivity and specificity do not depend on it directly.

**ROC curve.** Sensitivity against false-alarm rate over all thresholds.

**AUROC (AUC).** Area under the ROC curve: **the probability that a random abnormal record scores higher than a random normal one**. 0.5 is chance, 1.0 is perfect. It needs no threshold and does not depend on prevalence. **Here:** 0.78.

**Precision-recall curve and AUPRC.** PPV against sensitivity. Its chance level is the share of positives (**here** 0.57), so compare only within one dataset.

**Threshold / operating point.** The cut-off that turns a score into an alert. It sets the balance between misses and false alarms.

**Label-shuffle check.** Shuffle the labels and recompute. AUROC should be about 0.5; if not, there is a bug.

---

## 10. Statistics

**95% confidence interval (CI).** A range from a method that contains the true value in 95% of repeated studies. It is *not* "95% probability that the truth is in this one interval".

**Bootstrap.** Resample the data with replacement many times, recompute the result, and use the spread. **Percentile bootstrap**: the 2.5th and 97.5th percentiles are the CI. **Here:** 1,000 resamples.

**Cluster (patient-level) bootstrap.** Resample whole patients, because records of one patient are alike. Treating them as independent makes CIs too narrow.

**Paired comparison.** Compare two models on the same patients in each resample, and give a CI for the *difference*. More sensitive than checking whether two CIs overlap. If the CI includes 0, the difference is not clear.

**p-value.** The probability of a result at least this extreme if there were no real difference. **Fisher's exact test** compares two proportions and works with small counts. **Here:** used in the false-alarm analysis.

**Multiple comparisons.** The more tests you run, the more "significant" results appear by chance.

**Spearman correlation.** Correlation of ranks, for any steadily rising or falling relation; not sensitive to outliers. **Here:** score against age, and score against signal size.

**Stratification.** Analysing within groups that are alike on a confounder. **Same-age AUROC**: only compares abnormal and normal records from the same 5-year age band. **Here:** 0.76 for the autoencoder and 0.55 for age. Age is not at 0.50, because it still varies within a band.

**Pre-specified (pre-registered) analysis.** A plan written before seeing the results, so you cannot pick what looks best. **Here:** [PHASE4_PLAN.md](../PHASE4_PLAN.md). **Post hoc**: decided after seeing results; useful for ideas, weaker as evidence.

---

## 11. Conformal prediction and thresholds

**Conformal prediction.** A method that turns any score into a decision with a guaranteed error rate, without assuming a distribution.

**Split conformal, as used here:**
1. Take the scores of *n* normals not used for fitting (the **calibration set**). Here n = 914.
2. Choose α, the accepted false-alarm rate. Here 0.05.
3. k = ⌈(n + 1)(1 − α)⌉ = ⌈915 × 0.95⌉ = ⌈869.25⌉ = 870.
4. The threshold τ is the 870th smallest score. Here 0.646.
5. Alert if a new score is above τ.

**Why n + 1?** The new record counts as one more in the ranking. It is equally likely to take any of the n + 1 ranks.

**Exchangeability.** The calibration and new records could be swapped without changing their joint distribution. This is the only assumption, and a new hospital, device or population can break it.

**Marginal guarantee.** It holds on average over everyone, *not* for each subgroup. **Here:** 5.4% overall, but 13% at age 75 and over.

---

## 12. Fairness, explanation and responsible use

**Subgroup analysis.** Results by age band, sex and so on. Small groups give wide intervals.

**Interpretability / explainability.** How far a person can understand why a model decided something. The Isolation Forest's features are readable. The autoencoder's heatmap shows *where* the error is, not *why*.

**Heatmap (localization).** **Here:** squared error per lead and time step, drawn over the ECG on one fixed colour scale.

**Plausible is not faithful.** An explanation can look convincing and still be wrong. **Here:** the error was highest in the expected part of the beat in only 9 of 20 drawn records.

**External validation.** Testing on data from another place. The strongest evidence of generalization. **Here:** not done.

**Distribution shift.** New data differs from training data, so performance drops.

**Model card** (Mitchell et al., 2019). A short document with intended use, data, results, limits and ethics.

**Software as a medical device (SaMD).** Software meant for diagnosis or treatment. It needs regulatory approval. This project is research only.

---

## 13. Tools and files

| Term | Meaning |
|---|---|
| **Virtual environment** | A folder with its own Python and packages (`.venv`) |
| **uv** | A fast installer for Python and packages |
| **Pinned requirements** | Exact versions in `requirements.txt`, so every machine matches |
| **SHA-256 checksum** | A fingerprint of a file; used to verify the download |
| **NumPy `.npy`, memory-mapping** | An array on disk that is read only where needed |
| **Parquet** | A compact table file that keeps column types |
| **pandas / NumPy / SciPy** | Tables / arrays / signal filters and statistics |
| **scikit-learn** | Isolation Forest, pipeline and metrics |
| **PyTorch** | Neural networks. **CUDA**: NVIDIA's system for running it on a GPU |
| **neurokit2** | R peaks and wave boundaries |
| **pytest** | Runs the automated tests. **Unit test**: checks one small piece of code |
| **ruff** | Finds likely mistakes and formats code |
| **Reproducibility** | Someone else can run it and get the same results |

---

## 14. Models considered but not built

They were in the original plan and were dropped to keep the project focused. You may be asked why.

- **Variational autoencoder (VAE):** the code is a probability distribution. The loss adds a KL-divergence term that keeps codes close to a standard normal. Gives a probabilistic score.
- **Deep SVDD:** a network trained to map normals into a small sphere. The score is the distance from its centre.
- **MOMENT:** a large pretrained time-series model, used without training on this data ("zero-shot").
- **Supervised classifier:** trained on labelled diseases. It would very likely score higher on the known classes, but it answers a different question, because it only learns the diseases it was shown.
