# Interview preparation

One file per phase, all with the same parts: the story, the steps, numbers to know, problems and fixes, questions with answers, and weak spots.

| File | Phase |
|---|---|
| [phase_0_setup.md](phase_0_setup.md) | Environment, data download, reproducibility |
| [phase_1_cohort.md](phase_1_cohort.md) | Cohort, labels, splits, preprocessing |
| [phase_2_isolation_forest.md](phase_2_isolation_forest.md) | Clinical features and the baseline |
| [phase_3_autoencoder.md](phase_3_autoencoder.md) | Deep model and heatmaps |
| [phase_4_evaluation.md](phase_4_evaluation.md) | Test results, threshold, fairness, errors |
| [phase_5_communication.md](phase_5_communication.md) | Model card, app, explaining results |

Look up terms in the [glossary](../textbook/glossary.md).

## The project in 30 seconds
> "I built an anomaly detector for 12-lead ECGs that learns only from normal recordings. I compared an interpretable baseline on clinical measurements with a convolutional autoencoder on the raw signal, using about 21,000 public ECGs. On unseen patients the autoencoder reached an AUROC of 0.78. My most important finding was that age alone scores the same, so I checked patients of the same age: there the model keeps 0.76 while age drops to 0.55."

## The project in 2 minutes
1. **Problem.** Labelled disease data is limited and new conditions appear, so learn *normal* and flag what deviates.
2. **Data.** PTB-XL: 21,799 ECGs, 18,869 patients. I defined "strict normal" and used patient-level splits.
3. **Models.** Isolation Forest on 31 clinical measurements; autoencoder with a 32-number bottleneck, trained on 7,242 normals.
4. **Evaluation.** Plan written first, test fold scored once, intervals that resample patients.
5. **Result.** AUROC 0.78 (0.76–0.80). At 5.4% false alarms it catches 41% of abnormal ECGs, against 33% for the baseline.
6. **What I learned.** Compare with a trivial baseline such as age. A good-looking heatmap is not proof of a good explanation.
7. **Limits.** Not clinically usable; one dataset; misses subtle ST and T changes.

## Ten numbers to know by heart
| Number | What |
|---|---|
| 21,799 → 21,385 | All records → analysed |
| 7,242 | Normals used for training |
| 0.78 (0.76–0.80) | Test AUROC, main score |
| 0.78 | Test AUROC of age alone |
| 0.76 vs. 0.55 | Same-age AUROC: autoencoder vs. age |
| 0.77 | Test AUROC, Isolation Forest |
| 5.4% | False alarms at the threshold (target 5%) |
| 41% vs. 33% | Abnormal ECGs caught: autoencoder vs. Isolation Forest |
| 13% | False-alarm rate at age 75 and over |
| 9 of 20 | Heatmaps with the error highest in the expected part |

## Questions about the whole project

**Why anomaly detection and not a classifier?**
A classifier needs labelled examples of each disease and only knows those. Learning normal can flag things it was never shown. The price is lower accuracy on known diseases. If the goal were detecting MI, I would train a classifier.

**Is 0.78 good?**
It is moderate. Supervised models on PTB-XL do much better on the known classes, but they train on diseased examples. I would not deploy this. The value is in the honest evaluation.

**What are you most proud of?**
Finding that age alone matched my model, and then testing whether the model was just detecting age.

**What would you do next?**
In order: validate on another dataset; test relative error as the main score in new data; use a loss that is more sensitive to ST changes, or align beats before modelling; set thresholds per age group; have a cardiologist review the heatmaps.

**Did you use AI tools?**
Answer truthfully. For example: "Yes, I used an AI coding assistant for much of the implementation. I set the scope and the main score, reviewed the results, and can explain each decision." Only say what is true, and make sure you can defend it. **Before an interview, open each file in `src/` and explain every function aloud.** If you can't, that is what to study next.

## How to practise
1. Cover the answers and answer aloud. Then compare.
2. Explain each notebook in one minute using only its figures.
3. Draw from memory: the cohort diagram, the autoencoder and the conformal steps.
4. Change something small yourself, such as the bottleneck size, and predict the result first. Do **not** re-evaluate on the test fold.
