# Phase 1: Cohort and exploration

## The story
> "The hardest question was not the model but what counts as normal. I defined a strict cohort, drew the flow diagram and Table 1, and found that abnormal patients are 13 years older. Age alone separates the groups with an AUROC of 0.72 on the training data, so every later result is compared with age."

## What was done
1. Read the metadata and parsed the diagnosis codes.
2. Mapped diagnostic codes to five classes and defined strict normal, abnormal and mixed.
3. Checked signal quality; excluded 411 records without a class and 3 with a flat lead.
4. Used the official patient-level folds, with a guard in the code against touching the test fold.
5. Filtered (0.5–40 Hz, zero phase) and normalized each lead with training-normal statistics.
6. Made the cohort diagram, Table 1, example ECGs and the age analysis.

## Numbers to know
| | |
|---|---|
| All → analysed | 21,799 → 21,385 |
| Normal / abnormal / mixed | 9,068 / 11,872 / 445 |
| Normals: train / validation / test | 7,242 / 914 / 912 |
| Median age, normal / abnormal | 54 / 67 |
| Female, normal / abnormal | 55% / 43% |
| Abnormal training records with two or more classes | 40% |

## Problems and fixes
| Problem | What I did |
|---|---|
| Codes with likelihood 0: present or absent? | The dataset uses 0 for "not stated", so they count. Affects 127 records |
| Some ages are 300 | A privacy mask for people over 89. Set to 90, flagged, and I report medians |
| NORM together with an abnormal class | Kept apart: not for training, reported separately |
| Is the flat-lead rule arbitrary? | Tried 1 to 5 s: the same 3 records every time |
| I expected longer filter padding to reduce edge effects | Measured it: no difference, so I kept the default |

## Questions

**How did you define normal, and why so strictly?**
NORM had to be the only diagnostic class. The model learns whatever I call normal, so abnormal records in training would teach it to accept them.

**Is your normal group really clean?**
Not fully. NORM describes the diagnosis, not the rhythm: 141 training normals have ventricular ectopic-beat codes, and 28 have atrial fibrillation or flutter. I kept them to follow the stated rule, and later saw that 43% of false alarms had extra beats.

**Why split by patient?**
Some patients have several ECGs. With one in training and one in test, the model could recognise the person, and results would look too good.

**Why exclude the mixed group? Doesn't that flatter the results?**
Its label is ambiguous: neither clearly normal nor abnormal. Yes, leaving out borderline cases can flatter results, so I report the group separately. On the test fold only 8% were flagged.

**Why 0.5–40 Hz?**
Below 0.5 Hz is mostly drift from breathing and movement. Above 40 Hz is mostly muscle and mains noise. At 100 Hz sampling, nothing above 50 Hz exists anyway. The cost: a 0.5 Hz high-pass can slightly distort the ST segment, and diagnostic ECG standards use a lower limit of 0.05 Hz, relaxed for zero-phase filters.

**Why zero-phase filtering?**
A normal filter delays waves, which would shift and distort intervals. Filtering forwards and backwards cancels the delay. It needs the whole recording, so it would not work live.

**Why compute normalization on training normals only?**
Using validation or test records would leak information. Using normals only means abnormal records show up as different.

**Why keep noisy records?**
Real ECGs are noisy. Removing them would make results better than in practice. I checked later: noise was not linked to false alarms.

**What is a confounder? Give your example.**
A variable tied to both input and outcome. Age goes with abnormal labels and also changes the ECG, so a model could look good by detecting age.

## Weak spots
- I looked at test-fold *characteristics* (counts, ages) in Table 1, but not at its signals. That is normal practice in clinical papers; be ready to explain the difference.
- About 26% of all records were not validated by a human.
