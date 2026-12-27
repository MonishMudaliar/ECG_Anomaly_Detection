# Phase 2: Isolation Forest baseline

## The story
> "I started with a model a clinician could follow: 31 standard measurements into an Isolation Forest. While checking them I found that beat detection failed in about 3% of regular normals, and fixed it. The model reached 0.77 on validation, but age alone reached 0.78, so I had to show the score was not simply age."

## What was done
1. Measured heart rate, HRV, QRS, PR, QT, QTc, and the size of each lead.
2. Compared measurement methods on records with *known* conditions.
3. Compared the measurements with textbook ranges.
4. Fitted the Isolation Forest on training normals only.
5. Built the evaluation module: AUROC, AUPRC, patient bootstrap, label shuffle, subgroups.
6. Interpreted the top 20 alerts and tested which features matter.

## Numbers to know (validation)
| | |
|---|---|
| Features | 31 measurements + 7 missing flags |
| Forest | 300 trees, 256 records per tree |
| AUROC, any abnormal | 0.77 (0.74–0.78); age alone 0.78 |
| Best / weakest class | HYP 0.88 / STTC 0.75 |
| Within age bands | 0.70–0.78; age alone 0.52–0.67 |
| Amplitude only / rhythm and intervals only | 0.75 / 0.70 |
| Top 20 alerts | 19 abnormal, 12 labelled HYP |

## Problems and fixes
**False irregular rhythm (your best debugging story)**
- *Situation:* about 3% of normals with no rhythm finding looked very irregular.
- *Task:* decide whether that was real or a measurement error.
- *Action:* I compared leads. In 44 of 60 suspicious records, lead V5 was perfectly regular, so lead II had missed or doubled beats. Combining all leads fixed some errors but created others and hurt QRS. Then I used physiology: a truly irregular rhythm is irregular in *every* lead, so I took the steadier of leads II and V5.
- *Result:* false irregularity fell from 3% to 0.3%, and separation of atrial fibrillation *improved* (AUROC 0.96 to 0.98).

**Choosing the wave-boundary method.** The library's default separated first-degree AV block with an AUROC of 0.70; the `prominence` method gave 0.93. I tested against known conditions instead of trusting the default.

**QRS too short.** The median is 70 ms, where 80–100 is typical. Not solved. I use ranges from my own normals and never apply the clinical 120 ms limit.

## Questions

**How does an Isolation Forest work?**
It splits the data at random until each point is alone. Unusual points need fewer splits. The score is the average path length over many trees, rescaled so that higher means more anomalous.

**Why this model for the baseline?**
It trains on normals only, is fast, has few settings, and its inputs are measurements a clinician knows.

**Why only 256 records per tree?**
The original paper showed that small samples work well: anomalies stay easy to isolate and are not hidden among many similar points.

**How did you handle missing values?**
Filled with the training-normal median, plus a flag, because a failed measurement can itself be informative. Under 0.4% were missing for any feature.

**Your model did no better than age. Isn't it useless?**
Overall AUROC alone would suggest that. But its score has almost no correlation with age among normals (−0.03), and among people of similar age it still separates the groups where age mostly cannot. So it holds different information.

**Why does it do best on hypertrophy?**
Hypertrophy shows as large voltages, which I measure directly. ST/T changes are about shape, and no feature measures that.

**Why bootstrap patients and not records?**
Records from one patient are alike. Counting them as independent gives intervals that are too narrow.

**What does AUROC mean in plain words?**
Pick one abnormal and one normal ECG at random: it is the chance that the abnormal one scores higher.

**Why AUPRC too?**
It focuses on the positives. But its chance level is the share of positives, 57% here, so it cannot be compared with other datasets.

## Weak spots
- 24 of 31 measurements are amplitudes, which tilts the model towards size.
- HRV from 10 seconds is not clinical HRV. Call it "rhythm irregularity".
- Right bundle branch block is almost invisible to the QRS measurement.
