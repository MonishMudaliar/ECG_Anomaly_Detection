# Phase 4: Clinical evaluation

## The story
> "I wrote the analysis plan first and scored the test fold once. The main result was an AUROC of 0.78, the same as age alone. Among patients of the same age the model kept 0.76 and age fell to 0.55. At a threshold with 5.4% false alarms it caught 41% of abnormal ECGs. I also found where it fails: young patients, subtle conditions, and too many false alarms in the over-75s."

## What was done
1. Wrote [the plan](../PHASE4_PLAN.md): main score, threshold, subgroups, heatmap rule.
2. Rehearsed the whole notebook on validation data split in two, to catch bugs.
3. Set the threshold with conformal calibration on 914 validation normals.
4. Scored the test fold once. The script refuses to run twice.
5. Analysed subgroups, age, missed cases, false alarms and heatmaps.

## Numbers to know (test)
| | Autoencoder (main) | Isolation Forest | Age alone |
|---|---|---|---|
| AUROC, any abnormal | **0.78 (0.76–0.80)** | 0.77 (0.75–0.79) | 0.78 (0.76–0.80) |
| AUROC, same age | **0.76 (0.73–0.78)** | 0.74 (0.71–0.76) | 0.55 (0.52–0.58) |
| False alarms | 5.4% | 5% | — |
| Abnormal caught | **41%** | 33% | — |

| Also | |
|---|---|
| By class, autoencoder | HYP 0.90, CD 0.84, MI 0.80, STTC 0.79 |
| Relative error (secondary) | 0.81 (0.79–0.83) |
| Autoencoder − age | +0.004 (−0.021 to 0.029): no clear difference |
| Autoencoder − Isolation Forest | +0.015 (−0.002 to 0.033): not clear |
| Best / worst caught | Complete LBBB 100% / non-diagnostic T changes 14% |
| False alarms at 75 and over | 13% (5–22%) |
| AUROC below 40 / from 60 | 0.63 / 0.80 |
| Heatmaps | 9 of 20 in the expected part |

## Work the threshold out by hand
n = 914, α = 0.05. k = ⌈915 × 0.95⌉ = ⌈869.25⌉ = 870. The threshold is the 870th smallest calibration score, 0.646. On test, 49 of 912 normals were above it: 5.4%.

## Work PPV out by hand
1,000 people, 5% abnormal; sensitivity 41%, false-alarm rate 5.4%.
- 50 abnormal → about 21 caught.
- 950 normal → about 51 false alarms.
- PPV = 21 / (21 + 51) = **29%**. So about 7 in 10 alerts would be false.

## Questions

**Your model equals age. What is it worth?**
As a single number, nothing over age. But the two carry different information: at the same age the model still separates the groups. A fair next step is to test whether age and the score *together* beat either one. I did not do that, so I do not claim it.

**Why touch the test set only once?**
Each look invites a change, and after a few rounds the test set is just another validation set, with results that are too good.

**What does conformal prediction guarantee, and what not?**
On average, at most 5% of new normals are flagged, if they resemble the calibration normals. It promises nothing about sensitivity or about each subgroup.

**Your false-alarm rate was 5.4%. Did the guarantee fail?**
No. It holds on average over many calibration sets and new patients. With 912 normals, 5.4% is within ordinary chance variation.

**Is it fair to all groups?**
By sex, similar: 0.80 for men and 0.77 for women, with overlapping intervals. By age, no: false alarms are 13% from 75 up. That estimate rests on 68 normals, so its interval is wide, 5 to 22%. Thresholds per age group could help but need more data.

**Relative error did better. Why is it not your headline?**
I added it after seeing validation results. Picking the winner afterwards inflates results. It held up on the test fold, so I would make it the main score in the *next* study. At the same age, both scores reach 0.76.

**What do the false alarms have in common?**
Extra beats (43% against 3% of other normals) and large signals (61% against 7%). Not noise. Some are arguably correct alerts, because an irregular rhythm is not entirely normal.

**Are your heatmaps useful?**
Not as reliable explanations. The error was highest in the expected part in 9 of 20 cases. For STTC, 24% matched, below the 33% expected by chance. For CD, my rule may be too strict: bundle branch block changes the T wave as well. I did not change the rule after seeing that.

**Would you deploy it?**
No. It misses 59% of abnormal ECGs, has no external validation, and is uneven across ages. Real use would need external and prospective validation, review by clinicians, and regulatory approval.

**How would you monitor it if it were deployed?**
Track the share of alerts and the score distribution over time, by site, device and age group. Review a sample of alerts and non-alerts. Recalibrate the threshold on local normals.

**AUROC or sensitivity: which matters more?**
For using a tool, sensitivity at an acceptable false-alarm rate. AUROC averages over thresholds nobody would use. Here two models with nearly equal AUROC (0.78 and 0.77) caught 41% and 33%.

**What does "not statistically clear" mean?**
The 95% interval of the difference includes zero. It does not prove that the models are equal.

## Weak spots
- The calibration normals were also used for early stopping and for choosing the bottleneck, so the guarantee is approximate.
- Many comparisons were made in the error analysis, so treat those p-values as hints.
- The heatmap check is an automatic rule. **Still to do: look through [heatmap_review.pdf](../../reports/heatmap_review.pdf) yourself** and note, for each of the 20, whether the coloured region makes sense. Then you can discuss it first-hand.
