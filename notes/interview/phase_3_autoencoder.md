# Phase 3: Autoencoder and heatmaps

## The story
> "I trained a convolutional autoencoder on normal ECGs only. It squeezes 12,000 values into 32 and rebuilds them; what it rebuilds badly is suspicious. Then I asked what the score really measures and found it partly tracks signal size. I also tested the heatmaps with numbers instead of trusting nice examples, and found they do not show ST changes."

## What was done
1. Built the model: three convolution layers down (1000 → 500 → 250 → 125), a 32-number bottleneck, and a mirror image up.
2. Trained on 7,242 normals with MSE, Adam and early stopping on validation normals.
3. Compared six settings with a selection rule fixed in advance.
4. Trained three seeds to check stability.
5. Compared with the Isolation Forest and age, on the same patients.
6. Analysed error by lead, by part of the beat and over time.

## Numbers to know (validation)
| | |
|---|---|
| Parameters | 1.19 million |
| Bottleneck | 32 (AUROC 0.792; the best was 0.796 with 64 and noise) |
| Kept epoch, loss | Epoch 55 of 65, 0.284 (1.0 = predicting the mean) |
| AUROC, MSE | 0.79 (0.77–0.81); three seeds 0.790 ± 0.002 |
| AUROC, relative error | 0.82 (0.80–0.84) |
| Gain over Isolation Forest | +0.025 (0.007 to 0.041) |
| Correlation of MSE with signal size, normals | 0.70 |

## Draw this from memory
```
12 x 1000 -> [conv 32] 500 -> [conv 64] 250 -> [conv 128] 125 -> linear -> 32 numbers
12 x 1000 <- [conv 12] 500 <- [conv 32] 250 <- [conv 64] 125 <- linear <-----'
```
In the lower row, each arrow doubles the length again.

## Problems and fixes
| Problem | What I did |
|---|---|
| MSE grows with signal size | Added relative error as a second score. Better overall, worse for hypertrophy, where size *is* the sign |
| Tempting to switch to the better score | Kept MSE as the main score, because relative error was chosen after seeing results |
| Heatmaps looked convincing | Measured them: for STTC, error in the ST-T part was only 1.14 times normal, the lowest of all classes |
| Decoder gave the wrong length | `output_padding=1` doubles the length exactly |
| A library function hung during testing | Traced it to the ECG simulator, not my code; built my own test signal with known intervals |

## Questions

**Why should this detect disease if it never saw any?**
The bottleneck is too small to copy the input, so the model learns the patterns shared by normals. Unfamiliar shapes do not fit, so they are rebuilt badly.

**Why a bottleneck of 32?**
Sixteen was too small: normals were rebuilt badly and AUROC fell to 0.76. Sixty-four was no better by my rule. Too large is risky, because the model can then rebuild abnormal ECGs as well.

**What was your selection rule?**
Highest validation AUROC, but a smaller bottleneck without noise if within 0.01. I fixed it before running, so I could not rationalise a choice afterwards.

**Why convolutions?**
A beat looks the same wherever it falls. A convolution applies one small filter everywhere, so it needs fewer weights and does not have to relearn each position.

**What does batch normalization do, and what is the trap?**
It standardizes each layer's output, which steadies training. In evaluation it must use stored averages. Forget `model.eval()` and the score of one ECG depends on the others in its batch. I have a test for that.

**Why early stopping on normals only?**
Training must not use abnormal labels. Choosing the bottleneck did use validation AUROC, and I say so.

**Why three seeds?**
To see how much depends on chance. The spread was 0.002, far smaller than the differences I discuss.

**Is 7,242 records enough for 1.2 million parameters?**
Most of the parameters are in the two layers around the bottleneck. The bottleneck and early stopping limit overfitting, and the loss curves show only a small gap between training and validation.

**Why does the QRS light up even in normal ECGs?**
It is steep. A shift of one sample gives a big error. So a coloured QRS alone means little.

**Why does it miss ST changes?**
They are small in voltage, and squared error favours large, sharp waves. Options: weight the error by the usual error at that point in the beat, align beats first, or use a different loss.

**Why not a VAE or a transformer?**
I wanted one deep model evaluated well rather than several evaluated lightly.

## Weak spots
- Only one seed per setting in the comparison.
- The bottleneck was chosen on the same fold that later set the threshold.
