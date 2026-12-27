# Phase 5: Model card, app and communication

## The story
> "A result is only useful if people understand it, including its limits. I wrote a README that leads with the main result and its biggest caveat, a model card with results by subgroup, and a small app. The app's examples include a missed case and a false alarm on purpose."

## What was done
1. README: results table, key figures, limitations, how to reproduce.
2. Model card: intended use, data, results by subgroup, limitations, ethics.
3. Streamlit app: score, alert, heatmap and measurements for an example, a test record or an uploaded CSV.
4. Checked that a fresh clone builds and gives the same numbers.

## Problems and fixes
| Problem | Fix |
|---|---|
| An app can quietly preprocess differently from training | One shared function, and a test that the app gives the scores recorded in the evaluation |
| Users upload files in the wrong format | Checks for leads, length, units and flat leads, each with a clear message |
| "Not flagged" could be read as "healthy" | The app says next to the result that more than half of abnormal ECGs are missed |
| The plotting library tried to open a desktop window inside the web server | Found by the app test; switched it to drawing without a window |
| By default the app was reachable from the whole network | Limited to this computer in `.streamlit/config.toml` |

## Questions

**What is a model card, and who is it for?**
A short document on what a model is for, how it was tested and where it fails. It helps someone decide whether to use it.

**How did you choose the app's examples?**
The median-scoring test record of each kind, so neither the best nor the worst. I included a miss and a false alarm.

**What is training-serving skew?**
Data is processed differently in use than in training, so results get worse without any error. Sharing the code and testing the scores guards against it.

**How would you explain the result to a clinician?**
"Of 100 abnormal ECGs it flags about 41. Of 100 normal ones it wrongly flags about 5. It is good at large changes such as bundle branch block and poor at subtle ones. No alert does not mean the ECG is normal."

**And to a manager?**
"It is a careful proof of concept, not a product. The next money should go into testing on another hospital's data."

**What would deployment need?**
External and prospective validation, review by clinicians, regulatory approval, monitoring for drift, privacy and security work, and a clear plan for what happens after an alert.

**What is the biggest ethical risk?**
False reassurance. After that, uneven errors by age.

## Weak spots
- No clinician has reviewed the app or the heatmaps.
- The app takes only 100 Hz, 10-second, 12-lead files. Real devices often record at 500 Hz.
