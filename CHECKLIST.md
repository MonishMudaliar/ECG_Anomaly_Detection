# Things for me to check

The code is finished and tested. These need a person. Tick them off as you go.

## 1. Must do before showing the project to anyone
- [ ] **Review the 20 heatmaps** in [reports/heatmap_review.pdf](reports/heatmap_review.pdf). For each, note whether the coloured region makes sense for the diagnosis. So far only an automatic check was done (9 of 20). *About 45 min*
- [ ] **Read the [README](README.md) on GitHub** as if you were a recruiter. Do the images load, and is the result clear in 30 seconds? *10 min*
- [ ] **Make the repository public** when you are ready. It is private now, so recruiters cannot open it (GitHub → Settings → General → Change visibility). *2 min*
- [ ] **Before that, decide whether `notes/` should be public.** It holds your interview answers and study notes, and the guide calls them private. Deleting the folder later does not remove it from the Git history. If you want it private, sort that out first: for example, publish a new repository without `notes/`. The README links to `notes/PHASE4_PLAN.md`, so keep that one file. *15 min*
- [ ] **Read [MODEL_CARD.md](MODEL_CARD.md)** and check that you agree with every statement. *10 min*
- [ ] **Add a licence** if others may reuse your code (MIT is common). *5 min*

## 2. Understand the code
Open each file and explain every function aloud. If you can't, look it up in the [glossary](notes/textbook/glossary.md).
- [ ] [src/data.py](src/data.py): labels, splits, the test-fold guard
- [ ] [src/cohort.py](src/cohort.py): counts and Table 1
- [ ] [src/preprocess.py](src/preprocess.py): filter, normalization, quality flags
- [ ] [src/features.py](src/features.py): clinical measurements
- [ ] [src/models.py](src/models.py): Isolation Forest and autoencoder
- [ ] [src/train.py](src/train.py): training loop and early stopping
- [ ] [src/evaluate.py](src/evaluate.py): metrics, bootstrap, subgroups
- [ ] [src/calibrate.py](src/calibrate.py): conformal threshold (work k = 870 out by hand)
- [ ] [src/final.py](src/final.py) and [src/predict.py](src/predict.py): test scoring and the app's scoring

## 3. Check my decisions
Each one could reasonably have gone another way.
- [ ] Codes with likelihood 0 count as present (127 records)
- [ ] The 445 "NORM + another class" records are reported separately
- [ ] Normals with extra beats or atrial fibrillation stay in the training set
- [ ] Noisy records are kept; only 3 with a flat lead are excluded
- [ ] MSE is the main score, although relative error did better (0.81)

## 4. Review each notebook
- [ ] [01 Cohort](notebooks/01_cohort_and_eda.ipynb)
- [ ] [02 Isolation Forest](notebooks/02_baseline_isolation_forest.ipynb)
- [ ] [03 Autoencoder](notebooks/03_autoencoder.ipynb)
- [ ] [04 Evaluation](notebooks/04_evaluation.ipynb)
- [ ] Then tick the phases in the [guide](notes/IMPLEMENTATION_GUIDE.md)

## 5. Try the app
Run `.venv\Scripts\streamlit.exe run app\app.py --server.address localhost`.
- [ ] Go through all six examples, including the missed one and the false alarm
- [ ] Upload a file from `app/samples/` as a CSV
- [ ] Record a short GIF for the README (optional)
- [ ] Put it online at [share.streamlit.io](https://share.streamlit.io): repository `MonishMudaliar/ECG_Anomaly_Detection`, branch `main`, file `app/app.py`, and **Python 3.12** under Advanced settings (the pinned PyTorch file needs exactly 3.12)
- [ ] Open the public link in a private browser window, go through the examples, then add the link to the README

## 6. Prepare for interviews
- [ ] Say the 30-second and 2-minute pitches aloud ([interview/README.md](notes/interview/README.md))
- [ ] Learn the ten numbers by heart
- [ ] Answer each phase's questions without looking
- [ ] Edit the answer about AI tools so that it is true for you

## Do not
- Rescore the test fold, delete `reports/final_scores.csv`, or change the model because of the test results.
- Describe the project as a diagnostic tool, or quote 0.78 without saying that age alone reaches the same.
