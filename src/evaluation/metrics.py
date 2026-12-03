"""Evaluation module reused by every model (FR-11). Build it carefully once.

What you write (input: scores + label table):
    - AUROC and AUPRC: strict normal vs. any abnormal.
    - AUROC: strict normal vs. each of MI, STTC, CD, HYP.
    - Bootstrap 95% CIs (1000 resamples).
    - Label-shuffle sanity check: AUROC should be ~0.5.
    - Log everything to MLflow (tracking URI sqlite:///mlflow.db, decision D-006).
"""
