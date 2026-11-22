"""Isolation Forest baseline (FR-5). Config: configs/iforest.yaml.

What you write:
    - StandardScaler fitted on train strict normals only.
    - IsolationForest(n_estimators=300, max_samples=256, random_state=SEED) on train normals.
    - Score = -model.score_samples(X)  (higher = more anomalous).
    - Save scores for every record (all splits) to disk; log params and metrics to MLflow.
"""
