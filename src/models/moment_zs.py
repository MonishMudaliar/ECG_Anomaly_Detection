"""Zero-shot MOMENT scoring (FR-8). Runs ONLY in .venv-moment (Python 3.11).

Run (PowerShell, project root):
    .venv-moment/Scripts/python.exe -m src.models.moment_zs

Keep this module self-contained: do NOT import other src modules that need packages only
installed in .venv (scikit-learn, mlflow, scipy, ...). Read inputs from files, write outputs
to files. The two environments only exchange files.

What you write:
    - MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-small",
      model_kwargs={"task_name": "reconstruction"}); then .init(). Check the model card first.
    - Univariate input, 512 steps: per record and per lead, windows at offsets 0 and 488.
      Input shape (batch, 1, 512).
    - Per-step error (input - reconstruction)^2; merge the two windows over the overlap;
      record score = mean (also try max).
    - Time a small sample first: ~48k forward passes for the test fold.

Outputs: data/processed/scores_moment.npy (+ per-step errors for heatmaps)
"""
