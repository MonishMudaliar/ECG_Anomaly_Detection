"""One-command pipeline runner (FR-13, decision D-002).

Usage (from the project root, in PowerShell):
    .venv/Scripts/python.exe -m src.pipeline data
    .venv/Scripts/python.exe -m src.pipeline all

Subcommands to build, in the order you need them:
    data       Phase 0: load one record and plot 12 leads.
               Phase 1: build labels, splits, preprocessed signal cache.
    features   Phase 1: clinical feature table (Parquet cache).
    train      Phases 1-3: fit the models configured in configs/ (IF, AE, VAE, SVDD).
    evaluate   Phases 1-3: metrics for every model's saved scores, logged to MLflow.
    calibrate  Phase 4: conformal threshold tau per model + coverage report.
    app        Phase 5: launch the Streamlit app.
    all        data -> features -> train -> evaluate -> calibrate.

What you write here:
    - argparse with one subparser per subcommand; each calls a function in another module.
    - Keep this file thin: no modelling logic here, only wiring.
    - Read settings from configs/*.yaml (pyyaml), not from hard-coded constants.

Note: MOMENT scoring runs in the other env (.venv-moment) via src/models/moment_zs.py.
`all` only reads the score files MOMENT wrote.
"""
