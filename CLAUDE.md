# ECG Anomaly Detection

The plan is `notes/IMPLEMENTATION_GUIDE.md`. Work happens on several devices, and Git is what connects them.

**At the start of a session:** read `notes/PROGRESS.md` (current state and next step) and the latest entry in `notes/SESSION_LOG.md`.

**At the end of a session that changed something:**
- Update `notes/PROGRESS.md` so it describes the project as it is now.
- Add an entry at the top of `notes/SESSION_LOG.md`: date, device, what was done, decisions and why, problems, next step.
- Keep credentials and personal details out of both files; they are pushed to GitHub.

**Rules that must not be broken**
- Fold 10 was scored once, on 2026-12-27 (`reports/final_scores.csv`). Do not rescore it, and do not change models, thresholds or the main score (autoencoder MSE) because of its results.
- Fit anything learned from data (normalization, scalers, models, imputation) on analysed train strict normals only.
- `data/` is not in Git; rebuild it with the commands in `README.md`. `models/` is tracked: do not retrain over the final weights.

**Checks:** `.venv\Scripts\python.exe -m pytest -q`, `.venv\Scripts\ruff.exe check .`, `.venv\Scripts\ruff.exe format .`
