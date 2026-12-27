# ECG Anomaly Detection

The plan is `notes/IMPLEMENTATION_GUIDE.md`. Work happens on several devices, and Git is what connects them.

**At the start of a session:** read `notes/PROGRESS.md` (current state and next step) and the latest entry in `notes/SESSION_LOG.md`.

**At the end of a session that changed something:**
- Update `notes/PROGRESS.md` so it describes the project as it is now.
- Add an entry at the top of `notes/SESSION_LOG.md`: date, device, what was done, decisions and why, problems, next step.
- Keep credentials and personal details out of both files; they are pushed to GitHub.

**Rules that must not be broken**
- Fold 10 is used once, in Phase 4. Before that, never pass `final=True` to `get_split` or score, plot or tune on test signals.
- Fit anything learned from data (normalization, scalers, models, imputation) on analysed train strict normals only.
- `data/` and `models/` are not in Git. Rebuild them with the commands in `README.md`.

**Checks:** `.venv\Scripts\python.exe -m pytest -q`, `.venv\Scripts\ruff.exe check .`, `.venv\Scripts\ruff.exe format .`
