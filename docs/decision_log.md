# Decision log

One entry per decision. Newest at the bottom. Never delete an entry: if a decision changes, add a new one that supersedes it.

Entry format:

```
## D-XXX: <short title>
- Date:
- Status: decided | superseded by D-YYY | open
- Decision:
- Why:
- Alternatives considered:
- Related IDs: FR-x, NFR-y
```

---

## Week 1 focus
Requirement IDs this week: FR-1, FR-2, FR-3, FR-4, FR-5, FR-11

---

## D-001: Environments managed with uv
- Date: 2026-11-22
- Status: decided
- Decision: Two venvs created with uv: `.venv` (Python 3.12, main) and `.venv-moment` (Python 3.11, MOMENT only). Versions pinned with `uv pip compile` into `requirements/*.txt`, installed with `uv pip sync`.
- Why: MOMENT needs Python 3.11 and old library versions; uv installs both Pythons itself and gives exact pins (NFR-3).
- Alternatives considered: conda (heavier, slower); a single env (version clash with momentfm).
- Related IDs: NFR-3

## D-002: Python CLI instead of a Makefile
- Date: 2026-11-22
- Status: decided
- Decision: The one-command runner is `python -m src.pipeline data|features|train|evaluate|calibrate|app|all`.
- Why: Development is on Windows, where `make` is not installed by default. A Python CLI works on every OS with no extra tools.
- Alternatives considered: installing make via winget/choco; running make from Git Bash.
- Related IDs: FR-13, BR-4

## D-003: Download the full zip, keep only 100 Hz data
- Date: 2026-11-22
- Status: decided
- Decision: Download PTB-XL v1.0.3 as one zip, extract only `records100/`, `ptbxl_database.csv` and `scp_statements.csv` into `data/raw/`, then delete the zip.
- Why: One request instead of ~43,600; `records500/` never lands on disk.
- Alternatives considered: per-file download from the PhysioNet file server (slow).
- Related IDs: FR-1

## D-004: MLflow local file store
- Date: 2026-11-22
- Status: superseded by D-006
- Decision: Tracking URI is always set explicitly to `file:./mlruns`.
- Why: The plan asks for a local file store; recent MLflow versions default to SQLite, so leaving it implicit would silently change the backend.
- Alternatives considered: `sqlite:///mlflow.db` (fallback if the file store is removed).
- Related IDs: NFR-3

## D-005: Definition of "strictly normal" (OPEN)
- Date:
- Status: open
- Decision: (to fill in during Phase 1, Step 1: which codes count, and whether likelihood-0 codes count)
- Related IDs: FR-2

## D-006: MLflow tracks to a local SQLite file
- Date: 2026-12-03
- Status: decided (supersedes D-004)
- Decision: Tracking URI is always set explicitly to `sqlite:///mlflow.db`. Run commands from the project root. Artifacts still go to `./mlruns`. Both are git-ignored.
- Why: The installed MLflow raises an error for the file store (`./mlruns`), which is in maintenance mode. SQLite is built into Python, needs no server and keeps everything local.
- Alternatives considered: setting `MLFLOW_ALLOW_FILE_STORE=true` to keep the file store (no further updates, and the variable would be needed in every terminal).
- Related IDs: NFR-3

---

## Parking lot
New ideas go here. Only look at them when a phase gate has passed.

-
