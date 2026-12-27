# Phase 0: Setup

## The story
> "Before any analysis I made the project reproducible: one environment with exact versions, version control, and a download script that verifies every file. Someone else can clone the repo and rebuild everything with a few commands."

## What was done
1. One virtual environment (Python 3.12) built with uv from a pinned `requirements.txt`.
2. Git from the start, with `data/` and `.venv` ignored; the small final weights are tracked.
3. `src/download.py`: gets 43,600 files from PhysioNet's public storage, checks each SHA-256 checksum, and can resume.
4. pytest for tests and ruff for code quality.
5. Structure: notebooks tell the story, `src/` does the work.

## Problems and fixes
| Problem | Fix |
|---|---|
| The full download is 1.8 GB and includes 500 Hz data that is not needed | Fetch only the 100 Hz files in parallel: about 550 MB in 6 minutes |
| Work on several devices | A progress file and session log in Git; data is rebuilt from scripts |
| CPU training too slow for comparing settings | Installed the CUDA build of PyTorch: about 2 s per epoch instead of 13 to 16 |

## Questions

**Why pin versions?**
Libraries change behaviour between versions. Exact versions give everyone the same environment, and so the same results.

**What is the difference between `requirements.in` and `requirements.txt`?**
The first lists what I asked for. The second is generated and lists the exact version of everything, including dependencies.

**Why is the data not in Git?**
It is large, it does not change, and it can be downloaded again. Git is for code and small results. For health data, keeping it out of Git is also a good privacy habit.

**Why verify checksums?**
A cut-off or damaged file can load without an error and quietly spoil results.

**Why put code in `src/` and not only in notebooks?**
Code in `src/` can be tested and reused. Notebooks can be run out of order, and copied cells drift apart.

**What did you test?**
The things that would silently ruin results: labels, no patient in two splits, the test-fold guard, the filter's behaviour, metrics against hand-worked examples, and the conformal false-alarm rate by simulation. 60 tests in all.

## Weak spots
- There is no automatic test run on each push (continuous integration). It would be a sensible next step.
- GPU results can differ slightly between runs, even with a fixed seed.
