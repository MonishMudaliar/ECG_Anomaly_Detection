# Part A: Tools and Engineering

The textbook chapter for Part A of [the learning path](../learning_path.md). About 4–5 hours including exercises.

> **Lean-scope note (2026-12-03):** the project no longer uses pre-commit (A4) or MLflow (A5). Those sections are general knowledge you've already covered. In the project, you run `ruff` and `pytest` by hand, and results go into a CSV in `reports/`.

| Chapter | Topic | Time |
|---|---|---|
| [A1](#a1-git) | Git | 1 h |
| [A2](#a2-virtual-environments-and-uv) | Virtual environments and uv | 45 min |
| [A3](#a3-powershell) | PowerShell | 30 min |
| [A4](#a4-pytest-ruff-and-pre-commit) | pytest, ruff, pre-commit | 1 h |
| [A5](#a5-mlflow) | MLflow | 45 min |
| [Answers](#answers) | Self-check answers | |

## Before you start: make a sandbox

Do every exercise in a throwaway folder, **not in the project**. You can delete it afterwards.

Install uv first (guide Phase 0, Step 0), reopen the terminal, then:

```powershell
mkdir $HOME\Desktop\sandbox
cd $HOME\Desktop\sandbox
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe pytest ruff pre-commit mlflow
```

Create files in VS Code (`code .`), not with `echo ... > file`. In Windows PowerShell, `>` can write an encoding that other tools can't read.

---

## A1. Git

### The idea
Git keeps snapshots of your project. Each snapshot is a **commit**. You can compare commits, go back to one, and see why something changed.

A file moves through three places:

```
working folder  --git add-->  staging area  --git commit-->  history
(what you edit)               (what goes in                  (permanent
                               the next commit)               snapshots)
```

The staging area lets you choose what goes into a commit. If you changed five files for two different reasons, make two commits.

### Daily commands

| Command | What it does |
|---|---|
| `git status` | What changed, what is staged. Run it constantly. |
| `git diff` | Changes not yet staged |
| `git diff --staged` | Changes that will go into the next commit |
| `git add <file>` | Stage one file |
| `git add .` | Stage everything under the current folder |
| `git commit -m "message"` | Save a snapshot |
| `git log --oneline` | History, one line per commit |

New files show as **untracked** until you add them the first time. `git diff` doesn't show untracked files.

### Setting your identity (once)
```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

### `.gitignore`
A list of patterns Git should never track.

```
data/          # a folder and everything in it
*.log          # any file ending in .log
.venv*/        # .venv, .venv-moment, ...
```

`.gitignore` only affects **untracked** files. If you already committed a file, ignoring it later does nothing. Remove it from Git while keeping it on disk with `git rm -r --cached <path>`. The data stays in old commits, which is why you set up `.gitignore` **before** the first `git add .`.

### Undoing things

| Situation | Command | Safe? |
|---|---|---|
| Unstage a file (after your first commit) | `git restore --staged <file>` | Yes |
| Unstage a file (no commits yet) | `git rm --cached <file>` | Yes |
| Throw away edits to a file | `git restore <file>` | **No, edits are lost** |
| Fix the last commit message (not yet pushed) | `git commit --amend -m "new message"` | Mostly |
| Undo a commit by making a new, opposite one | `git revert <hash>` | Yes |

### Branches
A branch is a movable label on a line of commits. Use one to try something without disturbing your working version.

```powershell
git branch                  # list branches; * marks the current one
git switch -c try-denoising # create and switch
git switch master           # go back (yours may be called main)
git merge try-denoising     # bring the work in
```

### Commit messages
Short, in the imperative, saying what changed:

```
Add band-pass filter and train-only normalization
Add bootstrap confidence intervals for AUROC
Fix lead order when loading CSV uploads
```

### Exercise A1
1. In the sandbox, run `git init`.
2. Create `.gitignore` containing `.venv/` and `secret.txt`. Create `secret.txt` and `notes.txt`.
3. Run `git status`. Which files appear?
4. Stage `notes.txt` and commit it.
5. Edit `notes.txt`, run `git diff`, stage it, then run `git diff` and `git diff --staged`. Explain the difference.
6. Unstage it, then commit it again properly.
7. Make a branch, commit a change there, switch back, and confirm the change is gone. Merge it.

### Self-check
1. Why must `data/` be in `.gitignore` before your first `git add .`?
2. How do you undo staging a file?

---

## A2. Virtual environments and uv

### The problem
Python packages are installed *into a Python installation*. If two projects need different versions of `numpy`, one installation can't serve both.

A **virtual environment** is a folder holding its own Python and its own packages. This project uses two:

| Folder | Python | Used for |
|---|---|---|
| `.venv` | 3.12 | Everything except MOMENT |
| `.venv-moment` | 3.11 | MOMENT only, because it needs older libraries |

### What's inside
```
.venv\
  Scripts\python.exe     <- this environment's Python
  Scripts\pytest.exe     <- tools installed into it
  Lib\site-packages\     <- the packages
```

### Running the right Python
Two ways:

```powershell
# 1. Call it directly (what this project does)
.venv\Scripts\python.exe script.py

# 2. Activate it, so "python" means this one until you close the terminal
.venv\Scripts\Activate.ps1
python script.py
```

Not sure which Python you're using? Ask it:

```powershell
python -c "import sys; print(sys.executable)"
```

Prefer `python.exe -m pytest` over a bare `pytest`. `-m` guarantees the tool runs in *that* Python.

### uv
uv is a fast tool that installs Python versions, creates environments and installs packages.

| Command | What it does |
|---|---|
| `uv python install 3.12` | Download that Python |
| `uv venv .venv --python 3.12` | Create an environment |
| `uv pip compile in.in -o out.txt` | Resolve exact versions |
| `uv pip sync --python <python.exe> out.txt` | Make the environment match the file |

### Pinning: `.in` and `.txt`
- `main.in` is **what you want**: `numpy`, `pandas`. You edit this.
- `main.txt` is **what you got**: `numpy==x.y.z` plus every sub-dependency. uv generates this. Don't edit it.

Committing both means someone else (or you, in six months) gets the same versions. That is requirement NFR-3.

`uv pip sync` also **removes** packages that aren't in the file. A package installed by hand will disappear at the next sync.

### Adding a package
1. Add its name to the `.in` file.
2. Re-run `uv pip compile`.
3. Re-run `uv pip sync`.

### Exercise A2
1. In the sandbox, create `req.in` containing one line: `requests`.
2. Compile it to `req.txt` and read the result. Why are there more packages than you asked for?
3. Create a second environment: `uv venv .venv2 --python 3.12`.
4. Sync `req.txt` into `.venv2`.
5. Run `import requests; print(requests.__file__)` with both environments' Pythons. Explain what happens.

### Self-check
1. What's the difference between `main.in` and `main.txt`?
2. Which file do you edit to add a package?
3. How do you find out which Python a command ran under?

---

## A3. PowerShell

### Moving around

| Task | Command (short alias) |
|---|---|
| Where am I? | `Get-Location` (`pwd`) |
| List files | `Get-ChildItem` (`ls`) |
| Include hidden files | `Get-ChildItem -Force` |
| Change folder | `Set-Location` (`cd`) |
| Make folders | `mkdir a, b\c` |
| Does it exist? | `Test-Path <path>` |
| Read a file | `Get-Content <file>` |
| Last 20 lines | `Get-Content <file> -Tail 20` |
| Copy / move | `Copy-Item`, `Move-Item` |
| Delete | `Remove-Item <file>` |
| Delete a folder and contents | `Remove-Item -Recurse -Force <folder>` |

`Remove-Item` does **not** use the Recycle Bin. Run `Get-ChildItem` on the target first.

### Paths
- `.` is the current folder, `..` is the parent, `$HOME` is your user folder.
- Quote paths with spaces: `cd "$HOME\Desktop\Monish\ECG Anomaly"`.
- To run a program in a subfolder, give its path: `.venv\Scripts\python.exe`. For one in the current folder, prefix `.\`.
- **Tab** completes paths. Use it to avoid typos.

### Variables, pipes and exit codes
```powershell
$py = ".venv\Scripts\python.exe"
& $py --version                       # & runs a program stored in a variable

(Get-ChildItem *.txt).Count           # count files
Get-ChildItem | Where-Object Length -gt 1MB | Select-Object Name, Length

$LASTEXITCODE                         # 0 means the last program succeeded
```

### Traps

| Trap | Fix |
|---|---|
| `curl` is an alias for a different command | Type `curl.exe` |
| `&&` is a parse error in Windows PowerShell 5.1 | `cmd1; if ($?) { cmd2 }` |
| "running scripts is disabled" on activation | Call `python.exe` directly |
| Double quotes inside `python -c "..."` break | Use single quotes inside |
| A newly installed tool "is not recognized" | Close and reopen the terminal |

### Exercise A3
1. Create `sandbox\ps\sub folder` and enter it using quotes.
2. Create three `.txt` files in VS Code and count them with one command.
3. Run a Python one-liner that prints `sys.executable`.
4. Run `.venv\Scripts\python.exe -c "raise SystemExit(3)"`, then print `$LASTEXITCODE`.
5. Delete the `ps` folder, listing it first.

### Self-check
1. Why does `curl` behave oddly in PowerShell, and what do you type instead?

---

## A4. pytest, ruff and pre-commit

### Why test?
A bug in preprocessing doesn't crash. It silently produces slightly wrong numbers, and every model result after it is wrong. A test states what must be true and checks it automatically.

### A first test
`temperature.py`:
```python
def c_to_f(celsius):
    return celsius * 9 / 5 + 32
```
`test_temperature.py`:
```python
from temperature import c_to_f


def test_freezing_point():
    assert c_to_f(0) == 32
```
```powershell
.venv\Scripts\python.exe -m pytest -q
```

pytest finds files named `test_*.py` and runs functions named `test_*`. A failing `assert` shows both values.

### Comparing decimals
```python
>>> 0.1 + 0.2 == 0.3
False
```
Computers store decimals approximately. Use:
```python
import pytest

assert 0.1 + 0.2 == pytest.approx(0.3)
assert value == pytest.approx(0.0, abs=1e-3)  # set a tolerance when comparing with 0
```
For arrays, `numpy.testing.assert_allclose(a, b, rtol=..., atol=...)` does the same job.

### Expected errors
```python
def test_rejects_text():
    with pytest.raises(TypeError):
        c_to_f("hot")
```

### Fixtures
A **fixture** prepares something a test needs. The test asks for it by naming it as an argument.

```python
@pytest.fixture
def sample_temps():
    return [-40, 0, 100]


def test_all_finite(sample_temps):
    assert all(c_to_f(t) < 1000 for t in sample_temps)
```

`tmp_path` is built in. It gives each test an empty temporary folder:

```python
def test_roundtrip(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hi")
    assert f.read_text() == "hi"
```

### What makes a good test here
- **Small made-up inputs**, such as a sine wave or random array, so it runs in milliseconds.
- **A property that must hold**: shape unchanged, no NaNs, no patient in two splits.
- Tests that need the real dataset are slow. Keep them few.

### pytest exit codes
`0` all passed, `1` some failed, `5` no tests were found.

### ruff
ruff does two jobs:

| Command | Job |
|---|---|
| `ruff check .` | **Lint**: find likely mistakes (unused import, undefined name) |
| `ruff check --fix .` | Fix the ones that are safe to fix |
| `ruff format .` | **Format**: consistent layout |

Run them from the sandbox as `.venv\Scripts\ruff.exe check .`.

Each lint message has a code, such as `F401` (unused import). `ruff rule F401` explains it.

### pre-commit
Git can run scripts, called **hooks**, before accepting a commit. pre-commit manages them from `.pre-commit-config.yaml`.

```powershell
pre-commit install            # once per repository
pre-commit run --all-files    # run on demand
```

What happens on `git commit`:
1. Hooks run on the staged files.
2. If a hook fails, **the commit doesn't happen**.
3. If a hook *modified* files (formatting), the commit also stops. Run `git add` on them and commit again.

`run --all-files` means all files **Git knows about**. Before your first `git add`, hooks may report "no files to check". Stage your files first.

### Exercise A4
1. Create the two temperature files and run pytest.
2. Break the formula and read the failure output.
3. Add an `f_to_c` function and a round-trip test using `pytest.approx`.
4. Add `import os` without using it. Run `ruff check .`, then `--fix`.
5. Write a `.pre-commit-config.yaml` with the ruff hooks in the sandbox, run `pre-commit install` (use `.venv\Scripts\pre-commit.exe`), write badly formatted code, and try to commit it.

### Self-check
1. Why does pytest exit with code 5 on an empty `tests` folder?
2. What problem does `pytest.approx` solve?

---

## A5. MLflow

### The problem
After thirty training runs you can't remember which settings gave which score. MLflow records every run.

### Vocabulary

| Term | Meaning | Example |
|---|---|---|
| **Experiment** | A group of related runs | `autoencoder` |
| **Run** | One execution | one training with one seed |
| **Param** | An input you chose | `latent_dim=32` |
| **Metric** | A number you measured; can change over steps | `val_loss`, `auroc` |
| **Tag** | A label for organising | `champion=true` |
| **Artifact** | A file produced by the run | a plot, saved weights |
| **Tracking URI** | Where the run records are stored | `sqlite:///mlflow.db` |

### Logging a run
```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("toy")

with mlflow.start_run(run_name="first"):
    mlflow.log_params({"lr": 0.01, "latent_dim": 32})
    for epoch in range(5):
        mlflow.log_metric("loss", 1.0 / (epoch + 1), step=epoch)
    mlflow.set_tag("note", "just practice")

    with open("note.txt", "w") as f:
        f.write("hello")
    mlflow.log_artifact("note.txt")
```
The `with` block closes the run even if your code crashes.

### Viewing
```powershell
.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```
Open http://127.0.0.1:5000. Run the command from the folder that contains `mlflow.db`, or you'll see an empty list. Stop it with Ctrl+C.

**What is SQLite?** A database kept in one ordinary file. Support is built into Python, so there is no server to install. MLflow writes params, metrics and tags to `mlflow.db`, and saves artifact files under `mlruns\`. MLflow's older file store (using `./mlruns` as the tracking URI) is in maintenance mode and raises an error in current versions.

### Searching runs from code
```python
runs = mlflow.search_runs(
    experiment_names=["toy"],
    filter_string="params.latent_dim = '32'",
)
print(runs[["run_id", "params.lr", "metrics.loss"]])
```
Params are stored as **text**, so quote the value. The result is a pandas DataFrame.

### Habits for this project
- Name runs `{model}-{window}-{latent}-{date}`.
- Log the **seed** as a param.
- Log the config file as an artifact.
- Never delete bad runs. They show what you tried.

### Exercise A5
1. Run the script above in the sandbox.
2. Run it twice more with different `latent_dim` values.
3. In the UI, select all three runs, compare them and view the loss curve.
4. Use `search_runs` to find only `latent_dim = 32`.
5. Tag your best run `champion`.

### Self-check
1. What's the difference between a param, a metric and a tag?
2. How would you find all VAE runs with latent size 32?

---

## Answers

Try the questions first.

**A1.1** `git add .` stages everything not ignored. Once committed, the data stays in history even if you ignore it later, making the repository huge and possibly breaking the dataset's terms on redistribution.

**A1.2** `git restore --staged <file>`, or `git rm --cached <file>` if the repository has no commits yet.

**A2.1** `main.in` lists the packages you want. `main.txt` lists the exact versions of them and all their dependencies, generated by uv.

**A2.2** `main.in`, followed by compile and sync.

**A2.3** `python -c "import sys; print(sys.executable)"`, using the same command prefix you ran the program with.

**A3.1** In Windows PowerShell, `curl` is an alias for `Invoke-WebRequest`, which takes different options. Type `curl.exe`.

**A4.1** Code 5 means "no tests collected". pre-commit treats any non-zero code as failure, so the commit is blocked.

**A4.2** Floating-point rounding makes exact equality unreliable. `approx` compares within a tolerance.

**A5.1** A param is a setting you chose, a metric is a measured number (possibly tracked over steps), and a tag is a free label for organising and filtering.

**A5.2** `mlflow.search_runs(experiment_names=["vae"], filter_string="params.latent_dim = '32'")`, assuming your VAE runs are in an experiment called `vae`. You can type the same filter in the UI's search box.

---

## Ready for Building?
You're ready when you can, without looking:
- [x] commit a change and unstage a file
- [x] create an environment and add a package the pinned way
- [x] write a test, run it, and read a failure
- [x] log a run and find it in the MLflow UI

Next: [the implementation guide](../IMPLEMENTATION_GUIDE.md), Phase 1.

## Further reading
- *Pro Git*, chapters 1–3: https://git-scm.com/book
- uv documentation: https://docs.astral.sh/uv/
- pytest "Get Started": https://docs.pytest.org/
- ruff tutorial: https://docs.astral.sh/ruff/
- pre-commit: https://pre-commit.com/
- MLflow tracking: https://mlflow.org/docs/latest/
