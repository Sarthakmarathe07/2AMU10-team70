# 2AMU10 Foundations of AI — Team 70

Our agents for the **Competitive Sudoku** assignments of 2AMU10 Foundations of AI (TU/e).

## Team

## Assignments

| Folder | Assignment | Status |
|--------|------------|--------|
| `team70_A0/` | A0 – Trial (copy of `naive_player`) | ✅ Submitted, passed Momotor |
| `team70_A1/` | A1 | ⏳ To do |
| `team70_A2/` | A2 | ⏳ To do |

Everything else in this repo (`simulate_game.py`, `naive_player/`, `random_player/`, etc.) is the course-supplied code bundle. See `README.txt` for the course's own documentation.

## Setup

The grading server runs **Python 3.10.9**, so we use exactly that version and avoid features from newer Python releases.

Requires [uv](https://docs.astral.sh/uv/) and [Git](https://git-scm.com/).

Clone the repo (green **Code** button on GitHub), then inside the cloned folder:

```bash
uv venv --python 3.10.9
```

Activate the environment:

- **Windows (PowerShell):** `.venv\Scripts\activate`
- **macOS / Linux:** `source .venv/bin/activate`

In VS Code: `Ctrl/Cmd+Shift+P` → **Python: Select Interpreter** → pick `.venv`.

> **Note:** The course bundle is OS-specific (it contains a compiled sudoku solver). This repo was set up from the **Windows** bundle. On macOS or Linux, if `--check` fails, download your OS's bundle from Canvas and copy its solver files over the ones in this repo (don't commit them).

Check that everything works:

```bash
python simulate_game.py --check
```

## Running games

```bash
python simulate_game.py --help                                 # all options
python simulate_game.py --first=team70_A1 --second=random_player
python simulate_game.py --first=team70_A1 --warm-up --time 1   # Windows: use --warm-up
```

On Windows, starting a player process is slow, so without `--warm-up` the first move can time out.

## Submitting

Each submission is a zip of the **folder itself** (not just its contents), e.g. `team70_A1.zip` containing `team70_A1/sudokuai.py`, ...

Use `tar`, not PowerShell's `Compress-Archive`. Older PowerShell versions write backslashes into zip paths, which the Linux grading server doesn't unpack correctly.

```bash
# remove the cache first (Windows: Remove-Item -Recurse -Force team70_A1\__pycache__)
rm -rf team70_A1/__pycache__
tar -a -c -f team70_A1.zip team70_A1     # Windows
zip -r team70_A1.zip team70_A1           # macOS / Linux
```

One team member uploads the zip to the assignment on Canvas, and Momotor checks it automatically.

## Workflow

- Pull before you start: `git pull`
- Commit small, descriptive changes: `git commit -m "A1: add minimax with alpha-beta"`
- Push when done: `git push`
- Never commit `.venv/`, `__pycache__/` or submission zips (already in `.gitignore`).
