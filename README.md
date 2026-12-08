# Group-67
Members: Krittitee, Louis and Jincheng
Group-67EDA.iypnb --> Krittitee
EGT309 project repository. The project predicts machine maintenance requirements
(`maintenance_required`) from sensor readings in `data/proj_machine_readings.csv`,
comparing Logistic Regression, Random Forest and XGBoost models.

## Repository structure

| Path | Contents |
| --- | --- |
| `src/Group67_EDA.ipynb` | Exploratory data analysis notebook |
| `src/data_pipeline.py` | Data loading, cleaning, feature selection and train/test split |
| `src/train_*.py` | Model definitions and training |
| `src/utils.py` | Shared constants and model evaluation |
| `src/ui.py`, `src/main.py` | Terminal user interface (work in progress) |
| `data/` | Raw dataset |
| `saved_model/` | Saved model output |
| `prompts/` | Log of every prompt given to Claude Code, one file per developer |
| `CLAUDE.md`, `.claude/` | Claude Code project instructions, settings and prompt-log hook |
| `server_Dockerfile`, `compose.yaml` | Containerised Jupyter development environment |

## Getting started

All code runs inside a Docker container based on `quay.io/jupyter/scipy-notebook`.
This gives every developer the same environment and keeps large build artifacts out
of the repository.

### Prerequisites

- Docker with Docker Compose

### Setup

1. Copy `.env.example` to `.env`. Set `JUPYTER_PASSWORD`, and set
   `PROMPT_LOG_DEVELOPER` to your git `user.name` (see [Prompt log](#prompt-log)).
2. Build and start the container:

   ```sh
   docker compose up -d --build
   ```

3. Open <http://localhost:8888> and log in with the password from your `.env`.

The whole repository is mounted at `/home/jovyan/work`, so changes made on the host
appear in the container immediately, and vice versa.

### Rebuilding

Python dependencies in `server_requirements.txt` are installed when the image is
built. After changing that file or `server_Dockerfile`, rebuild:

```sh
docker compose up -d --build
```

## Usage

Run the EDA notebook `src/Group67_EDA.ipynb` from JupyterLab.

Scripts are run from the repository root inside the container, for example from a
JupyterLab terminal (**File → New → Terminal**):

```sh
python src/main.py
```

To retrain every model and rebuild every report (per-model reports in `docs/<Model>/`
and the comparison in `docs/Model_Comparison/`) in one go:

```sh
python run.py                 # add --skip-train to reuse the saved models, --dry-run to list the steps
```

## Development

**Run code in the container, not locally.** When VS Code or another editor asks for
a kernel, choose **Existing Jupyter Server** and enter `http://localhost:8888`, not a
local Python interpreter. Code can run locally, but results may differ from the
shared environment and this is not supported.

### Claude Code in the container

The image includes Claude Code, Anthropic's AI coding assistant.
To use it, open a JupyterLab terminal and run `claude`. The first run asks you to log
in; the login is stored in the `claude-config` Docker volume and persists across
restarts (`docker compose down -v` deletes it).

Notes:

- Claude Code edits notebook files on disk. Reload a notebook in JupyterLab after
  Claude changes it, and avoid editing the same notebook in the browser at the
  same time.
- Prefer committing from the host so commits carry your git identity.

### Prompt log

For traceability, every prompt given to Claude Code in this repository is recorded in
`prompts/<developer>.jsonl` and committed with the code it produced. This is
automatic: a `UserPromptSubmit` hook in `.claude/settings.json` runs
`.claude/prompt_log.py` on each prompt, on the host and in the container. For how the
pipeline works inside (prompt cleaning, redaction, backfill de-duplication, failure
behaviour), see [docs/prompt_log.md](docs/prompt_log.md).

Each line is one JSON record:

```json
{"timestamp": "2026-12-03T07:02:44+00:00", "developer": "3slicesofpi", "branch": "new_branch", "commit": "d5070bf", "session_id": "a25594ea-...", "source": "hook", "prompt": "..."}
```

| Field | Meaning |
| --- | --- |
| `timestamp` | When the prompt was submitted (UTC) |
| `developer` | `PROMPT_LOG_DEVELOPER` if set, otherwise git `user.name` |
| `branch`, `commit` | Branch and `HEAD` commit the prompt was given against |
| `session_id` | Claude Code session, for matching prompts to a conversation |
| `source` | `hook` (recorded live) or `backfill` (recovered from old transcripts) |
| `prompt` | The prompt as typed. IDE context Claude Code adds is removed. |

Only prompts are recorded, not Claude's replies or actions. Prompts given in other
tools are out of scope for now.

**What developers need to do**

- **First time Claude Code opens the repo**, it asks you to trust the project's
  hooks. Accept, otherwise nothing is recorded. Python must be on your `PATH` on the
  host (the container already has it).
- **In the container**, git has no `user.name`, so set `PROMPT_LOG_DEVELOPER` in
  `.env` to the same name you commit with, then run `docker compose up -d`.
- **Commit your `prompts/` file** along with the changes the prompts produced.
- **Never put secrets in a prompt.** `CLAUDE.md` tells Claude to replace any secret it
  sees in a prompt with `[REDACTED]` in the log and warn you, but treat any secret you
  pasted as exposed and rotate it. Check your log before committing.
- **Do not edit or delete log records**, except to redact secrets.

**Recovering earlier prompts.** Prompts from before the hook existed can be imported
from Claude Code's local transcripts, once per developer, from the repository root:

```sh
python .claude/prompt_log.py backfill
```

This reads this repository's transcripts from `~/.claude/projects/` (or
`$CLAUDE_CONFIG_DIR` in the container) and skips prompts already logged, so it is safe
to run more than once. Run it both on the host and in the container if you used Claude
Code in both. Claude Code deletes transcripts after 30 days by default, so do this
soon.

## TODO

- [ ] Fix the data pipeline.
- [ ] Improve the three models, or select more suitable models.
- [ ] Implement a basic terminal-based UI and integrate it with the pipeline and models.
- [ ] Dockerize the individual Python files.
- [ ] Reorganise the directory structure so the Jupyter and development layouts match.
