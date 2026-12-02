# Group-67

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
| `server_Dockerfile`, `compose.yaml` | Containerised Jupyter development environment |

## Getting started

All code runs inside a Docker container based on `quay.io/jupyter/scipy-notebook`.
This gives every developer the same environment and keeps large build artifacts out
of the repository.

### Prerequisites

- Docker with Docker Compose

### Setup

1. Copy `.env.example` to `.env` and set `JUPYTER_PASSWORD`.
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

## TODO

- [ ] Fix the data pipeline.
- [ ] Add feature engineering for the `timestamp` column, which is currently unused.
- [ ] Improve the three models, or select more suitable models.
- [ ] Implement a basic terminal-based UI and integrate it with the pipeline and models.
- [ ] Dockerize the individual Python files.
- [ ] Reorganise the directory structure so the Jupyter and development layouts match.
