# Deployment image: runs the whole pipeline (train -> reports -> comparison) with no Jupyter.
#   docker compose run --rm --build pipeline          # everything
#   docker compose run --rm pipeline --skip-train     # reuse the saved models
# The code and data are copied in, so the image runs on its own. compose.yaml mounts
# saved_model/ and docs/ so the models and reports it writes appear on the host.
FROM python:3.15-slim

# No .pyc files in the image; print progress immediately; draw figures without a display.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Dependencies first, so editing the code does not reinstall them.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY run.py run.sh ./
COPY src/ src/
COPY data/ data/
COPY saved_model/ saved_model/

# Run as an unprivileged user that owns the output folders.
RUN useradd --create-home pipeline \
 && mkdir -p docs \
 && chown pipeline docs saved_model
USER pipeline

ENTRYPOINT ["bash", "run.sh"]
