# syntax=docker/dockerfile:1.7
# VeriFact API image (Phase 3, M2). CPU only; builds natively for linux/amd64 and linux/arm64.
#
#   docker compose up --build          (see docker-compose.yml and docs/serving.md)
#
# No model weights are in the image. On first start the server downloads the private model
# bundle (pinned below) and the public e5 / cross-encoder models into HF_HOME, which should
# be a persistent volume, so later starts read them from disk.

# Multi-arch index digest of python:3.12-slim-trixie: the same base on every build until it is bumped on purpose.
ARG PYTHON_IMAGE=python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# ---- build: install the dependencies and the package into a virtualenv ---------------------
FROM ${PYTHON_IMAGE} AS build
# Large wheels (torch is ~200 MB) over a slow link: wait longer per read and retry, instead of failing the build.
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements-api.txt /tmp/requirements-api.txt
# The cache mount keeps downloaded wheels on the build machine between builds, never in a layer.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url "$TORCH_INDEX" "$(grep -E '^torch==' /tmp/requirements-api.txt)" \
 && pip install -r /tmp/requirements-api.txt
COPY pyproject.toml README.md /src/
COPY src /src/src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps /src

# ---- runtime: the virtualenv, two configs, a non-root user -----------------------------------
FROM ${PYTHON_IMAGE}
ARG GIT_SHA=unknown
# The model bundle this image serves: a private Hub repo at a full commit hash (scripts/model_bundle.py).
# The server refuses to start if the revision is not a 40-character commit, so a branch name can't slip in.
ARG BUNDLE_REPO=ritikesh666/verifact-models
ARG BUNDLE_REVISION=c6f0a586962c90632b8580bf1a71a1d69b116841
LABEL org.opencontainers.image.title="verifact-api" \
      org.opencontainers.image.source="https://github.com/the-rogue-developer/verifact" \
      org.opencontainers.image.revision="${GIT_SHA}"

# uid AND gid 10001, both fixed: on the server the check log's db_password file is owned by group 10001
# (mode 440), so the API reads it through its group (docs/deploy.md, step 12).
RUN groupadd --gid 10001 verifact \
 && useradd --create-home --uid 10001 --gid 10001 --shell /usr/sbin/nologin verifact \
 && mkdir -p /data/hf && chown verifact:verifact /data/hf
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY configs/serving.yaml configs/pipeline.yaml /app/configs/

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/data/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    GIT_SHA=${GIT_SHA} \
    VERIFACT_IMAGE_SET="serving.bundle.repo_id=${BUNDLE_REPO};serving.bundle.revision=${BUNDLE_REVISION}"

USER verifact
EXPOSE 8000
# /health is 503 while the models load (first start: downloads), 200 once they're ready. A server that
# can't load its models exits (exit_on_load_failure), and the restart policy starts it again.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20m --start-interval=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status != 200)"]
# One process: the models are loaded once and requests share them; concurrency is bounded inside
# the app (serving.max_concurrent_inference). More uvicorn workers would load every model again.
CMD ["uvicorn", "verifact.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
