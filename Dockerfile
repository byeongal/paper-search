# ── Build stage ──
ARG PYTHON_VERSION=3.12.12
FROM python:${PYTHON_VERSION}-bookworm AS builder

# Install UV
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
ENV UV_HTTP_TIMEOUT=500 \
    UV_INDEX_STRATEGY="unsafe-best-match" \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Install Python Dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project --no-dev

# Copy source code
COPY app/ app/

# ── Runtime stage ──
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

# Create Non-root user
RUN groupadd --gid 1000 app && \
    useradd --uid 1000 --gid 1000 app

# Set environment variables for Python
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Copy Python Dependencies and source code from builder stage
COPY --from=builder --chown=app:app /app/ /app/

USER app

CMD ["uvicorn", "app.main:app",  "--host", "0.0.0.0", "--no-access-log"]