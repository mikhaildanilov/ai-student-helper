FROM ghcr.io/astral-sh/uv:0.13.16 AS uv-bin

FROM python:3.12.3-slim-bookworm AS builder
COPY --from=uv-bin /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --python /usr/local/bin/python3.12
COPY src ./src
COPY alembic ./alembic
COPY alembic.ini ./
COPY prompts ./prompts
RUN uv sync --frozen --no-dev --python /usr/local/bin/python3.12

FROM python:3.12.3-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    VIRTUAL_ENV="/app/.venv"
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src /app/src
COPY --from=builder /app/alembic /app/alembic
COPY --from=builder /app/alembic.ini /app/alembic.ini
COPY --from=builder /app/prompts /app/prompts
COPY --from=builder /app/README.md /app/README.md
COPY certs/russian_trusted_root_ca.cer /app/certs/russian_trusted_root_ca.cer
COPY docker/dagster/dagster.yaml /app/dagster_home/dagster.yaml
RUN mkdir -p /app/artifacts \
    && chown -R app:app /app
USER app
CMD ["api"]
