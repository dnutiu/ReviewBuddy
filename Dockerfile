FROM ghcr.io/astral-sh/uv:0.13.7 AS uv
FROM python:3.15-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 reviewbuddy \
    && useradd --uid 10001 --gid 10001 --create-home reviewbuddy \
    && install -d -o reviewbuddy -g reviewbuddy /data

WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    REVIEWBUDDY_DATA_DIR=/data

COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY README.md ./
COPY src/ src/
COPY skills/reviewbuddy-skills/ skills/reviewbuddy-skills/
RUN uv sync --locked --no-dev --no-editable --no-cache

USER 10001:10001
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD ["/app/.venv/bin/python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('REVIEWBUDDY_PORT', '8000') + '/healthz', timeout=2).close()"]
CMD ["/app/.venv/bin/reviewbuddy"]
