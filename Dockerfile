FROM python:3.15-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock /app/

RUN uv sync --frozen --no-dev --no-install-project

COPY . /app/

RUN uv sync --frozen --no-dev

CMD ["/app/.venv/bin/uvicorn", "agentic_rag.main:app", "--host", "0.0.0.0", "--port", "8000"]