# The ragscope API (POST /search, POST /ask). CPU torch: on Linux, uv.lock resolves the CPU build.
# The image holds code and configs only; corpus, caches and models are mounted (docker-compose.yml).
FROM ghcr.io/astral-sh/uv:0.13.9-python3.11-trixie-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 UV_PYTHON_DOWNLOADS=0
WORKDIR /app
# Dependencies first: this layer is rebuilt only when the lock file changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-editable

# Same Debian and Python as the builder, so the copied virtual environment works.
FROM python:3.11-slim-trixie
RUN useradd --create-home app && mkdir -p /app/cache /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app/.cache
WORKDIR /app
COPY --from=builder /app/.venv ./.venv
COPY configs ./configs
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
CMD ["ragscope", "serve", "--config", "configs/docker/serve.yaml", "--host", "0.0.0.0", \
     "--no-all-models", \
     "--llm-config", "configs/docker/ollama.yaml", \
     "--generator-config", "configs/docker/ollama.yaml", \
     "--generator-config", "configs/docker/vllm.yaml", \
     "--generator-config", "configs/llm/gemini-flash-lite.yaml"]
