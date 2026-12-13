FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install lightweight CPU-only PyTorch for zero-GPU FakeTensor tracing
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md LICENSE AGENTS.md SKILL.md ./
COPY src ./src
COPY web ./web
COPY docs ./docs
COPY examples ./examples

RUN pip install .

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=3)" || exit 1

CMD ["gpudyno", "api", "--host", "0.0.0.0", "--port", "8787"]
