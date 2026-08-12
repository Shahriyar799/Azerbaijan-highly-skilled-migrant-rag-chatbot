# syntax=docker/dockerfile:1.7

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=20 \
    TMPDIR=/var/tmp/pip-tmp \
    PYTHONPATH=/app

WORKDIR /app

RUN mkdir -p /var/tmp/pip-tmp \
    && chmod 1777 /var/tmp/pip-tmp

COPY requirements.txt requirements-vector.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --prefer-binary --retries 20 --timeout 300 -r requirements.txt \
    && python -m pip install --prefer-binary --retries 20 --timeout 300 \
        --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 \
    && python -m pip install --prefer-binary --retries 20 --timeout 300 sentence-transformers==5.6.0

COPY app ./app
COPY scripts ./scripts
COPY gradio ./gradio


RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 5050

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5050/health', timeout=3)" || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5050"]
