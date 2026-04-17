# ── Stage 1: builder ─────────────────────────────────────────
FROM python:3.12-slim AS builder
WORKDIR /build
RUN pip install --upgrade pip --quiet
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runner ──────────────────────────────────────────
FROM python:3.12-slim AS runner
WORKDIR /app

# Non-root user for security
RUN addgroup --system app && adduser --system --ingroup app app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy only app files (not venv, .git, etc.)
COPY --chown=app:app main.py .
COPY --chown=app:app static/ static/

USER app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')" || exit 1

CMD ["sh", "-c", "python -m uvicorn main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
