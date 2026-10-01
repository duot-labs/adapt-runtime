# Multi-stage production Dockerfile for adapt-runtime
FROM python:3.11-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY adapt_runtime ./adapt_runtime

RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.11-slim as final

WORKDIR /app

# Copy installed site-packages and binaries
COPY --from=builder /install /usr/local

COPY adapt_runtime ./adapt_runtime

# Security: Create non-root user
RUN useradd -m -u 1000 adaptuser && \
    chown -R adaptuser:adaptuser /app
USER adaptuser

EXPOSE 8000

ENV PYTHONUNBUFFERED=1

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1

ENTRYPOINT ["adapt-runtime", "server", "start", "--host", "0.0.0.0", "--port", "8000"]
