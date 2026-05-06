# Multi-stage Dockerfile for Pattern-Eval-System
# Optimized for production deployment on AWS

# Stage 1: Base Python image with system dependencies
FROM python:3.12-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgraphviz-dev \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Stage 2: Dependencies
FROM base as dependencies

WORKDIR /app

# Copy requirements and install Python dependencies.
#
# Install CPU-only torch FIRST from the PyTorch index. The default
# torch wheel pulls ~3.3 GB of CUDA runtime libs (nvidia/*, triton)
# that have no use on CPU-only deployment targets like Fargate.
# Installing the CPU wheel up-front means the >=2.0.0 constraint in
# requirements.txt is already satisfied and pip won't reinstall.
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -r requirements.txt

# Stage 3: Production image
FROM base as production

WORKDIR /app

# Copy installed dependencies from previous stage
COPY --from=dependencies /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=dependencies /usr/local/bin /usr/local/bin

# Copy application code
COPY api/ ./api/
COPY patterns/ ./patterns/
COPY retrieval/ ./retrieval/
COPY composition/ ./composition/
COPY evaluation/ ./evaluation/
COPY interpretability/ ./interpretability/
COPY llm/ ./llm/
COPY dashboard/ ./dashboard/
COPY experiments/ ./experiments/
COPY config/ ./config/
COPY run_full_demo.py .
COPY launch_dashboard.sh .

# Create necessary directories
RUN mkdir -p .llm_cache .test_cache

# Create non-root user for security
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default command: run dashboard
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

# ----------------------------------------------------------------------
# Stage 4: Lite dependencies (no torch / transformer-lens / captum / …)
# ----------------------------------------------------------------------
FROM base as dependencies-lite

WORKDIR /app

COPY requirements-lite.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements-lite.txt

# ----------------------------------------------------------------------
# Stage 5: Lite production image (~1 GB, public dashboard only)
#
# Strips the interpretability stack. Phase 2/3 dashboard pages that
# need torch/transformer-lens/captum are guarded with try/except in
# dashboard/interpretability_app.py, so the main dashboard still loads
# and those pages just report "not available". Build with:
#   docker build --target production-lite -t pattern-eval-system:lite .
# ----------------------------------------------------------------------
FROM base as production-lite

WORKDIR /app

COPY --from=dependencies-lite /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=dependencies-lite /usr/local/bin /usr/local/bin

# interpretability/ is intentionally omitted: its modules import
# torch / transformer-lens / captum, which aren't in the lite image.
COPY api/ ./api/
COPY patterns/ ./patterns/
COPY retrieval/ ./retrieval/
COPY composition/ ./composition/
COPY evaluation/ ./evaluation/
COPY llm/ ./llm/
COPY dashboard/ ./dashboard/
COPY config/ ./config/
COPY launch_dashboard.sh .

RUN mkdir -p .llm_cache && \
    useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
