# Dockerfile untuk Streamlit inferensi CLIP Perahu Sultra
# Catatan: build ini mengunduh bobot model dari Hugging Face saat build (prefetch).
# Pastikan akses internet tersedia saat build.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache \
    TRANSFORMERS_CACHE=/opt/hf-cache \
    MODEL_PROFILE=research

WORKDIR /app

# System deps minimal (Pillow/HEIF runtime may need libheif; pillow-heif wheels usually bundle it)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU torch first for smaller image; adjust if you need CUDA.
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY . .

# Prefetch model weights (default research). Set build arg to change.
ARG PREFETCH_PROFILE=research
RUN python scripts/prefetch_model.py --profile ${PREFETCH_PROFILE}

# Build text embedding artifact inside image (no private data needed)
RUN python scripts/build_class_embeddings.py --profile ${PREFETCH_PROFILE}

# Non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app /opt/hf-cache
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health').read()" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
