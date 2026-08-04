FROM python:3.11-slim

# System deps for PDF/DOCX/OCR parsing. Mirrors apt.txt.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    poppler-utils \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# HuggingFace Spaces requires a non-root user with uid 1000.
RUN useradd -m -u 1000 user

# Create the workdir *as root and chown it* before switching users. WORKDIR
# creates missing directories owned by root even when USER is already set, so
# relying on it leaves /home/user/app unwritable by `user`. api/server.py
# creates docDB/, inbox/, outputs/errors/ at import time, so an unwritable
# workdir crashes the process before uvicorn can bind the port.
RUN mkdir -p /home/user/app && chown -R user:user /home/user

USER user
ENV PATH="/home/user/.local/bin:$PATH"
ENV HOME=/home/user
WORKDIR /home/user/app

# Install Python deps first (better Docker layer caching).
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Bake the sentence-transformers model into the image.
#
# api/server.py calls get_embedding_model() at module import, so without this
# the ~90MB model downloads from HuggingFace during startup, before uvicorn
# binds the port. That risks tripping the platform's startup timeout on a cold
# boot and makes every restart depend on hf.co being reachable. Downloading at
# build time makes startup deterministic and offline-safe.
ENV HF_HOME=/home/user/.cache/huggingface
ENV SENTENCE_TRANSFORMERS_HOME=/home/user/.cache/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Chroma's telemetry client errors on every init due to a posthog version skew.
# Disabled in the image so deploy logs stay readable.
ENV ANONYMIZED_TELEMETRY=False
ENV CHROMA_TELEMETRY=False

# Copy the rest of the backend.
COPY --chown=user . .

# HF Spaces expects 7860. Railway/Fly/Render inject $PORT instead, so default
# to 7860 but honour PORT when set. Shell-form CMD is required for the variable
# to expand — exec form would pass the literal string "${PORT:-7860}".
ENV PORT=7860
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','7860')+'/health', timeout=4)" || exit 1

CMD uvicorn api.server:app --host 0.0.0.0 --port ${PORT:-7860}
