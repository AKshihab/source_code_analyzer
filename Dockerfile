# Source Code Analyzer: chat with a GitHub repository's code (Flask + LangChain + Chroma)
#
# ---------------------------------------------------------------------------
# Docker commands (run them in the project folder)
# ---------------------------------------------------------------------------
# Build the image:
#   docker build -t source-code-analyzer .
#
# Run it (PowerShell). .env is mounted read-only, so your API keys are never
# copied into the image:
#   docker run -d --name code-analyzer -p 8000:8000 `
#     -v "${PWD}/.env:/app/.env:ro" `
#     source-code-analyzer
#
# Same thing in Git Bash / Linux / macOS:
#   docker run -d --name code-analyzer -p 8000:8000 \
#     -v "$(pwd)/.env:/app/.env:ro" \
#     source-code-analyzer
#
# Then open http://localhost:8000
#
# Keep repos indexed from the web page after the container is removed
# (add these to the run command):
#     -v "${PWD}/repos:/app/repos" -v "${PWD}/indexes:/app/indexes"
#
# Rebuild the default index (repo_index) inside the running container:
#   docker exec -it code-analyzer python store_index.py
#   docker restart code-analyzer
#
# Logs, stop, start, remove:
#   docker logs -f code-analyzer
#   docker stop code-analyzer
#   docker start code-analyzer
#   docker rm -f code-analyzer
# ---------------------------------------------------------------------------

FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANONYMIZED_TELEMETRY=False

# git is needed to clone repositories from the /chatbot route
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so this layer is cached between code changes.
# requirements.txt ends with "-e .", which needs setup.py and src/.
# numpy<2 and pydantic<2 keep chromadb 0.4.4 and langchain 0.0.249 working.
# chroma-hnswlib (needed by chromadb) is compiled from source, so a C++
# compiler is installed for this step and removed again to keep the image small.
COPY requirements.txt setup.py ./
COPY src ./src
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && pip install --upgrade pip \
    && pip install -r requirements.txt "numpy<2" "pydantic<2" gunicorn \
    && apt-get purge -y build-essential \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# Application code, templates, static files and the prebuilt repo_index
COPY . .

EXPOSE 8000

# One worker: the app keeps the active repository's chain in memory.
# Long timeout: indexing a new repository can take a few minutes.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "600", "app:app"]
