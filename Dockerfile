# GameMind AI: Streamlit app with the prebuilt game database.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GAMEMIND_DB_PATH=/data/gamemind.sqlite3 \
    GAMEMIND_CHROMA_PATH=/app/chroma_db

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt \
 && useradd --create-home --uid 1000 gamemind \
 && mkdir -p /data \
 && chown gamemind /data /app

USER gamemind
# Download the embedding model (all-MiniLM-L6-v2) at build time, so the first question is fast.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction as E; E()(['warm up'])"

COPY --chown=gamemind . .

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).read() != b'ok')"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
