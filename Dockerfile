FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PLAYWRIGHT_BROWSERS_PATH=/opt/browsers \
    OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 \
    && pip install --no-cache-dir -r requirements.txt \
    && python -m playwright install --with-deps --only-shell chromium \
    && chmod -R a+rX /opt/browsers \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home appuser

COPY engine/ engine/
RUN python -m engine.rerank && chmod -R a+rX models
COPY render_app.py .
USER appuser
EXPOSE 10000
CMD ["sh", "-c", "exec python -m uvicorn render_app:app --host 0.0.0.0 --port ${PORT:-10000} --no-access-log --workers 1"]
