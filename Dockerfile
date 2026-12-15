FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PLANZ_API_STATE_DIR=/data/state PLANZ_API_LEDGER_PATH=/data/ledger.jsonl
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY memory_kernel/ memory_kernel/
COPY planz_api/ planz_api/
COPY planz_ingest/ planz_ingest/
COPY planz_recall/ planz_recall/
COPY planz_retrieval/ planz_retrieval/
COPY planz_slotstore/ planz_slotstore/
COPY planz_dedup/ planz_dedup/
COPY planz_retention/ planz_retention/
RUN pip install --disable-pip-version-check --no-cache-dir '.[crypto]' && mkdir /data && chown 10001:10001 /data
WORKDIR /data
USER 10001:10001
EXPOSE 3460
HEALTHCHECK --interval=20s --timeout=5s CMD ["python", "-m", "planz_api", "health"]
CMD ["sh", "-ec", ": \"${PLANZ_LEDGER_KEY:?missing signing key}\" \"${PLANZ_API_TOKEN:?missing API token}\"; exec python -m planz_api serve --host '' --port 3460"]
