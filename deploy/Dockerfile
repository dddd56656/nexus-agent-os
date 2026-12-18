FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md LICENSE ./
COPY nexus ./nexus
COPY workflows ./workflows
COPY data ./data
COPY deploy ./deploy

RUN pip install --no-cache-dir "pypdf>=4.0"

EXPOSE 8780
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8780/health').read()"

CMD ["python", "-m", "nexus.cli", "--db", "/data/nexus_state.db", "serve", "--host", "0.0.0.0", "--port", "8780"]
