# Production image: pinned interpreter + pinned dependency, no network needed at run time.
FROM python:3.12.3-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY tests ./tests

# Default: full end-to-end demo (data -> fit -> evaluate -> benchmark -> report), ~15 s on 1 CPU.
CMD ["python", "-m", "illiq.demo", "--seeds", "5", "--out", "results"]
