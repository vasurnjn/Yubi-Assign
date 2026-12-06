FROM python:3.13.2-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    YUBIGUARD_DB_PATH=/app/data/yubiguard.db

WORKDIR /app

COPY requirements.txt requirements.lock.txt ./
RUN pip install --no-cache-dir -r requirements.lock.txt

COPY config/ config/
COPY src/ src/
COPY scripts/ scripts/
COPY data/ data/
COPY run.py pyproject.toml README.md ./

EXPOSE 8000 8501

CMD ["python", "-m", "yubi_guard", "--host", "0.0.0.0"]
