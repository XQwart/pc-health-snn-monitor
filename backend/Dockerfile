FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app/backend
COPY packages/telemetry_importer /app/packages/telemetry_importer
COPY packages/realtime_features /app/packages/realtime_features
COPY tools/recording/linux_telemetry_inventory_v0.7.0 /app/tools/recording/linux_telemetry_inventory_v0.7.0
COPY unified_format /app/unified_format
COPY backend/requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app
COPY data/demo /app/data/demo
COPY frontend /app/frontend
RUN install -d -o 10001 -g 10001 data/uploads logs

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
