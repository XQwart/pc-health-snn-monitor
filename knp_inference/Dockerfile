ARG KNP_RUNTIME_IMAGE
FROM ${KNP_RUNTIME_IMAGE:-ghcr.io/r0manb/datacenter-knp-runtime:0.1.2}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY knp_inference/requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY packages/knp_forecast/src/altai_hardware.py \
     packages/knp_forecast/src/m100_hybrid_inputs.py \
     knp_inference/inference_server.py ./

USER 10001:10001
EXPOSE 8001
CMD ["python", "-m", "uvicorn", "inference_server:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
