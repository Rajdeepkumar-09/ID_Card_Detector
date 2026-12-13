FROM python:3.10-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/cache EASYOCR_MODULE_PATH=/cache/easyocr \
    YOLO_CONFIG_DIR=/cache/ultralytics MPLCONFIGDIR=/cache/matplotlib
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-inference.lock ./
RUN python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-inference.lock && \
    python -m pip check
COPY verification.py batch_inference.py extract.py ./
COPY runs/detect/ID_Card_Detection/multi_class_final_small/weights/best.pt ./runs/detect/ID_Card_Detection/multi_class_final_small/weights/best.pt
COPY runs/detect/Card_Locator/locator_v8n-2/weights/best.pt ./runs/detect/Card_Locator/locator_v8n-2/weights/best.pt
COPY runs/detect/Card_Locator/locator_v8n-2/weights/best.pt ./runs/detect/Card_Locator/locator_v8n-2/weights/best.pt
COPY runs/detect/Card_Locator/locator_v8n-2/weights/best.pt ./runs/detect/Card_Locator/locator_v8n-2/weights/best.pt
ENV TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor TRITON_CACHE_DIR=/cache/triton
ENTRYPOINT ["python", "batch_inference.py"]
