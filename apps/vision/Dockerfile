# Sortis edge vision app. Models are baked into the image, so the site keeps
# working with no internet link once the image is on it.
FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# YOLOX models (Apache-2.0, Megvii). v1 uses nano, v2 uses tiny.
ADD https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx /models/yolox_nano.onnx
ADD https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx /models/yolox_tiny.onnx

COPY src/app.py .
ENV MODEL_DIR=/models PYTHONUNBUFFERED=1
EXPOSE 8080
CMD ["python", "app.py"]
