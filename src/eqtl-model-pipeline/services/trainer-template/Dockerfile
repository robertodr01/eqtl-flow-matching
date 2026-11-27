FROM python:3.12-slim

WORKDIR /workspace/services/trainer-__MODEL_KEY__
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/workspace/services/trainer-__MODEL_KEY__/src
ENV PIP_CONFIG_FILE=/dev/null
ENV PIP_REQUIRE_HASHES=0

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "-u", "train.py", "--config", "/workspace/configs/pipeline.yaml", "--model", "__MODEL_KEY__"]
