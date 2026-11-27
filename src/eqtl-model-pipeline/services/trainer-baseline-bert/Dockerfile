FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /workspace/services/trainer-baseline-bert
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/workspace/services/trainer-baseline-bert/src
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PIP_DEFAULT_TIMEOUT=180
ENV PIP_RETRIES=10
ENV PIP_CONFIG_FILE=/dev/null
ENV PIP_REQUIRE_HASHES=0

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --prefer-binary -r requirements.txt

COPY . .

CMD ["python", "-u", "train.py", "--config", "/workspace/configs/pipeline.yaml", "--model", "baseline_bert"]
