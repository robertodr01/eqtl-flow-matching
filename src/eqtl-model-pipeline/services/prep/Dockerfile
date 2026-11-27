FROM python:3.12-slim

WORKDIR /workspace/services/prep

ENV PYTHONUNBUFFERED=1
ENV TERM=xterm-256color
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PIP_DEFAULT_TIMEOUT=180
ENV PIP_RETRIES=10
ENV PIP_CONFIG_FILE=/dev/null
ENV PIP_REQUIRE_HASHES=0

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --prefer-binary -r requirements.txt

COPY . .

RUN chmod +x run_all.sh docker-entrypoint.sh

EXPOSE 8888

CMD ["bash", "docker-entrypoint.sh"]
