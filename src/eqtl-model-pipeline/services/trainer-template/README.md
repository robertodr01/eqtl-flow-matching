# Trainer Template

This directory is the reference template for new model-specific training services.

Copy it manually or use:

```bash
python3 scripts/bootstrap_trainer.py --model-key my_model
```

The bootstrap script will:

- create `services/trainer-my-model/`
- create `configs/models/my_model.yaml`
- replace template placeholders in file contents
- rename the Python package under `src/`

After bootstrapping, you still need to:

1. Implement the real training logic in `train.py` and the package under `src/`.
2. Register the new model in `configs/pipeline.yaml`.
3. Add the Compose service to `docker-compose.yml`.
4. Install the real dependencies in `requirements.txt`.

Recommended `configs/pipeline.yaml` entry:

```yaml
models:
  my_model:
    service: trainer_my_model
    model_family: my_model
    config_path: /workspace/configs/models/my_model.yaml
```

Recommended `docker-compose.yml` entry:

```yaml
trainer_my_model:
  build:
    context: ./services/trainer-my-model
    dockerfile: Dockerfile
  volumes:
    - ./configs:/workspace/configs
    - ./data:/workspace/data
    - ./artifacts:/workspace/artifacts
    - ./services/trainer-my-model:/workspace/services/trainer-my-model
  working_dir: /workspace/services/trainer-my-model
  profiles: ["trainers"]
```
