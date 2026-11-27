# Training Pipeline Guide

This document defines the configuration and service conventions for the multi-container training pipeline.

The goal is to keep:

- one shared orchestration layer for data preparation, outputs, and run metadata
- one independent training service per model
- one model-specific configuration file per trainer
- one scalable orchestration pattern that does not need custom logic for every new model

## Required Shared Configuration

The root pipeline configuration is [configs/pipeline.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/pipeline.yaml:1).

This file is mandatory. It is the source of truth for the orchestration layer and must remain small and shared.

It should contain only cross-model concerns:

- `pipeline.default_model`
  The model key used when the orchestrator runs without `--model`.
- `pipeline.run_name`
  A human-readable run label used in artifact naming and tracking.
- `pipeline.seed`
  The default run seed passed into trainers.
- `prep.service`
  The one-shot Docker Compose service that prepares the dataset.
- `prep.config_path`
  The prep YAML used to build the dataset and define split rules.
- `prep.dataset_ready_marker`
  Marker file checked by the orchestrator before skipping prep.
- `data.*`
  Shared prepared dataset paths and common semantic fields such as target and split column.
- `outputs.*`
  Shared artifact roots for model files, results, and cache.
- `tracking.*`
  Shared experiment tracking settings such as W&B enablement, project, entity, and tags.
- `models.<model_key>.service`
  The Docker Compose service name for that model.
- `models.<model_key>.model_family`
  A stable family identifier for manifests and tooling.
- `models.<model_key>.config_path`
  The model-specific YAML file to load inside the trainer container.

What should not live in `configs/pipeline.yaml`:

- model architecture details
- optimizer hyperparameters
- sweep spaces
- stage-specific training knobs
- framework-specific options

Those belong in per-model config files.

## Required Prep Configuration

The prep stage currently uses [configs/prep/eda.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/prep/eda.yaml:1).

This file is also mandatory because trainers inherit data assumptions from it.

It defines:

- raw and processed data locations
- reference FASTA and GTEx input paths
- split rules
- sequence window size
- any filtering used to build the training dataset

Every trainer should assume that the prepared dataset matches the schema produced by the prep service. If a model requires a different prepared dataset schema, create a separate prep config and wire it through `prep.config_path`.

## Per-Model Configuration Files

Model-specific configs live under [configs/models](/Users/roberto/Developer/eqtl-model-pipeline/configs/models:1).

Current examples:

- [configs/models/cnn.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/models/cnn.yaml:1)
- [configs/models/cnn_stage2.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/models/cnn_stage2.yaml:1)
- [configs/models/bert_stage1.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/models/bert_stage1.yaml:1)
- [configs/models/baseline_cnn.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/models/baseline_cnn.yaml:1)
- [configs/models/baseline_cnn_stage2.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/models/baseline_cnn_stage2.yaml:1)
- [configs/models/baseline_bert.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/models/baseline_bert.yaml:1)
- [configs/models/baseline_bert_stage2.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/models/baseline_bert_stage2.yaml:1)

This directory is the canonical location for any additional trainer configuration.

Recommended naming:

- `configs/models/<model_key>.yaml` for the main runnable config
- `configs/models/<model_key>_<stage>.yaml` for alternate stages or fine-tuning configs
- `configs/models/<model_key>_<variant>.yaml` for ablations or runtime variants

Each per-model config should contain only model-owned concerns. The exact schema can differ across model families, but the expectation is:

- `runtime`
  Optional model-run metadata such as `device` or `stage_name`.
- `data`
  Model-specific data options, for example `standardize_beta`.
- `model`
  Architecture parameters. For the current staged eQTL models this includes the shared sequence encoder settings, scalar covariate toggles, mixture-head dimensions, and the optional hashed `gene_id` embedding (`use_gene_id_embedding`, `gene_hash_buckets`, `gene_embedding_dim`).
- `training`
  Optimizer, schedule, early stopping, stage behavior, checkpoint semantics.
- `search`
  Sweep configuration for this specific model.

The orchestrator should never need to know the internals of these sections. It should only pass the config path to the correct container and let the trainer build its own native config.

## Runtime Inputs Passed To The Model

The cleaned CNN and BERT trainers now pass only the tensors required by the formulation in `conditional_eqtl_report.pdf`.

Stage 1, Stage 2, and Stage 3 model forward passes receive:

- `ref_sequence`
- `alt_sequence`
- `ref_idx`
- `alt_abs_idx`
- `tss_distance_feat`
- `maf_feat`

Stage 2 and Stage 3 additionally receive:

- `condition_idx`
- `alt_idx`

The training loss additionally consumes:

- `beta`
- `beta_original`
- `beta_se`
- `beta_se_original`
- `weight`

When `use_gene_id_embedding=true`, `gene_hash_idx` is derived from the existing prepared `gene_id` column at load time, so no separate dataset regeneration is required to activate the gene embedding. `ma_count` and `ma_samples` are deliberately kept out of the model inputs because the report treats them as discovery-side association statistics rather than deployment covariates.

The same requirement applies to single-locus inference: if a checkpoint enables `use_gene_id_embedding`, `src/<package>/infer.py` must receive a `gene_id` value so it can derive the matching `gene_hash_idx`.

## Baseline Gaussian Trainers

The `baseline_cnn_stage1`/`baseline_cnn_stage2` and `baseline_bert_stage1`/`baseline_bert_stage2` model keys implement `Baseline formulation (1).pdf`. The shorter `baseline_cnn` and `baseline_bert` aliases point to Stage 1.

Their model is intentionally simpler than the staged conditional eQTL trainers:

- one shared sequence encoder scores candidate alternative alleles
- the head predicts direct Gaussian parameters `mu_theta(x)` and `sigma_theta(x)`
- Stage 1 trains only observed effect direction using BCE on the raw direction logit derived from the Gaussian score
- Stage 2 initializes from `stage1_best.pt` and trains `J_mu + lambda_sigma * J_sigma`
- `J_mu` is the inverse-variance weighted squared error using the observed `beta_se`
- `J_sigma` is Smooth L1 between `log(sigma_theta + eps)` and `log(beta_se + eps)`
- allele posterior probabilities are computed from `Phi(mu / sigma)` for `up` and `Phi(-mu / sigma)` for `down`
- `gene_id` can optionally be injected through the same deterministic hash embedding used by the staged trainers, but the default configs keep it disabled

These trainers do not use the mixture head, entropy regularization, or the conditional model Stage 2/3 allele fine-tuning workflow. Baseline Stage 2 uses checkpoint chaining only to start the Gaussian fit from the direction-trained Stage 1 representation.

## Training Service Layout

Each model should have its own service directory under [services](/Users/roberto/Developer/eqtl-model-pipeline/services:1).

The reference template is [services/trainer-template](/Users/roberto/Developer/eqtl-model-pipeline/services/trainer-template:1), and the bootstrap helper is [scripts/bootstrap_trainer.py](/Users/roberto/Developer/eqtl-model-pipeline/scripts/bootstrap_trainer.py:1).

Recommended structure:

```text
services/
  trainer-my-model/
    Dockerfile
    requirements.txt
    train.py
    src/
      my_model_package/
        ...
```

Required files:

- `Dockerfile`
  Builds the runtime environment for that trainer only.
- `requirements.txt`
  Contains only dependencies needed by that trainer.
- `train.py`
  Container entrypoint. It should translate shared pipeline config into the model's native training config and then launch the model package.

Optional files:

- `src/<package>/evaluate.py`
- `src/<package>/infer.py`
- `src/<package>/config.py`
- model-family-specific modules

## How To Configure Trainer Dockerfiles

Every training service should have an isolated Dockerfile.

Minimum requirements:

1. Use a base image compatible with the model stack.
2. Set a stable working directory under `/workspace/services/<service-name>`.
3. Install only the dependencies for that trainer.
4. Copy the trainer code into the image.
5. Export `PYTHONPATH` if the trainer package lives under `src/`.
6. Use a deterministic container command that accepts the shared pipeline config path and the model key.

Current reference: [services/trainer-cnn/Dockerfile](/Users/roberto/Developer/eqtl-model-pipeline/services/trainer-cnn/Dockerfile:1)

Recommended pattern:

```dockerfile
FROM python:3.12-slim

WORKDIR /workspace/services/trainer-my-model
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/workspace/services/trainer-my-model/src

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "-u", "train.py", "--config", "/workspace/configs/pipeline.yaml", "--model", "my_model"]
```

Notes:

- Do not install prep dependencies into trainer images unless the trainer really needs them.
- Do not make the orchestrator aware of framework-specific bootstrapping.
- Keep GPU-specific image changes local to the trainer Dockerfile.

## How To Add A New Training Service

To add a new model in a scalable way:

1. Run `python3 scripts/bootstrap_trainer.py --model-key <model_key>`.
2. Fill in the generated `services/trainer-<model_key>/` code.
3. Fill in `configs/models/<model_key>.yaml`.
4. Register the model in `configs/pipeline.yaml`:
   - `service`
   - `model_family`
   - `config_path`
5. Add the Docker Compose service in [docker-compose.yml](/Users/roberto/Developer/eqtl-model-pipeline/docker-compose.yml:1).
6. Reuse the orchestrator without adding model-specific branches unless absolutely required.

Recommended registration snippet:

```yaml
models:
  my_model:
    service: trainer_my_model
    model_family: my_model
    config_path: /workspace/configs/models/my_model.yaml
```

Recommended Compose snippet:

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

## Docker Compose Conventions

Each trainer should have one Compose service.

Current example:

## Standard Commands

Prepare the default chromosome-split dataset:

```bash
python3 scripts/run_pipeline.py prep
```

Prepare the random-split dataset variant:

```bash
python3 scripts/run_pipeline.py prep --split random
```

Prepare the random-split fine-mapped dataset variant:

```bash
python3 scripts/run_pipeline.py prep --split random --finemap intersect
```

Train on Docker:

```bash
python3 scripts/run_pipeline.py train --model cnn
python3 scripts/run_pipeline.py train --model bert_stage1
python3 scripts/run_pipeline.py train --model baseline_cnn_stage1
python3 scripts/run_pipeline.py train --model baseline_cnn_stage2
python3 scripts/run_pipeline.py train --model baseline_bert_stage1
python3 scripts/run_pipeline.py train --model baseline_bert_stage2
```

Train on the host:

```bash
python3 scripts/run_pipeline.py train --model cnn --runtime host
python3 scripts/run_pipeline.py train --model bert_stage1 --runtime host
python3 scripts/run_pipeline.py train --model baseline_cnn_stage1 --runtime host
python3 scripts/run_pipeline.py train --model baseline_cnn_stage2 --runtime host
python3 scripts/run_pipeline.py train --model baseline_bert_stage1 --runtime host
python3 scripts/run_pipeline.py train --model baseline_bert_stage2 --runtime host
```

Run a sweep:

```bash
python3 scripts/run_pipeline.py train --model cnn --sweep --sweep-count 10
python3 scripts/run_pipeline.py train --model baseline_cnn_stage1 --sweep --sweep-count 10
python3 scripts/run_pipeline.py train --model baseline_cnn_stage2 --sweep --sweep-count 10
```

Resume an existing sweep agent:

```bash
python3 scripts/run_pipeline.py train --model baseline_cnn_stage1_fast --runtime host --sweep --sweep-count 20 --resume --sweep-id 2ktkpv96
```

The orchestration CLI intentionally exposes only the stable prep/train/sweep workflow. The temporary debug-only flags used during investigation were removed from the public interface once the gene-aware formulation was adopted.

- `trainer_cnn` in [docker-compose.yml](/Users/roberto/Developer/eqtl-model-pipeline/docker-compose.yml:31)
- `trainer_baseline_cnn` and `trainer_baseline_bert` for the direct Gaussian baseline services

Recommended service fields:

- `build.context`
  Points to `./services/trainer-<model_key>`.
- `volumes`
  Mount `configs`, `data`, `artifacts`, and the trainer service directory.
- `working_dir`
  Points to `/workspace/services/trainer-<model_key>`.
- `profiles: ["trainers"]`
  Keeps trainer services out of default `docker compose up`.

Recommended pattern:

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

## Orchestrator Responsibilities

The orchestrator currently lives in [scripts/run_pipeline.py](/Users/roberto/Developer/eqtl-model-pipeline/scripts/run_pipeline.py:1).

Its responsibilities should remain limited to:

- load the shared pipeline config
- validate the model registry declared in `models:`
- decide whether prep must run
- select the target model key
- resolve the Compose service from the model registry
- inject minimal environment such as `PIPELINE_ACTIVE_MODEL`
- execute Docker Compose commands

It should not:

- understand model architecture fields
- interpret sweep parameters
- contain hardcoded branches like `if model == "cnn"`
- manage per-model path conventions outside the shared artifact roots

## Scalable Orchestrator Pattern

The scalable pattern is registry-driven dispatch.

That means:

1. The orchestrator reads `configs/pipeline.yaml`.
2. The selected model is looked up under `models.<model_key>`.
3. The orchestrator extracts only:
   - `service`
   - `config_path`
   - optionally `model_family` for metadata
4. The container entrypoint handles the translation from shared config to native model config.

This is already the pattern used by [services/trainer-cnn/train.py](/Users/roberto/Developer/eqtl-model-pipeline/services/trainer-cnn/train.py:1).

The container wrapper is allowed to:

- load the shared pipeline config
- load the prep config if it needs dataset metadata
- load the model YAML
- build a native config dictionary for the imported model package
- create result and checkpoint directories
- launch the actual training library

This keeps the host-side orchestrator stable even when models differ significantly.

## How To Extend The Orchestrator Safely

When adding features, prefer generic commands rather than model-specific ones.

Good extensions:

- `train --model cnn`
- `train --model transformer`
- `all --model cnn`
- `train-all`
- `train --models cnn,transformer`

Bad extensions:

- `train-cnn`
- `train-transformer`
- hardcoded paths per model inside `scripts/run_pipeline.py`

If multi-model execution is added later, use the model registry as the iteration source. Do not duplicate the model list in code.

Recommended direction:

- keep `configs/pipeline.yaml` as the registry
- add `--models` support to the orchestrator
- loop over selected model keys
- call `train_model(model_registry, model_name)` for each entry

## Trainer Wrapper Responsibilities

Each `services/trainer-*/train.py` should follow the same pattern:

1. Read the shared pipeline config.
2. Resolve the active model key.
3. Load the model registry entry from `pipeline_config["models"][active_model]`.
4. Load the model config referenced by `config_path`.
5. Load any shared prep config needed to reconstruct data assumptions.
6. Build a native model-family config dictionary.
7. Map shared output roots into model-owned run directories.
8. Write a run manifest for reproducibility.
9. Launch the actual training package.

This wrapper layer is the correct place for adaptation logic. It prevents the host orchestrator from accumulating model-specific behavior.

## Artifact Conventions

All trainers should write under the shared artifact roots from `configs/pipeline.yaml`.

Recommended output layout:

- `artifacts/results/<model_key>/<timestamp>/`
  Run manifests, summaries, metrics, histories, diagnostics
- `artifacts/models/<model_key>/<timestamp>/`
  Checkpoints and exported model files

If a model package has its own internal `output_dir` and `checkpoint_dir`, the wrapper should map those paths into this shared structure before training starts.

## Recommended Review Checklist For New Models

Before registering a new model, verify:

- the prep dataset schema matches what the trainer expects
- the model has a dedicated config file under `configs/models/`
- the Dockerfile does not depend on unrelated services
- the container command accepts `--config /workspace/configs/pipeline.yaml`
- the wrapper resolves `PIPELINE_ACTIVE_MODEL`
- output paths are written under `artifacts/results` and `artifacts/models`
- the service name in Compose matches the `service` field in `configs/pipeline.yaml`
- the trainer can be launched with `docker compose run --rm <service>`

## Current Reference Files

Shared orchestration:

- [configs/pipeline.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/pipeline.yaml:1)
- [scripts/run_pipeline.py](/Users/roberto/Developer/eqtl-model-pipeline/scripts/run_pipeline.py:1)
- [docker-compose.yml](/Users/roberto/Developer/eqtl-model-pipeline/docker-compose.yml:1)

Prep:

- [configs/prep/eda.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/prep/eda.yaml:1)
- [services/prep/run_all.sh](/Users/roberto/Developer/eqtl-model-pipeline/services/prep/run_all.sh:1)

Trainer reference:

- [configs/models/cnn.yaml](/Users/roberto/Developer/eqtl-model-pipeline/configs/models/cnn.yaml:1)
- [services/trainer-cnn/Dockerfile](/Users/roberto/Developer/eqtl-model-pipeline/services/trainer-cnn/Dockerfile:1)
- [services/trainer-cnn/train.py](/Users/roberto/Developer/eqtl-model-pipeline/services/trainer-cnn/train.py:1)
