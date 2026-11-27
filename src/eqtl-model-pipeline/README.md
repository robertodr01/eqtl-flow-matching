# eQTL Model Pipeline

This repository splits the workflow into three explicit stages:

1. `prep`: download, clean, build, and inspect the dataset.
2. `trainer_*`: train one model at a time against the prepared dataset.
3. `evaluation`: export predictions, compute metrics, and generate comparison plots.

Each stage communicates through shared filesystem artifacts under `data/` and `artifacts/`.

## Layout

- `configs/pipeline.yaml`: shared pipeline configuration and model registry.
- `configs/prep/eda.yaml`: shared prep configuration used by both prep and trainers, with split/fine-mapping variants resolved by the prep launcher.
- `configs/models/*.yaml`: per-model training and search configuration files.
- `data/raw`: downloaded source files.
- `data/processed`: prepared dataset artifacts passed to trainers.
- `artifacts/models`: trained models.
- `artifacts/results`: metrics, plots, and search outputs.
- `artifacts/cache`: optional reusable caches.
- `services/prep`: preprocessing + Jupyter container.
- `services/trainer-cnn`: conditional allele simplex CNN trainer container.
- `services/trainer-bert`: conditional allele simplex transformer trainer container.
- `services/trainer-baseline-cnn`: direct Gaussian baseline CNN trainer from `Baseline formulation (1).pdf`.
- `services/trainer-baseline-bert`: direct Gaussian baseline transformer trainer from `Baseline formulation (1).pdf`.
- `scripts/run_pipeline.py`: host-side orchestrator for prep/train/all.

## Input Data And Preprocessing

Raw inputs come from GTEx Whole Blood eQTLs plus the GRCh38 reference genome. The download locations and local paths live in [configs/prep/eda.yaml](/Users/roberto/Developer/DHL/SB_variants/src/eqtl-model-pipeline/configs/prep/eda.yaml:1). The default prepared dataset is written under `data/processed/`.

The current default context window is `1000` bp and the prep config keeps the cCRE filter enabled. The prep interface is now driven by two explicit switches:

- `--split chromosome|random`
- `--finemap none|caviar|caveman|dapg|intersect|api|local`

To build the default random-split dataset:

```bash
python3 scripts/run_pipeline.py prep
```

To build the chromosome-split dataset:

```bash
python3 scripts/run_pipeline.py prep --split chromosome
```

To build the chromosome-split fine-mapped dataset from the bulk GTEx CAVIAR tarball:

```bash
python3 scripts/run_pipeline.py prep --split chromosome --finemap caviar
```

To build the random-split fine-mapped dataset with the intersection requested by the professor:

```bash
python3 scripts/run_pipeline.py prep --split random --finemap intersect
```

The prep stage now supports the three GTEx fine-mapping methods used in the Science v8 paper:

- `caviar`
- `caveman`
- `dapg`

and an `intersect` mode that keeps only variant-gene pairs supported by all three methods with per-method `PIP > 0.5`.

The same prep run also writes sequence-signal diagnostics under `artifacts/results/prep_signal*`, including positive-vs-negative flanking k-mer enrichment, regex motif scans, and notebook-ready outputs for the stronger blood-TF analysis.

Interactive preprocessing and EDA live in:

- `services/prep/notebooks/dataset_deep_eda.ipynb`
- `services/prep/notebooks/finemap_signal_analysis.ipynb`

Start Jupyter for notebook work:

```bash
docker compose --profile notebook up prep_notebook
```

## Model Training

The default configs now disable `gene_id` embeddings across CNN, BERT, and baseline models, so the models train only from sequence and deployment-safe scalar covariates.

Run the full pipeline for the default model declared in `configs/pipeline.yaml`:

```bash
python3 scripts/run_pipeline.py all
```

Override the selected model for a one-off run:

```bash
python3 scripts/run_pipeline.py train --model <model>
```

Run training directly on the host instead of Docker:

```bash
python3 scripts/run_pipeline.py train --model cnn --runtime host
python3 scripts/run_pipeline.py train --model bert_stage1 --runtime host
python3 scripts/run_pipeline.py train --model baseline_cnn_stage1 --runtime host
python3 scripts/run_pipeline.py train --model baseline_cnn_stage1_fast --runtime host --sweep --sweep-count 12
python3 scripts/run_pipeline.py train --model baseline_cnn_stage2 --runtime host
python3 scripts/run_pipeline.py train --model baseline_bert_stage1 --runtime host
python3 scripts/run_pipeline.py train --model baseline_bert_stage1_fast --runtime host --sweep --sweep-count 12
python3 scripts/run_pipeline.py train --model baseline_bert_stage2 --runtime host
```

Resume an existing W&B sweep agent:

```bash
python3 scripts/run_pipeline.py train --model baseline_cnn_stage1_fast --runtime host --sweep --sweep-count 20 --resume --sweep-id 2ktkpv96
```

Run a W&B Bayesian sweep for one registered model:

```bash
python3 scripts/run_pipeline.py train --model cnn --sweep --sweep-count 10
```

The baseline trainers implement `Baseline formulation (1).pdf` in two stages. Stage 1 trains only the observed effect direction. Stage 2 initializes from `stage1_best.pt` and then trains the direct Gaussian objective: each observed alternative is supervised with an inverse-variance mean loss and a log-domain Smooth L1 uncertainty loss, while allele posteriors are derived from `Phi(mu / sigma)` for the requested `up` or `down` condition.

## Model Inputs

The trainers pass only the inputs needed by the formulation in `conditional_eqtl_report.pdf`:

- `ref_sequence`
- `alt_sequence`
- `ref_idx`
- `alt_abs_idx`
- `tss_distance_feat`
- `maf_feat`

Stage 2 and Stage 3 additionally use:

- `condition_idx`
- `alt_idx`

Losses use:

- `beta`
- `beta_original`
- `beta_se`
- `beta_se_original`
- `weight`

`ma_count` and `ma_samples` are intentionally excluded from model inputs. The report treats them as discovery-side association statistics, not deployment-time covariates.

The baseline CNN/BERT trainers use the stricter baseline input set:

- `ref_sequence`
- candidate alternative generated at the variant center
- `ref_idx`
- candidate `alt_abs_idx`

Their losses additionally use `beta`, `beta_se`, and the original-scale beta fields for diagnostics.

## Model Evaluation

Each trainer exports:

- `artifacts/.../evaluation/test_predictions.csv`
- `artifacts/.../evaluation/test_metrics.json`

The three success metrics requested for comparison map cleanly to the exported predictions:

- `sign_accuracy`: predicts only the sign of the observed effect, ignoring magnitude.
- `effect_size_mae` and `effect_size_rmse`: compare the predicted effect size of the observed mutation against the measured `beta`.
- `observed_allele_probability_mean`: measures how much probability mass the model assigns to the observed emitted nucleotide.

After running each model's `evaluate.py`, build a shared comparison table and plots with:

```bash
python3 scripts/build_evaluation_report.py \
  --model cnn=artifacts/models/cnn/evaluation/test_predictions.csv \
  --model bert=artifacts/models/bert/evaluation/test_predictions.csv \
  --model baseline_cnn=artifacts/models/baseline_cnn/evaluation/test_predictions.csv \
  --output-dir artifacts/results/model_evaluation
```

This writes:

- `model_metric_summary.csv`
- `model_metric_summary.json`
- `sign_accuracy.png`
- `effect_size_mae.png`
- `observed_allele_probability_mean.png`

## Notes

- The `prep_batch` container writes `data/processed/PREPARED_READY` when dataset generation completes.
- The `prep_notebook` container is only for interactive notebook work and is excluded from the automated pipeline path.
- Shared paths and run metadata stay in `configs/pipeline.yaml`, while each trainer owns its hyperparameters under `configs/models/`.
- `configs/models/cnn.yaml` is the active Stage 1 training config; `configs/models/cnn_stage2.yaml` is the Stage 2 counterpart and `configs/models/cnn_stage3.yaml` is the joint effect-aware stage.
- `configs/models/baseline_cnn.yaml` and `configs/models/baseline_bert.yaml` are the baseline Stage 1 direction configs.
- `configs/models/baseline_cnn_stage1_fast.yaml` and `configs/models/baseline_bert_stage1_fast.yaml` are tighter Stage 1 sweep presets for faster hyperparameter search.
- `configs/models/baseline_cnn_stage2.yaml` and `configs/models/baseline_bert_stage2.yaml` are the baseline Stage 2 direct Gaussian configs.
- W&B is disabled by default. Enable it explicitly in `configs/pipeline.yaml` only after setting a valid `tracking.entity` or removing the entity field if you use your personal default workspace.
- Trainers only read prepared artifacts; they do not run preprocessing.
- Each trainer has its own image and dependency set, so model stacks can evolve independently.
- The host and Docker training paths share the same cleaned trainer code; the earlier debug-only training modes have been removed from the public CLI.
- `infer.py` only needs `--gene-id` if you explicitly re-enable `use_gene_id_embedding` in a model config.

Detailed conventions for configs, trainer services, Dockerfiles, and orchestrator scaling are documented in [docs/training-pipeline-guide.md](/Users/roberto/Developer/eqtl-model-pipeline/docs/training-pipeline-guide.md:1).

New trainer services can be bootstrapped from [services/trainer-template](/Users/roberto/Developer/eqtl-model-pipeline/services/trainer-template:1) with [scripts/bootstrap_trainer.py](/Users/roberto/Developer/eqtl-model-pipeline/scripts/bootstrap_trainer.py:1).

## Add A New Trainer Service

The current flow for adding a new trainer is:

1. Bootstrap a new service:

```bash
python3 scripts/bootstrap_trainer.py --model-key my_model
```

2. Implement the trainer logic inside `services/trainer-my-model/train.py` and the package under `src/`.
3. Fill in `configs/models/my_model.yaml` with the model-specific configuration.
4. Register the model in `configs/pipeline.yaml` under `models:`:

```yaml
models:
  my_model:
    service: trainer_my_model
    model_family: my_model
    config_path: /workspace/configs/models/my_model.yaml
```

5. Add the Docker Compose service in `docker-compose.yml`:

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

6. Run it through the orchestrator:

```bash
python3 scripts/run_pipeline.py train --model my_model
```

What does not need to change:

- `scripts/run_pipeline.py` does not need model-specific branches.
- Existing trainer services do not need to be modified.
- Shared prep logic stays under `services/prep` unless the new model truly requires a different prepared dataset.
