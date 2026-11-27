# eQTL Flow Matching

Research coursework on expression quantitative trait loci (eQTLs) in GTEx Whole Blood. The project explores how to model the association between non-coding genetic variants and gene expression using flow matching, alongside CNN and transformer baselines.

## Repository guide

| Component | What it contains |
| --- | --- |
| [Flow matching notebooks](notebooks/) | An exploratory eQTL simulator, a Whole Blood experiment using `torchcfm`, and separate notebooks on stochastic flow matching and score clamping. |
| [Data preparation notebook](notebooks/gtex-whole-blood-eqtl-sequence-modeling-pipeline.ipynb) | Exploratory processing of GTEx Whole Blood variant–gene associations and regulatory annotations. |
| [Modeling pipeline](src/eqtl-model-pipeline/) | A Docker-based workflow for preprocessing, model training and evaluation, with CNN and transformer configurations. |
| [Model selection notes](notebooks/baseline_model_selection_and_hyperparameter_strategy.ipynb) | Baseline selection and hyperparameter search design. |

## Getting started

Start with the [eQTL flow matching simulator](notebooks/eQTL_Flow_Matching_Simulator.ipynb) to review the modeling setup. For the separate baseline workflow, see the [pipeline README](src/eqtl-model-pipeline/README.md) and its [training guide](src/eqtl-model-pipeline/docs/training-pipeline-guide.md). The baseline pipeline uses Docker and requires external data, including GTEx Whole Blood eQTL associations and the GRCh38 reference genome.

## Project status

This repository is a coursework snapshot with experimental notebooks and configurable baselines. Notebook outputs were cleared for publication. Local datasets, checkpoints and a consolidated benchmark report are absent from this snapshot.

## License

[Apache License 2.0](LICENSE)
