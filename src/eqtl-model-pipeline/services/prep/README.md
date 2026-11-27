# Prep Service

This folder now backs two separate Docker Compose services:

- downloading raw inputs into `/workspace/data/raw`
- building the processed dataset into `/workspace/data/processed`
- exposing Jupyter Lab on port `8888`

The raw-input download step can also fetch and decompress an ENCODE `GRCh38-cCREs.bed.gz`
file when `ccre_url`, `ccre_bed_gz`, and `ccre_bed_file` are configured in the prep YAML.
This keeps cCRE-based filtering fully automated inside the prep service.

The prep builder supports two split strategies:

- `split_strategy: chromosome` keeps the leakage-aware chromosome holdout.
- `split_strategy: random` produces a stratified row-level random split baseline.

The default config remains `configs/prep/eda.yaml`. The recommended workflow is
to keep one prep YAML and select behavior with:

- `--split chromosome|random`
- `--finemap none|caviar|caveman|dapg|intersect|api|local`

Fine-mapping modes:

- `caviar`: GTEx v8 CAVIAR bulk tar
- `caveman`: GTEx v8 CaVEMaN bulk tar
- `dapg`: GTEx v8 DAP-G bulk tar
- `intersect`: intersection of `caviar`, `caveman`, and `dapg` with `PIP > 0.5`
- `api`: diagnostic GTEx API path
- `local`: external local table

Service split:

- `prep_batch`: one-shot batch execution for automated pipeline runs
- `prep_notebook`: long-lived Jupyter Lab environment for exploration

The code in this folder is copied from the current distilled EDA stage and adapted to write into the shared pipeline directories.
