# Meningioma CAR-T Target Discovery Pipeline

Integrative computational pipeline for meningioma CAR-T surface-antigen discovery from single-cell RNA-seq. The workflow combines patient-aware differential expression, curated surfaceome filtering, whole-body GTEx and Human Protein Atlas systemic-safety scoring, membrane-topology tractability gates, machine-learning prioritisation, cross-dataset validation, and optional structural accessibility assessment.

**Discovery cohort:** [GSE183655](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE183655) (eight meningioma patients, scRNA-seq)

## Pipeline overview

| Stage | Modules | Description |
|-------|---------|-------------|
| Data & QC | 01–02 | GEO download, Scanpy QC, cell-type annotation |
| Discovery | 03–06 | Patient-stratified DE, surface prediction, GTEx specificity, multi-factor scoring |
| Bispecific & report | 07–08 | Bispecific pair identification, summary tables |
| Advanced ML | 09–16 | LightGBM/XGBoost, Bayesian DE, network analysis, VAE, GNN, ensemble meta-learner |
| Cross-dataset validation | `validation_*` | Replicate ranking across GSE136661, GSE16581, GSE165341 |
| Structural (optional) | 17–23 | AlphaFold ECD assessment, HADDOCK3, OpenMM MM-GBSA |
| Scientific validity gates | 25 | Curated surfaceome, GTEx/HPA safety, topology filter, gated nomination |

## Quick start

```bash
git clone https://github.com/vsanker21/Meningioma-CART-Target-Pipeline.git
cd Meningioma-CART-Target-Pipeline
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt

# Run core pipeline (Modules 1–8)
python scripts/main_pipeline.py

# Run with advanced ML modules (15 VAE, 16 GNN) after ranking
python scripts/main_pipeline.py --skip-advanced   # core only
python run_advanced_modules_14_15_16.py           # advanced only

# Apply surfaceome + safety + topology validation gates
python scripts/25_scientific_validity_corrections.py
```

## Configuration

Edit `config/config.yaml` for QC thresholds, scoring weights, GTEx paths, and dataset accessions.

## Directory layout

```
config/config.yaml          # Analysis parameters
scripts/
  main_pipeline.py          # Orchestrator (Modules 1–8)
  01_data_download.py       # … numbered analysis modules
  utils/                    # Shared libraries (surfaceome, GTEx, HPA, topology, feasibility)
run_advanced_modules_14_15_16.py
data/                       # Place GEO/GTEx downloads here (not tracked)
results/                    # Pipeline outputs (not tracked)
docs/                       # Structural validation protocols
```

## Key utility modules

- `scripts/utils/surfaceome_filter.py` — curated plasma-membrane antigen filter
- `scripts/utils/gtex_expression.py` — GTEx v8 whole-body safety
- `scripts/utils/hpa_expression.py` — Human Protein Atlas protein-level safety
- `scripts/utils/membrane_topology.py` — antibody-tractability topology gate
- `scripts/utils/car_t_feasibility.py` — nomination labels and gated-rank scoring

## What is not included

This repository contains **analysis pipeline code only**. Manuscript drafting scripts, Word document builders, and publication figure-generation scripts are excluded.

## Citation

If you use this pipeline, please cite the associated preprint/publication (TBD).

## License

MIT License — see [LICENSE](LICENSE).

## Author

[vsanker21](https://github.com/vsanker21)
