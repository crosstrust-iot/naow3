# Replication Package

## Navigating and Orchestrating Web 3.0 Innovation Challenges: A Theory of Cross-Chain Ecosystem Strategy

**Journal**: Journal of Engineering and Technology Management (JETM)
**Manuscript Number**: ENGTEC-D-25-01006

---

## Overview

This repository contains the analysis code and documentation supporting the empirical findings reported in the paper. The study employs a mixed-methods approach analyzing cross-chain transactions, stakeholder interviews, governance proposals, and governance forum discussions across twelve cross-chain bridge protocols over a 24-month observation window (January 2023 -- December 2024).

## Repository Structure

```
replication_package/
├── data/                          # Dataset (not included; see Data Access)
│   ├── onchain/                   # On-chain metrics, governance proposals, TVL history
│   ├── nlp/                       # Governance forum corpus
│   ├── qualitative/               # Anonymized coding matrix and codebook
│   └── financial/                 # Aggregated operational data (NDA-compliant)
├── code/
│   ├── config.py                  # Shared configuration
│   ├── requirements.txt           # Python dependencies
│   ├── run_all.py                 # Full pipeline runner
│   ├── 01_data_collection/        # Data acquisition pipelines (DefiLlama, GitHub)
│   ├── 02_data_processing/        # Data cleaning and transformation
│   ├── 03_nlp_analysis/           # Sentiment analysis and topic modeling
│   ├── 04_statistical_analysis/   # Regressions, Monte Carlo, U-shape tests
│   ├── 05_econometric_models/     # Value creation, token valuation models
│   └── 06_visualization/          # Figures and charts
├── docs/
│   └── data_dictionary.md         # Variable definitions and codebook
└── output/                        # Generated outputs (created by pipeline)
```

## System Requirements

- Python 3.10 or higher
- pip (Python package manager)

## Environment Setup

```bash
cd replication_package
python -m venv venv
source venv/bin/activate   # macOS/Linux
pip install -r code/requirements.txt
```

## Data Access

The dataset used in this study is compiled from publicly accessible sources including DeFi Llama, Etherscan, on-chain governance records, and public GitHub repositories. Interview transcripts are withheld per IRB/ethics requirements; anonymized coding matrices are provided in lieu of raw transcripts.

**To obtain the dataset**, please contact the corresponding author. Upon verification of research purpose, the complete dataset will be provided. Place the received data files in the `data/` directory following the structure described in `docs/data_dictionary.md`.

| Data Type | Access Level | Source |
|-----------|-------------|--------|
| On-chain metrics | Available upon request | DeFi Llama, Etherscan, Dune Analytics |
| Governance proposals | Available upon request | On-chain voting records (Snapshot, Tally) |
| GitHub metrics | Public | GitHub REST API |
| Forum discussions | Available upon request | Governance forums (Discourse) |
| Interview transcripts | Restricted | Anonymized coding matrix provided |
| Operational financials | Aggregated | NDA-protected; normalized ratios only |

### Data Collection Scripts

The `01_data_collection/` directory contains scripts for collecting on-chain data and GitHub metrics:

```bash
# Collect TVL and volume data from DefiLlama
python -m code.01_data_collection.onchain_data_pipeline

# Collect GitHub development metrics (requires GITHUB_TOKEN)
export GITHUB_TOKEN=your_token_here
python -m code.01_data_collection.github_metrics_collector
```

## Execution Guide

After placing the dataset in `data/`, run the full pipeline:

```bash
python -m code.run_all
```

Or run individual steps:

### Step 1: Data Processing

```bash
python -m code.02_data_processing.transaction_processing
python -m code.02_data_processing.governance_data_processing
```

### Step 2: NLP Analysis

```bash
python -m code.03_nlp_analysis.sentiment_analysis
python -m code.03_nlp_analysis.topic_modeling
```

### Step 3: Statistical Analysis (Tables 8-9)

```bash
python -m code.04_statistical_analysis.governance_legitimacy_index
python -m code.04_statistical_analysis.panel_data_regression
python -m code.04_statistical_analysis.monte_carlo_simulation
python -m code.04_statistical_analysis.inverted_u_shape_test
```

### Step 4: Econometric Models (Equations 1-5)

```bash
python -m code.05_econometric_models.value_creation_model
python -m code.05_econometric_models.token_valuation_model
python -m code.05_econometric_models.ecosystem_orchestration_model
```

### Step 5: Visualizations (Figures 3-5)

```bash
python -m code.06_visualization.tvl_evolution_plot
python -m code.06_visualization.innovation_diffusion_plot
```

## Key Outputs Mapped to Paper

| Script | Paper Reference |
|--------|----------------|
| `panel_data_regression.py` | Table 8 (Governance Regression Models 1-3) |
| `monte_carlo_simulation.py` | Section 7.1 (Robustness Tests) |
| `inverted_u_shape_test.py` | Section 7.2 (Haans et al. 2016; Lind & Mehlum 2010) |
| `governance_legitimacy_index.py` | Equation 6, Table 4 (Correlation Matrix) |
| `value_creation_model.py` | Equation 1, Table 1, Figure 2 |
| `token_valuation_model.py` | Equations 2-5 |
| `sentiment_analysis.py` | Section 4.2 (NLP of governance forum posts) |

## Ethical Considerations

Interview data has been fully anonymized. Participant identities are protected through role descriptors only (e.g., "core developer," "institutional liquidity provider"). The coding matrix and codebook are provided in lieu of raw transcripts to enable verification of the qualitative analysis while preserving anonymity in the small cross-chain ecosystem.

## License

- **Code**: MIT License (see `LICENSE_CODE`)
- **Data**: Creative Commons Attribution 4.0 International (see `LICENSE_DATA`)

## Citation

Please cite the dataset and code using the CITATION.cff file or the following:

```bibtex
@misc{tran2025crosschain_replication,
  author = {Tran, Dai},
  title = {Replication Package: Navigating and Orchestrating Web 3.0 Innovation Challenges},
  year = {2025},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.XXXXXXX}
}
```

## Contact

For questions regarding data or code, please contact the corresponding author.
