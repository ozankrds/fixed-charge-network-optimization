# Fixed-Charge Intermodal Network Flow & Capacity Optimization

Research project formulating and solving the **Multi-Commodity Capacitated Fixed-Charge Network Flow (MC-FCNF)** problem for strategic passenger transportation scheduling, complete with branch-and-bound performance analysis, dual shadow-price inspection, sensitivity/what-if experiments, publication-grade visualizations, and an IEEE-format paper.

## Project Structure

```text
.
├── data/               # Generated network and demand datasets (JSON)
├── src/                # Core optimization models, baselines, data generator, and plotting
├── experiments/        # Benchmark and sensitivity/what-if experiment scripts
├── results/            # Reproducible CSV/JSON outputs from all experiments
├── figures/            # Publication figures and Graphical Abstract
├── paper/              # IEEEtran LaTeX manuscript and BibTeX references
├── tests/              # Unit and integration tests (pytest)
├── run_all.py          # End-to-end reproducible experiment & figure pipeline
└── requirements.txt    # Python dependencies
```

## Quick Start

```bash
pip install -r requirements.txt
pytest
python run_all.py
```
