<div align="center">

# Sparse Demand Forecasting

**Class-aware forecasting and inventory simulation on fully synthetic demand patterns**

`Python` · `NumPy` · `pandas` · `SciPy` · `StatsForecast` · `LightGBM` · `pytest`

**Project owner and maintainer:** Nikhil Susheel Mathew · [GitHub](https://github.com/NikzHangsOut)

AI-assisted development under the project owner’s direction.

</div>

---

## Overview

Intermittent demand includes long stretches of zero sales, while lumpy demand combines irregular timing and varying sizes. This demonstration explores class-aware forecasting using artificial series only, compares classical methods with a compact gradient-boosting baseline, and translates forecast quantiles into an illustrative inventory policy.

| Component | What it does |
| --- | --- |
| Demand classification | Uses average inter-demand interval and squared coefficient of variation to group four patterns |
| Classical methods | Croston, SBA, TSB, ADIDA, IMAPA and seasonal naive via StatsForecast |
| Gradient boosting | LightGBM with lagged and rolling history features |
| Probabilistic estimates | Negative-binomial/Poisson approximations to point forecasts, with monotone quantiles |
| Evaluation | MASE, RMSSE, scaled pinball loss and interval coverage |
| Inventory | Simulates daily order-up-to levels, lost sales, stock carried and fill rate |
| Model selection | Selects a method per class using validation outcomes before assessing a distinct test origin |

## Architecture

```mermaid
flowchart LR
    A[Seeded synthetic generator] --> B[Classify history]
    B --> C[Classical baselines]
    B --> D[LightGBM]
    C --> E[Point and quantile estimates]
    D --> E
    E --> F[Validation-only method selector]
    F --> G[Held-out metrics]
    E --> G
    E --> H[Illustrative inventory simulation]
```

## Run locally

Use Python 3.12 for the verified dependency environment on Linux. Other supported Python/platform combinations have not been tested.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
sparse-demand-demo
python -m pytest -q
```

The first StatsForecast invocation can take longer while numerical kernels compile. After dependency installation the demonstration does not fetch datasets, pretrained models or external APIs. It prints aggregate metrics from generated series only, without writing data or results to disk.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/sparse_demand_fm/classify.py` | Demand classes |
| `src/sparse_demand_fm/models_classical.py` | Classical estimators and quantile approximations |
| `src/sparse_demand_fm/models_lgbm.py` | Lagged features and model fitting |
| `src/sparse_demand_fm/metrics.py` | Scaled forecast and probabilistic errors |
| `src/sparse_demand_fm/inventory.py` | Daily inventory simulation |
| `src/sparse_demand_fm/selector.py` | Validation-only class selection |
| `src/sparse_demand_fm/demo.py` | Synthetic generator and end-to-end pipeline |
| `tests/` | Unit and integration tests, including feature leakage checks |

## Scope and limitations

This is a **source-only synthetic demonstration**, not a published paper, production optimizer or reproduction of any retail benchmark. The original experiment data, paper, reported results, pretrained foundation model downloads/weights, and archived screenshots are excluded. The current package compares classical models and LightGBM only; it does not execute foundation model inference. The synthetic sample is small, deterministic and unsuitable for claims of commercial forecast accuracy. Quantile intervals use distributional approximations, not separately calibrated prediction intervals. The inventory policy assumes zero lead time, daily review and lost sales, with no procurement, holding-cost or capacity optimization. Aggregate figures are generated on demand and are not evidence of performance on real demand.

## Provenance and license

Initial implementation generated with AI and subsequently reviewed, sanitised and validated for this showcase. The original MIT code license is retained in [LICENSE](LICENSE). Third-party Python packages are installed separately from their official package distribution and are not redistributed here. Their respective licenses apply.
