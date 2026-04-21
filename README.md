# CascadeFlow

> Reference implementation for *CascadeFlow: A Predictive Framework for AI Infrastructure Constraint Propagation.*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Status: Research](https://img.shields.io/badge/status-research-lightgrey.svg)](#status)

Large-scale AI training and inference clusters routinely collapse in ways that no
single layer's dashboard anticipates: a congested interconnect quietly starves a
GPU, power delivery hiccups follow, and throughput is gone before any
utilization alarm fires. CascadeFlow is a predictive framework for *cross-layer*
constraint propagation, aimed at giving operations teams a single leading
indicator — the Cascade Risk Index — that fires before individual layers
saturate.

This repository is the reference implementation accompanying the paper.

## Paper

- **Title:** CascadeFlow: A Predictive Framework for AI Infrastructure Constraint Propagation
- **Author:** Pavan Kumar Kolla
- **PDF:** *(arXiv link to be added after submission)*

## What this implements

| Concept (paper) | Module |
|---|---|
| Infrastructure dependency graph $G=(V,E,w,\tau)$ | [`cascadeflow/graph.py`](cascadeflow/graph.py) |
| Node state vector $\mathbf{s}_i(t)$ and constraint rule (Eq. 2) | [`cascadeflow/state.py`](cascadeflow/state.py) |
| Constraint Propagation Pressure, CPP (Eq. 3) | [`cascadeflow/propagation.py`](cascadeflow/propagation.py) |
| Cascade Risk Index, CRI (Eq. 4) | [`cascadeflow/risk.py`](cascadeflow/risk.py) |
| Node-level ARIMA forecasting (Phase 1 of Alg. 1) | [`cascadeflow/forecast.py`](cascadeflow/forecast.py) |
| Three-phase prediction algorithm (Alg. 1) | [`cascadeflow/predict.py`](cascadeflow/predict.py) |

## Install

```bash
git clone https://github.com/pavankumarkolla-prof/cascadeflow.git
cd cascadeflow
pip install -e .
```

Optional ARIMA backend (falls back to EWMA if absent):

```bash
pip install statsmodels
```

## Quick start

```python
from cascadeflow import InfrastructureGraph, NodeState, predict_cascade

g = InfrastructureGraph()
g.add_edge("gpu_a", "net", w=900, tau=2)
g.add_edge("gpu_b", "net", w=900, tau=2)
g.add_edge("net",   "mem", w=400, tau=3)

history = {
    "gpu_a": [NodeState(u=0.50 + 0.01*i, q=0) for i in range(10)],
    "gpu_b": [NodeState(u=0.50 + 0.01*i, q=0) for i in range(10)],
    "net":   [NodeState(u=0.60 + 0.035*i, q=0) for i in range(10)],
    "mem":   [NodeState(u=0.40, q=0) for _ in range(10)],
}

out = predict_cascade(g, history, k=5, theta_u=0.85, theta_cpp=0.35)
print(f"Predicted constrained in 5 steps: {sorted(out.predicted_constrained)}")
print(f"Forecast CRI: {out.cri_hat:.4f}")
```

## Reproducing the H100 case study

The paper's Section IV-B case study is provided as a runnable example:

```bash
python examples/h100_case_study.py
```

It builds the 6-node H100 graph from the paper, replays a 10-step observed
window culminating in interconnect saturation, and shows the intervention
window CascadeFlow opens relative to reactive threshold monitoring.

## CLI

```bash
python -m cascadeflow.cli \
  --graph data/h100_graph.json \
  --history data/h100_history.json \
  --horizon 5 \
  --theta-u 0.85 \
  --theta-cpp 0.35
```

## Tests

```bash
pip install pytest
pytest
```

Covers graph construction, constraint rules, CPP math (share + decay),
CRI weighting, and end-to-end propagation convergence.

## Repository layout

```
cascadeflow/
├── cascadeflow/
│   ├── __init__.py       # Public API
│   ├── graph.py          # G = (V, E, w, tau)
│   ├── state.py          # NodeState + constraint rule (Eq. 2)
│   ├── propagation.py    # CPP (Eq. 3)
│   ├── risk.py           # CRI (Eq. 4)
│   ├── forecast.py       # ARIMA / EWMA forecasting
│   ├── predict.py        # Algorithm 1 (3-phase prediction)
│   └── cli.py            # Command-line entry point
├── examples/
│   ├── basic_usage.py
│   └── h100_case_study.py
├── data/
│   ├── h100_graph.json
│   └── h100_history.json
├── tests/
│   ├── test_graph.py
│   ├── test_state.py
│   ├── test_propagation.py
│   ├── test_risk.py
│   └── test_predict.py
├── setup.py
├── requirements.txt
└── README.md
```

## Status

This is a research prototype. The core math matches the paper and tests pass
on the reference graph, but the framework has not been validated against
production traces — that is explicit future work (see paper's Limitations
section). Bug reports and validation studies welcome.

## Citation

```bibtex
@article{kumar2026cascadeflow,
  title  = {CascadeFlow: A Predictive Framework for AI Infrastructure Constraint Propagation},
  author = {Kolla, Pavan Kumar},
  year   = {2026},
  note   = {Preprint; arXiv link to be added}
}
```

## License

MIT — see [LICENSE](LICENSE).
