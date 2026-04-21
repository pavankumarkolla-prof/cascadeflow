# CascadeFlow: A Predictive Framework for AI Infrastructure Constraint Propagation

> Anticipatory detection and analysis of cascading bottleneck failures across compute, memory, networking, and storage layers in large-scale AI infrastructure deployments.

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![Status](https://img.shields.io/badge/status-research-lightgrey.svg)

---

## Paper

[CascadeFlow: A Predictive Framework for AI Infrastructure Constraint Propagation](link-to-paper)
*Published in [venue], [year]*

**Author:** Pavan Kumar

> **Abstract:** Large-scale AI infrastructure deployments are vulnerable to cascading bottleneck failures in which a resource constraint originating in one subsystem propagates sequentially across compute, memory, networking, and storage layers, producing system-wide throughput collapse before any individual-layer alarm fires. Existing cloud infrastructure management frameworks treat bottlenecks as isolated, layer-local phenomena, providing no formal mechanism for cross-layer constraint propagation analysis. This paper introduces CascadeFlow, a predictive framework for AI infrastructure constraint propagation that addresses this gap. CascadeFlow is validated through structured scenario analysis across representative AI workload classes and comparative assessment against prior cloud infrastructure management approaches.

---

## Key Contributions

This repository provides the reference implementation and evaluation artifacts for the three core components introduced in the paper:

### 1. Bottleneck Cascade Propagation Model (BCPM)
An analytical model characterizing how a resource constraint originating at one infrastructure layer generates quantifiable second-order degradation across downstream subsystems. BCPM formalizes the propagation path, delay characteristics, and magnitude of cross-layer throughput impact before system-wide collapse occurs.

### 2. AI Infrastructure Constraint Taxonomy (AICT)
A structured classification system for infrastructure bottlenecks along four dimensions:

| Dimension | Description |
|---|---|
| **Origin Layer** | The subsystem where the constraint originates (compute, memory, network, storage) |
| **Propagation Velocity** | The rate at which the constraint spreads to downstream layers |
| **Blast Radius** | The scope of subsystems affected by the propagating constraint |
| **Recoverability** | The ease and speed with which the system can return to baseline after intervention |

AICT establishes a standardized vocabulary for cross-study comparison of AI infrastructure failure modes.

### 3. Cascade Early-Warning Framework (CEWF)
A specification of leading indicators, threshold conditions, and intervention decision trees that enable anticipatory identification of incipient cascades prior to throughput collapse. CEWF is designed to fire warnings before any individual-layer alarm would trigger under conventional monitoring.

---

## Quick Start

### Prerequisites

- Python 3.9 or higher
- `pip` or `conda` for package management
- (Optional) A running Prometheus or compatible metrics endpoint for live infrastructure telemetry

### Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/pavanKumar/cascadeflow.git
cd cascadeflow
pip install -r requirements.txt
```

For an editable development install:

```bash
pip install -e .
```

### Running the BCPM Analytical Model

Simulate constraint propagation from a compute-layer origin across downstream subsystems:

```python
from cascadeflow.bcpm import BottleneckCascadeModel
from cascadeflow.aict import ConstraintEvent, OriginLayer

# Define an origin constraint event
event = ConstraintEvent(
    origin_layer=OriginLayer.COMPUTE,
    severity=0.85,           # 85% utilization saturation
    timestamp=0.0
)

# Instantiate and run the propagation model
model = BottleneckCascadeModel()
propagation_trace = model.simulate(event, duration_seconds=300)

# Inspect downstream degradation at each layer
for step in propagation_trace:
    print(f"t={step.time:.1f}s | Layer: {step.layer} | Throughput Degradation: {step.degradation:.2%}")
```

### Running the CEWF Early-Warning Monitor

Attach the early-warning framework to a stream of infrastructure telemetry:

```python
from cascadeflow.cewf import CascadeEarlyWarningFramework

cewf = CascadeEarlyWarningFramework(config="configs/default_thresholds.yaml")

# Feed telemetry samples (dict of layer -> metric snapshots)
with open("data/sample_telemetry.jsonl") as f:
    for line in f:
        alert = cewf.ingest(line)
        if alert:
            print(f"[WARNING] Incipient cascade detected: {alert}")
```

### Running Scenario Analysis

Reproduce the structured scenario analysis from the paper:

```bash
python experiments/run_scenario_analysis.py --workload all --output results/
```

Results will be written to `results/` as CSV files and summary plots.

---

## Repository Structure

```
cascadeflow/
│
├── cascadeflow/                   # Core library
│   ├── __init__.py
│   ├── bcpm.py                    # Bottleneck Cascade Propagation Model
│   ├── aict.py                    # AI Infrastructure Constraint Taxonomy
│   ├── cewf.py                    # Cascade Early-Warning Framework
│   └── utils/
│       ├── metrics.py             # Throughput and degradation metrics
│       └── visualization.py       # Cascade trace plotting utilities
│
├── configs/
│   ├── default_thresholds.yaml    # Default CEWF threshold configuration
│   └── workload_profiles/         # Workload class configurations
│       ├── llm_training.yaml
│       ├── inference_serving.yaml
│       └── distributed_dataloading.yaml
│
├── experiments/
│   ├── run_scenario_analysis.py   # Paper scenario analysis entry point
│   ├── run_comparative_eval.py    # Comparative assessment vs. prior frameworks
│   └── notebooks/
│       ├── bcpm_walkthrough.ip