"""CascadeFlow — predictive framework for AI infrastructure constraint propagation.

Reference implementation for the paper:
    CascadeFlow: A Predictive Framework for AI Infrastructure Constraint Propagation

Core components:
    InfrastructureGraph  -- weighted directed graph G=(V,E,w,tau)
    NodeState            -- resource state vector s_i(t)=[u, q, lambda, delta]
    cpp                  -- Constraint Propagation Pressure, Eq. 3
    cri                  -- Cascade Risk Index, Eq. 4
    NodeForecaster       -- ARIMA-based k-step-ahead forecasting
    predict_cascade      -- 3-phase prediction algorithm (Algorithm 1)
"""

from cascadeflow.graph import InfrastructureGraph
from cascadeflow.state import NodeState, in_constraint_state
from cascadeflow.propagation import cpp
from cascadeflow.risk import cri
from cascadeflow.forecast import NodeForecaster
from cascadeflow.predict import predict_cascade, CascadePrediction

__version__ = "0.1.0"
__author__ = "Pavan Kumar Kolla"

__all__ = [
    "InfrastructureGraph",
    "NodeState",
    "in_constraint_state",
    "cpp",
    "cri",
    "NodeForecaster",
    "predict_cascade",
    "CascadePrediction",
]
