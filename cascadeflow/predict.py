"""Cascade prediction — Algorithm 1 of the paper.

Phase 1: Per-node ARIMA forecast -> initial predicted-constrained set C_hat_0.
Phase 2: Iterate CPP propagation until fixed point.
Phase 3: Aggregate CRI forecast.
"""

from __future__ import annotations

from dataclasses import dataclass

from cascadeflow.graph import InfrastructureGraph
from cascadeflow.state import NodeState, in_constraint_state
from cascadeflow.forecast import NodeForecaster
from cascadeflow.propagation import cpp
from cascadeflow.risk import cri


@dataclass
class CascadePrediction:
    """Output of predict_cascade: constraint set + risk + convergence info."""

    predicted_constrained: set[str]
    cri_hat: float
    iterations: int
    per_node_cpp: dict[str, float]


def predict_cascade(
    graph: InfrastructureGraph,
    history: dict[str, list[NodeState]],
    k: int,
    theta_u: dict[str, float] | float = 0.85,
    theta_q: dict[str, float] | float = 100.0,
    theta_cpp: float = 0.5,
    alpha: float = 0.05,
    forecaster: NodeForecaster | None = None,
    max_iterations: int | None = None,
) -> CascadePrediction:
    """Predict the k-step-ahead constraint set and CRI.

    Args:
        graph: Infrastructure dependency graph.
        history: Per-node observed state history over a rolling window.
        k: Forecast horizon in steps.
        theta_u: Per-node utilization threshold, or single scalar for all nodes.
        theta_q: Per-node queue-depth threshold, or single scalar for all nodes.
        theta_cpp: Threshold above which a node is pulled into the cascade
            during Phase 2 propagation.
        alpha: CPP decay constant.
        forecaster: Override forecaster; default ARIMA(1,0,1).
        max_iterations: Safety cap on Phase 2 iterations. Defaults to |V|,
            which guarantees termination per paper's monotonicity argument.

    Returns:
        CascadePrediction with predicted-constrained set, CRI forecast, and
        the iteration count it took to converge.
    """
    forecaster = forecaster or NodeForecaster()
    cap = max_iterations if max_iterations is not None else len(graph)

    # Phase 1: per-node forecasting.
    forecasts = forecaster.forecast_all(history, k=k)
    predicted: set[str] = set()
    for node, f in forecasts.items():
        tu = theta_u[node] if isinstance(theta_u, dict) else theta_u
        tq = theta_q[node] if isinstance(theta_q, dict) else theta_q
        s_hat = NodeState(u=f.u_hat, q=f.q_hat)
        if in_constraint_state(s_hat, tu, tq):
            predicted.add(node)

    # Phase 2: propagate via CPP until fixed point.
    iterations = 0
    changed = True
    while changed and iterations < cap:
        changed = False
        iterations += 1
        for v in list(graph.nodes - predicted):
            if cpp(graph, v, predicted, alpha=alpha) >= theta_cpp:
                predicted.add(v)
                changed = True

    # Phase 3: aggregate risk.
    cri_hat = cri(graph, predicted, alpha=alpha)
    per_node_cpp = {v: cpp(graph, v, predicted, alpha=alpha) for v in graph.nodes}

    return CascadePrediction(
        predicted_constrained=predicted,
        cri_hat=cri_hat,
        iterations=iterations,
        per_node_cpp=per_node_cpp,
    )
