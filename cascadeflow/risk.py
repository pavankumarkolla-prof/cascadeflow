"""Cascade Risk Index (CRI) — Eq. 4 of the paper.

CRI(G, t) = (1/|V|) * sum_{v_j} CPP(v_j, t) * rho(v_j)

A scalar dashboard metric: operators monitor a single number rather than
inspecting per-node telemetry.
"""

from __future__ import annotations

from cascadeflow.graph import InfrastructureGraph
from cascadeflow.propagation import cpp_all


def cri(
    graph: InfrastructureGraph,
    constrained: set[str],
    alpha: float = 0.05,
) -> float:
    """Cascade Risk Index for the full graph.

    Args:
        graph: The infrastructure graph.
        constrained: Current set C(t) of constrained nodes.
        alpha: CPP decay constant (see propagation.cpp).

    Returns:
        CRI scalar >= 0. Values above ~0.5 indicate meaningful cross-layer
        pressure; the exact alert threshold is operator-configurable.
    """
    if len(graph) == 0:
        return 0.0
    pressures = cpp_all(graph, constrained, alpha=alpha)
    weighted = sum(p * graph.rho(v) for v, p in pressures.items())
    return weighted / len(graph)


def cri_breakdown(
    graph: InfrastructureGraph,
    constrained: set[str],
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Per-node contribution to CRI: diagnostic view for operators."""
    pressures = cpp_all(graph, constrained, alpha=alpha)
    n = max(len(graph), 1)
    return {
        v: {
            "cpp": p,
            "rho": graph.rho(v),
            "contribution": p * graph.rho(v) / n,
        }
        for v, p in pressures.items()
    }
