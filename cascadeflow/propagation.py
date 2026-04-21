"""Constraint Propagation Pressure (CPP) — Eq. 3 of the paper.

CPP(v_j, t) = sum over upstream v_i in N^-(v_j) of:
    [ w(v_i, v_j) / sum_k w(v_i, v_k) ]
    * 1[v_i in C(t)]
    * exp(-alpha * tau(v_i, v_j))

Each constrained upstream neighbor contributes a share of its bandwidth to v_j,
attenuated exponentially by the edge's propagation delay tau.
"""

from __future__ import annotations

import math

from cascadeflow.graph import InfrastructureGraph


def cpp(
    graph: InfrastructureGraph,
    node: str,
    constrained: set[str],
    alpha: float = 0.05,
) -> float:
    """Constraint Propagation Pressure at `node` given current constrained set.

    Args:
        graph: The infrastructure graph.
        node: Target node v_j.
        constrained: Current set C(t) of constrained nodes.
        alpha: Decay constant > 0. Larger alpha -> faster attenuation with tau.
            Default 0.05 corresponds to roughly ~20ms effective propagation
            range for millisecond-scale tau.

    Returns:
        CPP value in [0, 1]. Note: although individual terms can sum above 1 in
        degenerate graphs, the normalization by out-weight keeps each term in
        [0, 1] and the sum bounded by the fan-in of `node`.
    """
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if node not in graph:
        raise KeyError(f"node {node!r} not in graph")

    pressure = 0.0
    for predecessor in graph.predecessors(node):
        if predecessor not in constrained:
            continue
        out_total = graph.out_weight(predecessor)
        if out_total <= 0:
            continue
        share = graph.w[(predecessor, node)] / out_total
        delay = graph.tau.get((predecessor, node), 0.0)
        pressure += share * math.exp(-alpha * delay)
    return pressure


def cpp_all(
    graph: InfrastructureGraph,
    constrained: set[str],
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute CPP for every node in the graph. Convenience wrapper."""
    return {v: cpp(graph, v, constrained, alpha) for v in graph.nodes}
