"""Command-line interface for CascadeFlow.

Reads a graph spec + state history from JSON on stdin or a file, runs the
prediction algorithm, and prints the forecast as JSON on stdout.

Example:
    python -m cascadeflow.cli --graph data/h100_graph.json \\
        --history data/h100_history.json --horizon 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cascadeflow.graph import InfrastructureGraph
from cascadeflow.state import NodeState
from cascadeflow.predict import predict_cascade


def _load_graph(spec: dict) -> InfrastructureGraph:
    g = InfrastructureGraph()
    for v, rho in spec.get("nodes", {}).items():
        g.add_node(v, rho=float(rho))
    for edge in spec.get("edges", []):
        g.add_edge(edge["from"], edge["to"], w=edge["w"], tau=edge.get("tau", 0.0))
    return g


def _load_history(spec: dict) -> dict[str, list[NodeState]]:
    return {
        node: [NodeState(**s) for s in states]
        for node, states in spec.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CascadeFlow cascade prediction")
    parser.add_argument("--graph", required=True, help="Graph JSON path")
    parser.add_argument("--history", required=True, help="State history JSON path")
    parser.add_argument("--horizon", type=int, default=5, help="Forecast horizon k")
    parser.add_argument("--theta-u", type=float, default=0.85)
    parser.add_argument("--theta-q", type=float, default=100.0)
    parser.add_argument("--theta-cpp", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args(argv)

    graph_spec = json.loads(Path(args.graph).read_text())
    history_spec = json.loads(Path(args.history).read_text())

    graph = _load_graph(graph_spec)
    history = _load_history(history_spec)

    prediction = predict_cascade(
        graph, history,
        k=args.horizon,
        theta_u=args.theta_u,
        theta_q=args.theta_q,
        theta_cpp=args.theta_cpp,
        alpha=args.alpha,
    )

    print(json.dumps({
        "predicted_constrained": sorted(prediction.predicted_constrained),
        "cri_hat": round(prediction.cri_hat, 4),
        "iterations": prediction.iterations,
        "per_node_cpp": {v: round(p, 4) for v, p in prediction.per_node_cpp.items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
