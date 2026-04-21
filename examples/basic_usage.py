"""Minimal example — build a 3-node graph, run the prediction algorithm."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cascadeflow import InfrastructureGraph, NodeState, predict_cascade


def main() -> None:
    g = InfrastructureGraph()
    g.add_edge("ingress", "queue", w=100, tau=1)
    g.add_edge("queue", "worker", w=100, tau=1)

    history = {
        "ingress": [NodeState(u=min(0.99, 0.60 + 0.04 * i), q=0) for i in range(10)],
        "queue":   [NodeState(u=0.40, q=2 * i) for i in range(10)],
        "worker":  [NodeState(u=0.30, q=0) for _ in range(10)],
    }

    out = predict_cascade(
        g, history,
        k=3,
        theta_u=0.85,
        theta_q=15,
        theta_cpp=0.5,
        alpha=0.05,
    )

    print(f"Predicted constrained: {sorted(out.predicted_constrained) or 'none'}")
    print(f"CRI forecast: {out.cri_hat:.4f}")
    print(f"Converged in {out.iterations} propagation iteration(s)")
    print("Per-node CPP:")
    for node, p in sorted(out.per_node_cpp.items()):
        print(f"  {node}: {p:.4f}")


if __name__ == "__main__":
    main()
