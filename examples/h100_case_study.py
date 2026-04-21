"""H100 case study — reproduces the scenario in Section IV-B of the paper.

The interconnect saturates at t0; CascadeFlow predicts downstream GPU idle
and power-draw anomalies before conventional threshold alerting would fire.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cascadeflow import (
    InfrastructureGraph,
    NodeState,
    predict_cascade,
    cri,
)


def build_h100_graph() -> InfrastructureGraph:
    """8-node H100 training-cluster graph (simplified)."""
    g = InfrastructureGraph()

    # Two GPUs feed a shared network fabric.
    g.add_edge("gpu_a", "net", w=900.0, tau=2.0)
    g.add_edge("gpu_b", "net", w=900.0, tau=2.0)

    # Network fabric feeds memory and power subsystems.
    g.add_edge("net", "mem", w=400.0, tau=3.0)
    g.add_edge("net", "pwr", w=200.0, tau=1.0)

    # Memory feeds a storage controller.
    g.add_edge("mem", "storage", w=150.0, tau=5.0)

    # Criticality: GPUs and the fabric are on the critical path.
    g.add_node("gpu_a", rho=1.5)
    g.add_node("gpu_b", rho=1.5)
    g.add_node("net", rho=1.8)  # fabric carries all inter-GPU traffic
    g.add_node("mem", rho=1.2)
    g.add_node("pwr", rho=0.9)
    g.add_node("storage", rho=0.8)

    return g


def synthesize_history() -> dict[str, list[NodeState]]:
    """Synthetic state history leading up to an interconnect saturation event."""
    # Network fabric climbs toward saturation.
    net_u = [0.60, 0.65, 0.70, 0.75, 0.80, 0.83, 0.86, 0.89, 0.91, 0.92]
    # GPUs still look healthy right up to t0 (by design — that is the point).
    gpu_u = [0.50, 0.52, 0.54, 0.55, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60]
    # Memory bandwidth starts to show faint pressure.
    mem_u = [0.40, 0.40, 0.41, 0.42, 0.44, 0.46, 0.48, 0.50, 0.53, 0.55]

    return {
        "gpu_a":   [NodeState(u=u, q=0) for u in gpu_u],
        "gpu_b":   [NodeState(u=u, q=0) for u in gpu_u],
        "net":     [NodeState(u=u, q=0) for u in net_u],
        "mem":     [NodeState(u=u, q=0) for u in mem_u],
        "pwr":     [NodeState(u=0.30, q=0) for _ in range(10)],
        "storage": [NodeState(u=0.20, q=0) for _ in range(10)],
    }


def main() -> None:
    g = build_h100_graph()
    history = synthesize_history()

    print("H100 case study — CascadeFlow prediction")
    print("=" * 50)
    print(f"Graph: {len(g)} nodes, {len(g.edges)} edges")
    print(f"Observed window: {len(next(iter(history.values())))} steps")
    print()

    # Conventional reactive monitoring would fire only after u >= theta_u.
    # Observed constraint set right now:
    now = {v: history[v][-1] for v in g.nodes}
    observed_constrained = {
        v for v, s in now.items() if s.u >= 0.90
    }
    print(f"Reactive monitor (u >= 0.90) would flag: "
          f"{sorted(observed_constrained) or 'nothing'}")
    print(f"  Current CRI: {cri(g, observed_constrained, alpha=0.05):.4f}")
    print()

    # Predictive cascade forecast:
    prediction = predict_cascade(
        g, history,
        k=5,
        theta_u=0.85,
        theta_q=100,
        theta_cpp=0.35,
        alpha=0.05,
    )
    print(f"CascadeFlow (k=5 steps ahead) predicts constrained: "
          f"{sorted(prediction.predicted_constrained) or 'nothing'}")
    print(f"  Forecast CRI: {prediction.cri_hat:.4f}")
    print(f"  Propagation iterations: {prediction.iterations}")
    print()

    print("Per-node CPP forecast:")
    for v in sorted(g.nodes):
        p = prediction.per_node_cpp[v]
        mark = "  [CONSTRAINED]" if v in prediction.predicted_constrained else ""
        print(f"  {v:10s}  CPP={p:.4f}{mark}")

    opened_window = prediction.predicted_constrained - observed_constrained
    if opened_window:
        print()
        print(f"Intervention window opened for: {sorted(opened_window)}")
        print("Operator can act before reactive monitoring fires.")


if __name__ == "__main__":
    main()
