"""End-to-end tests for Algorithm 1 (predict_cascade)."""

from cascadeflow.graph import InfrastructureGraph
from cascadeflow.state import NodeState
from cascadeflow.predict import predict_cascade


def _simple_history(u_series: list[float], q_series: list[float]) -> list[NodeState]:
    return [NodeState(u=u, q=q) for u, q in zip(u_series, q_series)]


def test_predict_quiet_system_flags_nothing():
    g = InfrastructureGraph()
    g.add_edge("a", "b", w=100, tau=1)
    g.add_edge("b", "c", w=100, tau=1)
    history = {
        "a": _simple_history([0.2] * 10, [0] * 10),
        "b": _simple_history([0.3] * 10, [0] * 10),
        "c": _simple_history([0.2] * 10, [0] * 10),
    }
    out = predict_cascade(g, history, k=3, theta_u=0.85, theta_q=100, theta_cpp=0.5)
    assert out.predicted_constrained == set()
    assert out.cri_hat == 0.0


def test_predict_rising_utilization_flags_node():
    g = InfrastructureGraph()
    g.add_edge("a", "b", w=100, tau=1)
    history = {
        "a": _simple_history([0.70, 0.75, 0.80, 0.85, 0.90], [0] * 5),
        "b": _simple_history([0.20] * 5, [0] * 5),
    }
    out = predict_cascade(g, history, k=3, theta_u=0.85, theta_q=100, theta_cpp=0.5)
    assert "a" in out.predicted_constrained


def test_predict_propagates_to_downstream_node():
    g = InfrastructureGraph()
    g.add_edge("a", "b", w=100, tau=0)  # tau=0 -> decay=1; full share=1
    history = {
        "a": _simple_history([0.80, 0.85, 0.90, 0.95, 0.98], [0] * 5),
        "b": _simple_history([0.30] * 5, [0] * 5),
    }
    out = predict_cascade(g, history, k=3, theta_u=0.85, theta_q=100, theta_cpp=0.5)
    # a predicted-constrained; b pulled in via CPP (share 1, no decay).
    assert "a" in out.predicted_constrained
    assert "b" in out.predicted_constrained


def test_predict_converges_in_bounded_iterations():
    g = InfrastructureGraph()
    for i in range(5):
        g.add_edge(f"n{i}", f"n{i+1}", w=100, tau=0)
    history = {
        f"n{i}": _simple_history([0.95] * 5, [0] * 5)
        for i in range(6)
    }
    out = predict_cascade(g, history, k=1, theta_u=0.85, theta_q=100, theta_cpp=0.5)
    # Paper's monotonicity bound: iterations <= |V|.
    assert out.iterations <= len(g)


def test_predict_per_node_cpp_populated_for_all_nodes():
    g = InfrastructureGraph()
    g.add_edge("a", "b", w=100, tau=1)
    g.add_edge("b", "c", w=100, tau=1)
    history = {
        "a": _simple_history([0.5] * 5, [0] * 5),
        "b": _simple_history([0.5] * 5, [0] * 5),
        "c": _simple_history([0.5] * 5, [0] * 5),
    }
    out = predict_cascade(g, history, k=2)
    assert set(out.per_node_cpp.keys()) == g.nodes


def test_predict_accepts_per_node_thresholds():
    g = InfrastructureGraph()
    g.add_edge("gpu_mem", "switch", w=100, tau=0)
    history = {
        "gpu_mem": _simple_history([0.72] * 5, [0] * 5),
        "switch": _simple_history([0.72] * 5, [0] * 5),
    }
    # gpu_mem threshold is conservative (0.70); switch is permissive (0.95).
    out = predict_cascade(
        g, history, k=1,
        theta_u={"gpu_mem": 0.70, "switch": 0.95},
        theta_q=100,
        theta_cpp=0.5,
    )
    assert "gpu_mem" in out.predicted_constrained
    assert "switch" not in out.predicted_constrained or out.iterations > 0
