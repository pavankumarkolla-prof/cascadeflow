"""Tests for CRI (Cascade Risk Index, Eq. 4)."""

from cascadeflow.graph import InfrastructureGraph
from cascadeflow.risk import cri, cri_breakdown


def _three_node_graph() -> InfrastructureGraph:
    g = InfrastructureGraph()
    g.add_edge("a", "b", w=100, tau=0)
    g.add_edge("b", "c", w=100, tau=0)
    return g


def test_cri_zero_on_empty_graph():
    g = InfrastructureGraph()
    assert cri(g, constrained=set()) == 0.0


def test_cri_zero_when_no_constraints():
    g = _three_node_graph()
    assert cri(g, constrained=set()) == 0.0


def test_cri_positive_under_cascade_pressure():
    g = _three_node_graph()
    value = cri(g, constrained={"a"}, alpha=0.05)
    assert value > 0
    # a has no upstream so its CPP=0; only b contributes (pressure from a).
    # With tau=0 and share=1, b's CPP=1; CRI = (1/3) * 1 * rho=1 = 1/3.
    assert abs(value - 1 / 3) < 1e-9


def test_cri_breakdown_sums_to_total():
    g = _three_node_graph()
    breakdown = cri_breakdown(g, constrained={"a"}, alpha=0.05)
    total = sum(entry["contribution"] for entry in breakdown.values())
    assert abs(total - cri(g, constrained={"a"}, alpha=0.05)) < 1e-9


def test_cri_respects_criticality_weights():
    g = InfrastructureGraph()
    g.add_edge("a", "b", w=100, tau=0)
    g.add_edge("a", "c", w=100, tau=0)
    g.add_node("b", rho=3.0)  # b is critical
    g.add_node("c", rho=0.5)  # c is redundant
    constrained = {"a"}
    value = cri(g, constrained=constrained, alpha=0.05)
    # b's contribution: 0.5 * 3.0 = 1.5; c's: 0.5 * 0.5 = 0.25; a's: 0
    # CRI = (1.5 + 0.25) / 3 = 0.5833...
    assert abs(value - (1.75 / 3)) < 1e-9
