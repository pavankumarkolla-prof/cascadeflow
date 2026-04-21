"""Tests for InfrastructureGraph."""

import pytest

from cascadeflow.graph import InfrastructureGraph


def test_add_edge_registers_nodes_and_weights():
    g = InfrastructureGraph()
    g.add_edge("gpu_a", "switch_0", w=900.0, tau=2.0)
    assert "gpu_a" in g
    assert "switch_0" in g
    assert g.w[("gpu_a", "switch_0")] == 900.0
    assert g.tau[("gpu_a", "switch_0")] == 2.0


def test_predecessors_and_successors():
    g = InfrastructureGraph()
    g.add_edge("gpu_a", "net", w=900, tau=1)
    g.add_edge("gpu_b", "net", w=900, tau=1)
    g.add_edge("net", "mem", w=400, tau=3)

    assert sorted(g.predecessors("net")) == ["gpu_a", "gpu_b"]
    assert g.successors("net") == ["mem"]
    assert g.predecessors("gpu_a") == []


def test_out_weight_sums_outgoing_edges():
    g = InfrastructureGraph()
    g.add_edge("net", "mem", w=400, tau=3)
    g.add_edge("net", "gpu_a", w=200, tau=1)
    assert g.out_weight("net") == 600


def test_rejects_non_positive_edge_weight():
    g = InfrastructureGraph()
    with pytest.raises(ValueError):
        g.add_edge("a", "b", w=0)
    with pytest.raises(ValueError):
        g.add_edge("a", "b", w=-5)


def test_rejects_negative_tau():
    g = InfrastructureGraph()
    with pytest.raises(ValueError):
        g.add_edge("a", "b", w=1, tau=-1)


def test_criticality_default_and_override():
    g = InfrastructureGraph()
    g.add_edge("a", "b", w=1)
    assert g.rho("a") == 1.0
    g.add_node("critical", rho=2.5)
    assert g.rho("critical") == 2.5
