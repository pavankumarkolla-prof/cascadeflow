"""Tests for CPP (Constraint Propagation Pressure, Eq. 3)."""

import math

import pytest

from cascadeflow.graph import InfrastructureGraph
from cascadeflow.propagation import cpp, cpp_all


def _h100_like_graph() -> InfrastructureGraph:
    g = InfrastructureGraph()
    g.add_edge("gpu_a", "net", w=900, tau=2)
    g.add_edge("gpu_b", "net", w=900, tau=2)
    g.add_edge("net", "mem", w=400, tau=3)
    g.add_edge("net", "pwr", w=200, tau=1)
    return g


def test_cpp_zero_when_no_upstream_constrained():
    g = _h100_like_graph()
    assert cpp(g, "net", constrained=set(), alpha=0.05) == 0.0


def test_cpp_single_upstream_constrained_uses_share_and_decay():
    g = _h100_like_graph()
    # Only gpu_a is constrained; net's CPP comes from gpu_a's share with decay.
    # Share = 900 / 900 = 1 (gpu_a has only one outgoing edge)
    # Decay = exp(-0.05 * 2) = exp(-0.1)
    got = cpp(g, "net", constrained={"gpu_a"}, alpha=0.05)
    assert math.isclose(got, math.exp(-0.1), rel_tol=1e-9)


def test_cpp_sums_multiple_constrained_predecessors():
    g = _h100_like_graph()
    got = cpp(g, "net", constrained={"gpu_a", "gpu_b"}, alpha=0.05)
    expected = 2 * math.exp(-0.1)
    assert math.isclose(got, expected, rel_tol=1e-9)


def test_cpp_decay_attenuates_longer_delays_more():
    g = InfrastructureGraph()
    g.add_edge("u", "short", w=100, tau=1)
    g.add_edge("u", "long", w=100, tau=20)
    short_p = cpp(g, "short", constrained={"u"}, alpha=0.1)
    long_p = cpp(g, "long", constrained={"u"}, alpha=0.1)
    assert short_p > long_p


def test_cpp_share_splits_across_multiple_downstreams():
    g = InfrastructureGraph()
    g.add_edge("u", "a", w=300, tau=0)
    g.add_edge("u", "b", w=700, tau=0)
    # With tau=0, decay=1; a gets 30% of upstream share, b gets 70%.
    assert math.isclose(cpp(g, "a", {"u"}, alpha=0.05), 0.3, rel_tol=1e-9)
    assert math.isclose(cpp(g, "b", {"u"}, alpha=0.05), 0.7, rel_tol=1e-9)


def test_cpp_rejects_unknown_node():
    g = _h100_like_graph()
    with pytest.raises(KeyError):
        cpp(g, "nonexistent", constrained=set(), alpha=0.05)


def test_cpp_rejects_non_positive_alpha():
    g = _h100_like_graph()
    with pytest.raises(ValueError):
        cpp(g, "net", constrained={"gpu_a"}, alpha=0.0)


def test_cpp_all_returns_entry_per_node():
    g = _h100_like_graph()
    pressures = cpp_all(g, constrained={"gpu_a"}, alpha=0.05)
    assert set(pressures.keys()) == g.nodes
    assert pressures["gpu_a"] == 0.0  # gpu_a has no upstream
