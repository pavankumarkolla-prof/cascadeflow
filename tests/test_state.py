"""Tests for NodeState and constraint-state rule (Eq. 2)."""

import pytest

from cascadeflow.state import NodeState, in_constraint_state


def test_valid_state_construction():
    s = NodeState(u=0.75, q=10, arrival_rate=120.0, service_rate=150.0, t=1.5)
    assert s.u == 0.75
    assert s.q == 10


def test_rejects_utilization_out_of_range():
    with pytest.raises(ValueError):
        NodeState(u=1.5, q=0)
    with pytest.raises(ValueError):
        NodeState(u=-0.01, q=0)


def test_rejects_negative_queue():
    with pytest.raises(ValueError):
        NodeState(u=0.5, q=-3)


def test_constraint_fires_on_utilization_threshold():
    s = NodeState(u=0.90, q=5)
    assert in_constraint_state(s, theta_u=0.85, theta_q=100)


def test_constraint_fires_on_queue_threshold():
    s = NodeState(u=0.50, q=150)
    assert in_constraint_state(s, theta_u=0.85, theta_q=100)


def test_constraint_does_not_fire_below_thresholds():
    s = NodeState(u=0.50, q=10)
    assert not in_constraint_state(s, theta_u=0.85, theta_q=100)


def test_heterogeneous_thresholds_per_class():
    gpu_memory = NodeState(u=0.72, q=0)
    switch = NodeState(u=0.72, q=0)
    # GPU memory: conservative threshold
    assert in_constraint_state(gpu_memory, theta_u=0.70, theta_q=200)
    # Network switch: higher tolerance
    assert not in_constraint_state(switch, theta_u=0.95, theta_q=1000)
