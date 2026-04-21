"""Tests for CascadeFlow: A Predictive Framework for AI Infrastructure Constraint Propagation."""

import pytest
sys_path_added = True
import sys
sys.path.insert(0, ".")

from src.core import CascadeflowAPredictiveFramFramework, Result


@pytest.fixture
def framework():
    return CascadeflowAPredictiveFramFramework(config={"method": "test"})


@pytest.fixture
def sample_data():
    return [
        {"name": "a", "value": 10.0},
        {"name": "b", "value": 20.0},
        {"name": "c", "value": 30.0},
    ]


def test_run_returns_results(framework, sample_data):
    results = framework.run(sample_data)
    assert len(results) == 3
    assert all(isinstance(r, Result) for r in results)


def test_metrics_computed(framework, sample_data):
    results = framework.run(sample_data)
    assert results[0].metric == 10.0
    assert results[1].metric == 20.0


def test_latency_positive(framework, sample_data):
    results = framework.run(sample_data)
    assert all(r.latency_ms >= 0 for r in results)


def test_summary_stats(framework, sample_data):
    framework.run(sample_data)
    s = framework.summary()
    assert s["count"] == 3
    assert s["avg_metric"] == 20.0


def test_empty_input(framework):
    results = framework.run([])
    assert len(results) == 0
    assert framework.summary()["count"] == 0
