"""CascadeFlow: A Predictive Framework for AI Infrastructure Constraint Propagation — basic usage example."""

import sys
sys.path.insert(0, ".")

from src.core import CascadeflowAPredictiveFramFramework

# Sample data
data = [
    {"name": "test_1", "value": 42.5, "complexity": 3},
    {"name": "test_2", "value": 87.1, "complexity": 7},
    {"name": "test_3", "value": 23.8, "complexity": 2},
    {"name": "test_4", "value": 95.2, "complexity": 9},
    {"name": "test_5", "value": 61.0, "complexity": 5},
]

framework = CascadeflowAPredictiveFramFramework(config={"method": "default"})
results = framework.run(data)

print(f"Processed {len(results)} items")
for r in results:
    print(f"  {r.metadata['name']}: metric={r.metric:.2f}, latency={r.latency_ms:.3f}ms")

summary = framework.summary()
print(f"\nSummary: {summary}")
