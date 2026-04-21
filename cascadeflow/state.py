"""Node resource-state vector s_i(t) = [u, q, lambda, delta] and constraint-onset rule.

Implements Eq. 1 and Eq. 2 of the paper.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NodeState:
    """Resource state at time t for a single infrastructure node.

    Attributes:
        u: Normalized utilization in [0, 1].
        q: Queue depth in pending operations, q >= 0.
        arrival_rate: lambda_i(t), requests/sec arriving at the node.
        service_rate: delta_i(t), requests/sec the node processes under load.
        t: Observation timestamp (seconds since some epoch).
    """

    u: float
    q: float
    arrival_rate: float = 0.0
    service_rate: float = 0.0
    t: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.u <= 1.0:
            raise ValueError(f"utilization u must be in [0,1], got {self.u}")
        if self.q < 0:
            raise ValueError(f"queue depth q must be >= 0, got {self.q}")


def in_constraint_state(s: NodeState, theta_u: float, theta_q: float) -> bool:
    """Eq. 2 — node enters constraint state iff u >= theta_u OR q >= theta_q.

    Heterogeneous thresholds per the paper's Principle 2: GPU memory controllers
    and fabric switches saturate at different utilization regimes, so callers
    should supply per-node-class (theta_u, theta_q) pairs.
    """
    if not 0.0 < theta_u <= 1.0:
        raise ValueError(f"theta_u must be in (0,1], got {theta_u}")
    if theta_q < 0:
        raise ValueError(f"theta_q must be >= 0, got {theta_q}")
    return (s.u >= theta_u) or (s.q >= theta_q)
