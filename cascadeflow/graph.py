"""Infrastructure dependency graph G = (V, E, w, tau).

Implements the formal model from Section III-A of the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class InfrastructureGraph:
    """Weighted directed graph encoding AI-infrastructure resource dependencies.

    Attributes:
        nodes: Finite set V of infrastructure node IDs (e.g., "gpu_a", "switch_0").
        edges: Set E of directed edges (u, v) meaning resource flows from u to v.
        w: Baseline throughput capacity w: E -> R+ (e.g., GB/s for interconnects).
        tau: Propagation delay tau: E -> R>=0 (milliseconds).
        criticality: Per-node criticality weight rho(v) for CRI aggregation.
            rho > 1 for critical-path nodes, rho < 1 for redundant/failover nodes.
    """

    nodes: set[str] = field(default_factory=set)
    edges: set[tuple[str, str]] = field(default_factory=set)
    w: dict[tuple[str, str], float] = field(default_factory=dict)
    tau: dict[tuple[str, str], float] = field(default_factory=dict)
    criticality: dict[str, float] = field(default_factory=dict)

    def add_node(self, v: str, rho: float = 1.0) -> None:
        self.nodes.add(v)
        self.criticality[v] = rho

    def add_edge(self, u: str, v: str, w: float, tau: float = 0.0) -> None:
        """Add directed edge u->v with throughput weight w and delay tau."""
        if w <= 0:
            raise ValueError(f"edge weight must be > 0, got {w}")
        if tau < 0:
            raise ValueError(f"propagation delay must be >= 0, got {tau}")
        self.nodes.update([u, v])
        self.criticality.setdefault(u, 1.0)
        self.criticality.setdefault(v, 1.0)
        self.edges.add((u, v))
        self.w[(u, v)] = float(w)
        self.tau[(u, v)] = float(tau)

    def predecessors(self, v: str) -> list[str]:
        """N^-(v): direct upstream nodes feeding v."""
        return [u for (u, x) in self.edges if x == v]

    def successors(self, u: str) -> list[str]:
        """N^+(u): direct downstream nodes fed by u."""
        return [v for (x, v) in self.edges if x == u]

    def out_weight(self, u: str) -> float:
        """Sum_k w(u, v_k) used as normalizer in CPP (Eq. 3)."""
        return sum(self.w[e] for e in self.edges if e[0] == u)

    def rho(self, v: str) -> float:
        return self.criticality.get(v, 1.0)

    def __len__(self) -> int:
        return len(self.nodes)

    def __contains__(self, v: str) -> bool:
        return v in self.nodes
