"""Engineering constraints for topology evolution and execution."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvolutionConstraints:
    """Bounds enforced during genotype sampling and mutation."""

    max_agents: int = 5
    min_agents: int = 2
    max_edges: int = 32
    max_num_rounds: int = 5
    min_num_rounds: int = 1

    def clamp_num_agents(self, n: int) -> int:
        """Clamp the number of agents to the configured range."""
        return max(self.min_agents, min(n, self.max_agents))

    def clamp_edges(self, n_edges: int) -> int:
        """Clamp the number of edges to the configured maximum."""
        return min(n_edges, self.max_edges)

    def clamp_rounds(self, r: int) -> int:
        """Clamp graph execution rounds to the configured range."""
        return max(self.min_num_rounds, min(r, self.max_num_rounds))
