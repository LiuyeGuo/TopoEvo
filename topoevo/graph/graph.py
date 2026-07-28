"""Multi-agent execution graph with spatial, temporal, and decision nodes."""
import shortuuid
from typing import Any, List, Optional, Dict, Union, Tuple
from abc import ABC
import numpy as np
import torch
import asyncio

from topoevo.graph.node import Node
from topoevo.agents.agent_registry import AgentRegistry
from topoevo.graph.execution_types import (
    Individual,
    RunCost,
    RunResult,
    RunTrace,
    TaskInput,
)
from topoevo.utils.globals import (
    CompletionTokens,
    Cost,
    PromptTokens,
    begin_run_metrics,
    end_run_metrics,
)


class Graph(ABC):
    """
    Build a topology from spatial and temporal edges, schedule nodes in DAG
    order, and aggregate their outputs through a decision node. Evolutionary
    selection and variation remain outside this execution-engine class.
    """

    def __init__(
        self,
        domain: str,
        llm_name: Optional[str],
        agent_names: List[str],
        decision_method: str,
        optimized_spatial: bool = False,
        initial_spatial_probability: float = 0.5,
        fixed_spatial_masks: Optional[List[List[int]]] = None,
        optimized_temporal: bool = False,
        initial_temporal_probability: float = 0.5,
        fixed_temporal_masks: Optional[List[List[int]]] = None,
        node_kwargs: Optional[List[Dict]] = None,
        num_rounds: int = 3,
        max_tries: int = 3,
        max_time: int = 6000,
    ):
        """Initialize graph structure, learnable masks, and the decision node."""
        n = len(agent_names)
        if fixed_spatial_masks is None:
            fixed_spatial_masks = [
                [1 if i != j else 0 for j in range(n)] for i in range(n)
            ]
        if fixed_temporal_masks is None:
            fixed_temporal_masks = [
                [1 for j in range(n)] for i in range(n)
            ]

        fixed_spatial_masks = torch.tensor(fixed_spatial_masks, dtype=torch.float32).view(-1)
        fixed_temporal_masks = torch.tensor(fixed_temporal_masks, dtype=torch.float32).view(-1)

        assert len(fixed_spatial_masks) == n * n, "fixed_spatial_masks size does not match agent count"
        assert len(fixed_temporal_masks) == n * n, "fixed_temporal_masks size does not match agent count"

        self.id: str = shortuuid.ShortUUID().random(length=4)
        self.domain: str = domain
        self.llm_name: str = llm_name
        self.agent_names: List[str] = agent_names
        self.optimized_spatial = optimized_spatial
        self.optimized_temporal = optimized_temporal
        self.decision_node: Node = AgentRegistry.get(
            decision_method, **{"domain": self.domain, "llm_name": self.llm_name}
        )
        self.nodes: Dict[str, Node] = {}
        self.potential_spatial_edges: List[List[str]] = []
        self.potential_temporal_edges: List[List[str]] = []
        self.node_kwargs = node_kwargs if node_kwargs is not None else [{} for _ in agent_names]
        self._num_rounds = num_rounds
        self._max_tries = max_tries
        self._max_time = max_time

        self.init_nodes()
        self.init_potential_edges()

        init_spatial_logit = (
            torch.log(torch.tensor(initial_spatial_probability / (1 - initial_spatial_probability)))
            if optimized_spatial
            else 10.0
        )
        init_temporal_logit = (
            torch.log(torch.tensor(initial_temporal_probability / (1 - initial_temporal_probability)))
            if optimized_temporal
            else 10.0
        )

        self.spatial_masks = torch.nn.Parameter(fixed_spatial_masks, requires_grad=False)
        self.spatial_logits = torch.nn.Parameter(
            torch.ones(len(self.potential_spatial_edges), requires_grad=optimized_spatial) * init_spatial_logit,
            requires_grad=optimized_spatial,
        )
        self.temporal_logits = torch.nn.Parameter(
            torch.ones(len(self.potential_temporal_edges), requires_grad=optimized_temporal) * init_temporal_logit,
            requires_grad=optimized_temporal,
        )
        self.temporal_masks = torch.nn.Parameter(fixed_temporal_masks, requires_grad=False)

    @property
    def spatial_adj_matrix(self) -> np.ndarray:
        """Return the adjacency matrix for current spatial successors."""
        matrix = np.zeros((len(self.nodes), len(self.nodes)))
        for i, node1_id in enumerate(self.nodes):
            for j, node2_id in enumerate(self.nodes):
                if self.nodes[node2_id] in self.nodes[node1_id].spatial_successors:
                    matrix[i, j] = 1
        return matrix

    @property
    def temporal_adj_matrix(self) -> np.ndarray:
        """Return the adjacency matrix for current temporal successors."""
        matrix = np.zeros((len(self.nodes), len(self.nodes)))
        for i, node1_id in enumerate(self.nodes):
            for j, node2_id in enumerate(self.nodes):
                if self.nodes[node2_id] in self.nodes[node1_id].temporal_successors:
                    matrix[i, j] = 1
        return matrix

    @property
    def num_edges(self) -> int:
        """Return the total number of spatial outgoing edges."""
        return sum(len(node.spatial_successors) for node in self.nodes.values())

    @property
    def num_nodes(self) -> int:
        """Return the number of registered nodes."""
        return len(self.nodes)

    def find_node(self, id: str) -> Node:
        """Look up a node by string index."""
        if id in self.nodes:
            return self.nodes[id]
        raise KeyError(f"Node not found: {id}")

    def add_node(self, node: Node) -> Node:
        """Add a node and assign a unique identifier."""
        node_id = node.id if node.id is not None else shortuuid.ShortUUID().random(length=4)
        while node_id in self.nodes:
            node_id = shortuuid.ShortUUID().random(length=4)
        node.id = node_id
        self.nodes[node_id] = node
        return node

    def init_nodes(self) -> None:
        """Instantiate worker nodes from registered agent names."""
        for agent_name, kwargs in zip(self.agent_names, self.node_kwargs):
            if agent_name in AgentRegistry.registry:
                kwargs = dict(kwargs)
                kwargs["domain"] = self.domain
                kwargs["llm_name"] = self.llm_name
                agent_instance = AgentRegistry.get(agent_name, **kwargs)
                self.add_node(agent_instance)

    def init_potential_edges(self) -> None:
        """Enumerate ordered node pairs as candidate spatial and temporal edges."""
        for node1_id in self.nodes:
            for node2_id in self.nodes:
                self.potential_spatial_edges.append([node1_id, node2_id])
                self.potential_temporal_edges.append([node1_id, node2_id])

    def clear_spatial_connection(self) -> None:
        """Clear all spatial adjacency relationships."""
        for node_id in self.nodes:
            self.nodes[node_id].spatial_predecessors = []
            self.nodes[node_id].spatial_successors = []
        self.decision_node.spatial_predecessors = []
        self.decision_node.spatial_successors = []

    def clear_temporal_connection(self) -> None:
        """Clear all temporal adjacency relationships."""
        for node_id in self.nodes:
            self.nodes[node_id].temporal_predecessors = []
            self.nodes[node_id].temporal_successors = []

    def connect_decision_node(self) -> None:
        """Connect every worker to the decision node."""
        for node_id in self.nodes:
            self.nodes[node_id].add_successor(self.decision_node)

    def construct_spatial_connection(
        self, temperature: float = 1.0, threshold: Optional[float] = None
    ) -> torch.Tensor:
        """Construct spatial edges from masks and return accumulated log probability."""
        self.clear_spatial_connection()
        log_parts: List[torch.Tensor] = [torch.tensor(0.0, requires_grad=self.optimized_spatial)]

        for potential_connection, edge_logit, edge_mask in zip(
            self.potential_spatial_edges, self.spatial_logits, self.spatial_masks
        ):
            out_node: Node = self.find_node(potential_connection[0])
            in_node: Node = self.find_node(potential_connection[1])
            if edge_mask == 0.0:
                continue
            if edge_mask == 1.0 and not self.optimized_spatial:
                if not self.check_cycle(in_node, {out_node}):
                    out_node.add_successor(in_node, "spatial")
                continue
            if not self.check_cycle(in_node, {out_node}):
                edge_prob = torch.sigmoid(edge_logit / temperature)
                if threshold is not None:
                    edge_prob = torch.tensor(1.0 if edge_prob > threshold else 0.0)
                if torch.rand(1) < edge_prob:
                    out_node.add_successor(in_node, "spatial")
                    log_parts.append(torch.log(edge_prob))
                else:
                    log_parts.append(torch.log(1.0 - edge_prob))

        return torch.sum(torch.stack(log_parts))

    def construct_temporal_connection(
        self, round: int = 0, temperature: float = 1.0, threshold: Optional[float] = None
    ) -> torch.Tensor:
        """Construct cross-round temporal edges and return their log probability."""
        self.clear_temporal_connection()
        log_parts: List[torch.Tensor] = [torch.tensor(0.0, requires_grad=self.optimized_temporal)]
        if round == 0:
            return torch.sum(torch.stack(log_parts))

        for potential_connection, edge_logit, edge_mask in zip(
            self.potential_temporal_edges, self.temporal_logits, self.temporal_masks
        ):
            out_node: Node = self.find_node(potential_connection[0])
            in_node: Node = self.find_node(potential_connection[1])
            if edge_mask == 0.0:
                continue
            if edge_mask == 1.0 and not self.optimized_temporal:
                if not self.check_cycle(in_node, {out_node}):
                    out_node.add_successor(in_node, "temporal")
                continue
            edge_prob = torch.sigmoid(edge_logit / temperature)
            if threshold is not None:
                edge_prob = torch.tensor(1.0 if edge_prob > threshold else 0.0)
            if torch.rand(1) < edge_prob:
                out_node.add_successor(in_node, "temporal")
                log_parts.append(torch.log(edge_prob))
            else:
                log_parts.append(torch.log(1.0 - edge_prob))

        return torch.sum(torch.stack(log_parts))

    def update_memory(self) -> None:
        """Refresh worker-node memory for the next execution round."""
        for node in self.nodes.values():
            node.update_memory()

    def check_cycle(self, new_node: Node, target_nodes: set) -> bool:
        """Detect whether a candidate spatial connection creates a cycle."""
        if new_node in target_nodes:
            return True
        for successor in new_node.spatial_successors:
            if self.check_cycle(successor, target_nodes):
                return True
        return False

    async def _execute_node_with_retry(
        self,
        node_id: str,
        input: Dict[str, str],
        max_tries: int,
        max_time: int,
    ) -> None:
        """Run one node with retry logic so same-layer nodes can execute concurrently."""
        tries = 0
        while tries < max_tries:
            try:
                await asyncio.wait_for(
                    self.nodes[node_id].async_execute(input),
                    timeout=max_time,
                )
                return
            except Exception as e:
                print(f"Error during execution of node {node_id}: {e}")
                tries += 1

    async def arun(
        self,
        input: Dict[str, str],
        num_rounds: Optional[int] = None,
        max_tries: Optional[int] = None,
        max_time: Optional[int] = None,
        case: bool = False,
    ) -> Union[Tuple[List[Any], torch.Tensor], Tuple[List[Any], torch.Tensor, List[Dict]]]:
        """Execute nodes asynchronously over multiple rounds and run final aggregation."""
        if num_rounds is None:
            num_rounds = self._num_rounds
        if max_tries is None:
            max_tries = self._max_tries
        if max_time is None:
            max_time = self._max_time

        log_probs: torch.Tensor = torch.tensor(0.0)
        all_answers: List[Dict] = []

        for round_idx in range(num_rounds):
            log_probs = log_probs + self.construct_spatial_connection()
            log_probs = log_probs + self.construct_temporal_connection(round_idx)

            in_degree = {node_id: len(node.spatial_predecessors) for node_id, node in self.nodes.items()}
            zero_in_degree_queue = [node_id for node_id, deg in in_degree.items() if deg == 0]
            round_answers: Dict[str, Any] = {}

            while zero_in_degree_queue:
                current_layer = list(zero_in_degree_queue)
                zero_in_degree_queue = []

                await asyncio.gather(
                    *[
                        self._execute_node_with_retry(node_id, input, max_tries, max_time)
                        for node_id in current_layer
                    ]
                )

                next_layer_seen = set()
                for current_node_id in current_layer:
                    for successor in self.nodes[current_node_id].spatial_successors:
                        if successor.id not in self.nodes:
                            continue
                        in_degree[successor.id] -= 1
                        if in_degree[successor.id] == 0 and successor.id not in next_layer_seen:
                            zero_in_degree_queue.append(successor.id)
                            next_layer_seen.add(successor.id)

            for nid, n in self.nodes.items():
                role_key = f"{n.role}{nid}"
                round_answers[role_key] = n.outputs
            all_answers.append(round_answers)
            self.update_memory()

        if self.potential_spatial_edges:
            self.connect_decision_node()
            await self.decision_node.async_execute(input)
            final_answers = self.decision_node.outputs
        else:
            final_answers = list(self.nodes.values())[0].outputs

        if not final_answers:
            final_answers = ["No answer of the decision node"]

        if case:
            return final_answers, log_probs, all_answers
        return final_answers, log_probs

    def update_masks(self, pruning_rate: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Prune edge masks by logits when edges are learnable."""
        if self.optimized_spatial:
            num_edges = (self.spatial_masks > 0).sum()
            num_masks = (self.spatial_masks == 0).sum()
            prune_num = torch.round(num_edges * pruning_rate)
            if prune_num == 0:
                prune_num = 1
            _logits = self.spatial_logits.clone()
            min_logit = _logits.min()
            _logits[self.spatial_masks == 0] = min_logit - 1.0
            sorted_idx = torch.argsort(_logits)
            prune_idx = sorted_idx[: int(prune_num + num_masks)]
            self.spatial_masks[prune_idx] = 0

        if self.optimized_temporal:
            num_edges = (self.temporal_masks > 0).sum()
            num_masks = (self.temporal_masks == 0).sum()
            prune_num = torch.round(num_edges * pruning_rate)
            if prune_num == 0:
                prune_num = 1
            _logits = self.temporal_logits.clone()
            min_logit = _logits.min()
            _logits[self.temporal_masks == 0] = min_logit - 1.0
            sorted_idx = torch.argsort(_logits)
            prune_idx = sorted_idx[: int(prune_num + num_masks)]
            self.temporal_masks[prune_idx] = 0

        return self.spatial_masks, self.temporal_masks

    @classmethod
    def from_individual(
        cls,
        individual: Individual,
        domain: str,
        llm_name: Optional[str],
    ) -> "Graph":
        """Build an executable graph from an evolutionary individual."""
        return cls(
            domain=domain,
            llm_name=llm_name,
            agent_names=individual.agent_names,
            decision_method=individual.decision_method,
            optimized_spatial=individual.optimized_spatial,
            initial_spatial_probability=individual.initial_spatial_probability,
            fixed_spatial_masks=individual.fixed_spatial_masks,
            optimized_temporal=individual.optimized_temporal,
            initial_temporal_probability=individual.initial_temporal_probability,
            fixed_temporal_masks=individual.fixed_temporal_masks,
            node_kwargs=individual.node_kwargs,
            num_rounds=individual.num_rounds,
            max_tries=individual.max_tries,
            max_time=individual.max_time,
        )

    async def run(
        self,
        task: TaskInput,
        collect_cost: bool = True,
    ) -> RunResult:
        """
        Execute the full graph and return the answer, trace, and optional cost.
        Cost is measured from the change in global token and cost counters.
        """
        input_dict: Dict[str, str] = {"task": task.task}
        pt0 = PromptTokens.instance().value
        ct0 = CompletionTokens.instance().value
        c0 = Cost.instance().value
        run_metrics_token = begin_run_metrics()

        try:
            final_answers, log_probs, all_round = await self.arun(
                input_dict,
                num_rounds=self._num_rounds,
                max_tries=self._max_tries,
                max_time=self._max_time,
                case=True,
            )
        finally:
            run_metrics = end_run_metrics(run_metrics_token)

        if isinstance(log_probs, torch.Tensor):
            lp = float(log_probs.detach().cpu().item())
        else:
            lp = float(log_probs)

        trace = RunTrace(
            round_outputs=list(all_round),
            log_prob=lp,
            graph_id=self.id,
            decision_raw=list(final_answers) if final_answers else [],
        )

        cost: Optional[RunCost] = None
        if collect_cost:
            pt1 = PromptTokens.instance().value
            ct1 = CompletionTokens.instance().value
            c1 = Cost.instance().value
            cost = RunCost(
                prompt_tokens=float(run_metrics.prompt_tokens if run_metrics.prompt_tokens else pt1 - pt0),
                completion_tokens=float(
                    run_metrics.completion_tokens if run_metrics.completion_tokens else ct1 - ct0
                ),
                api_cost=float(run_metrics.api_cost if run_metrics.api_cost else c1 - c0),
                num_spatial_edges=int(self.num_edges),
                num_rounds=self._num_rounds,
            )

        return RunResult(answer=final_answers, trace=trace, cost=cost)
