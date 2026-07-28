"""Base class for schedulable execution-graph nodes."""
import asyncio
import shortuuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from topoevo.utils.globals import CompletionTokens, Cost, PromptTokens

# Spatial edges communicate within a round; temporal edges carry cross-round memory.
EdgeKind = Literal["spatial", "temporal"]


def _latest_output_from_values(outputs: Any) -> Any:
    """Return a node's most recent output."""
    if isinstance(outputs, list):
        if len(outputs) == 0:
            return None
        return outputs[-1]
    return outputs


def _truncate_for_log(value: Any, limit: int = 1200) -> str:
    """Compress node output into a bounded single-line log message."""
    text = str(value)
    text = text.replace("\r", "\\r").replace("\n", "\\n")
    if len(text) > limit:
        return text[:limit] + "...<truncated>"
    return text


def _summarize_for_memory(value: Any, char_limit: int = 1200, max_lines: int = 8) -> Any:
    """Compress output before storing it as cross-round memory."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    text = value.strip()
    if not text:
        return ""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        lines = [text]
    head = lines[:max_lines]
    summary = "\n".join(head)
    final_line = lines[-1]
    if final_line and final_line not in head:
        summary += f"\nFinal line: {final_line}"
    if len(summary) > char_limit:
        summary = summary[:char_limit].rstrip() + "...<summary_truncated>"
    return summary


class Node(ABC):
    """
    Base execution-engine node that maintains spatial and temporal connections,
    aggregates predecessor information, and delegates inference to subclasses.
    Evolutionary selection and variation are intentionally handled elsewhere.
    """

    def __init__(
        self,
        id: Optional[str],
        agent_name: str = "",
        domain: str = "",
        llm_name: str = "",
        prompt_hint: str = "",
    ) -> None:
        """Bind node identity, domain, model, adjacency lists, and memory."""
        self.id: str = id if id is not None else shortuuid.ShortUUID().random(length=4)
        self.agent_name: str = agent_name
        self.domain: str = domain
        self.llm_name: str = llm_name
        self.prompt_hint: str = str(prompt_hint or "").strip()
        self.spatial_predecessors: List["Node"] = []
        self.spatial_successors: List["Node"] = []
        self.temporal_predecessors: List["Node"] = []
        self.temporal_successors: List["Node"] = []
        self.inputs: List[Any] = []
        self.outputs: List[Any] = []
        self.raw_inputs: List[Any] = []
        self.role: str = ""
        self.last_memory: Dict[str, List[Any]] = {
            "inputs": [],
            "outputs": [],
            "raw_inputs": [],
        }

    def apply_prompt_hint(self, system_prompt: str) -> str:
        """Append an evolved prompt hint to the node's system prompt."""
        base = str(system_prompt or "")
        if not self.prompt_hint:
            return base
        if not base.strip():
            return f"Additional instruction from evolution:\n{self.prompt_hint}"
        return f"{base.rstrip()}\n\nAdditional instruction from evolution:\n{self.prompt_hint}"

    @property
    def node_name(self) -> str:
        """Return the node's Python class name."""
        return self.__class__.__name__

    def __repr__(self) -> str:
        """Return a compact readable representation."""
        return f"<{self.node_name} id={self.id!r} agent_name={self.agent_name!r}>"

    def add_predecessor(self, operation: "Node", st: EdgeKind = "spatial") -> None:
        """Register an incoming edge and update the predecessor's successors."""
        if st == "spatial" and operation not in self.spatial_predecessors:
            self.spatial_predecessors.append(operation)
            operation.spatial_successors.append(self)
        elif st == "temporal" and operation not in self.temporal_predecessors:
            self.temporal_predecessors.append(operation)
            operation.temporal_successors.append(self)

    def add_successor(self, operation: "Node", st: EdgeKind = "spatial") -> None:
        """Register an outgoing edge and update the successor's predecessors."""
        if st == "spatial" and operation not in self.spatial_successors:
            self.spatial_successors.append(operation)
            operation.spatial_predecessors.append(self)
        elif st == "temporal" and operation not in self.temporal_successors:
            self.temporal_successors.append(operation)
            operation.temporal_predecessors.append(self)

    def remove_predecessor(self, operation: "Node", st: EdgeKind = "spatial") -> None:
        """Remove an incoming edge if present."""
        if st == "spatial" and operation in self.spatial_predecessors:
            self.spatial_predecessors.remove(operation)
            operation.spatial_successors.remove(self)
        elif st == "temporal" and operation in self.temporal_predecessors:
            self.temporal_predecessors.remove(operation)
            operation.temporal_successors.remove(self)

    def remove_successor(self, operation: "Node", st: EdgeKind = "spatial") -> None:
        """Remove an outgoing edge if present."""
        if st == "spatial" and operation in self.spatial_successors:
            self.spatial_successors.remove(operation)
            operation.spatial_predecessors.remove(self)
        elif st == "temporal" and operation in self.temporal_successors:
            self.temporal_successors.remove(operation)
            operation.temporal_predecessors.remove(self)

    def clear_connections(self) -> None:
        """Clear all spatial and temporal edge references."""
        self.spatial_predecessors = []
        self.spatial_successors = []
        self.temporal_predecessors = []
        self.temporal_successors = []

    def update_memory(self) -> None:
        """Store a compact state snapshot for temporal successors."""
        self.last_memory["inputs"] = self.inputs
        self.last_memory["outputs"] = [_summarize_for_memory(output) for output in self.outputs]
        self.last_memory["raw_inputs"] = self.raw_inputs

    def _info_from_predecessors(
        self, predecessors: List["Node"], use_last_memory: bool
    ) -> Dict[str, Dict[str, Any]]:
        """Collect predecessor roles and latest outputs by node ID."""
        out: Dict[str, Dict[str, Any]] = {}
        for pred in predecessors:
            if use_last_memory:
                raw = pred.last_memory.get("outputs", [])
            else:
                raw = pred.outputs
            pred_output = _latest_output_from_values(raw)
            if pred_output is None and isinstance(raw, list) and len(raw) == 0:
                continue
            out[pred.id] = {"role": pred.role, "output": pred_output}
        return out

    def get_spatial_info(self) -> Dict[str, Dict[str, Any]]:
        """Collect current-round outputs from spatial predecessors."""
        return self._info_from_predecessors(self.spatial_predecessors, use_last_memory=False)

    def get_temporal_info(self) -> Dict[str, Dict[str, Any]]:
        """Collect previous-round outputs from temporal predecessors."""
        return self._info_from_predecessors(self.temporal_predecessors, use_last_memory=True)

    def execute(self, input: Any, **kwargs: Any) -> List[Any]:
        """Aggregate predecessor data and execute the synchronous node path."""
        self.outputs = []
        spatial_info = self.get_spatial_info()
        temporal_info = self.get_temporal_info()
        self.raw_inputs = [input] if not isinstance(input, list) else input
        self.inputs = self.raw_inputs
        pt0 = PromptTokens.instance().value
        ct0 = CompletionTokens.instance().value
        cost0 = Cost.instance().value
        result = self._execute(input, spatial_info, temporal_info, **kwargs)
        results = [result] if not isinstance(result, list) else result
        self.outputs.extend(results)
        self._log_outputs(pt0, ct0, cost0)
        return self.outputs

    async def async_execute(self, input: Any, **kwargs: Any) -> List[Any]:
        """Aggregate predecessor data and execute the asynchronous node path."""
        self.outputs = []
        spatial_info = self.get_spatial_info()
        temporal_info = self.get_temporal_info()
        self.raw_inputs = [input] if not isinstance(input, list) else input
        self.inputs = self.raw_inputs
        pt0 = PromptTokens.instance().value
        ct0 = CompletionTokens.instance().value
        cost0 = Cost.instance().value
        tasks = [
            asyncio.create_task(self._async_execute(input, spatial_info, temporal_info, **kwargs))
        ]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        for r in results:
            chunk = [r] if not isinstance(r, list) else r
            self.outputs.extend(chunk)
        self._log_outputs(pt0, ct0, cost0)
        return self.outputs

    def _log_outputs(self, pt0: float, ct0: float, cost0: float) -> None:
        """Log agent identity, role, output, and incremental resource use."""
        latest = _latest_output_from_values(self.outputs)
        if latest is None:
            return
        prompt_delta = float(PromptTokens.instance().value - pt0)
        completion_delta = float(CompletionTokens.instance().value - ct0)
        cost_delta = float(Cost.instance().value - cost0)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"[{now}] [agent] name={self.agent_name} role={self.role or self.node_name} id={self.id} "
            f"prompt_tokens={prompt_delta:.0f} completion_tokens={completion_delta:.0f} "
            f"api_cost={cost_delta:.6f} "
            f"output={_truncate_for_log(latest)}",
            flush=True,
        )

    @abstractmethod
    def _execute(
        self,
        input: Any,
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        """Implement synchronous inference or tool execution in subclasses."""
        ...

    @abstractmethod
    async def _async_execute(
        self,
        input: Any,
        spatial_info: Dict[str, Any],
        temporal_info: Dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        """Implement asynchronous inference or tool execution in subclasses."""
        ...

    # Subclasses may implement synchronous or asynchronous input processing, so
    # no abstract declaration is used here to avoid coroutine signature conflicts.
