"""HumanEval adapter bridging dataset rows to TaskAdapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from topoevo.datasets.humaneval_dataset import DATA_PATH, HumanEvalDataset

from topoevo.adapters.base import TaskAdapter
from topoevo.graph.execution_types import TaskInput


class HumanEvalAdapter(TaskAdapter):
    """Wrap HumanEval rows for graph execution and evaluation."""

    domain = "humaneval"

    def __init__(self, rows: Sequence[dict] | None = None, path: str | Path = DATA_PATH) -> None:
        self._ds = HumanEvalDataset(rows=rows, path=path)

    def __len__(self) -> int:
        return len(self._ds)

    def task_input(self, index: int) -> TaskInput:
        record = self._ds[index]
        d = HumanEvalDataset.record_to_input(record)
        target = HumanEvalDataset.record_to_target(record)
        return TaskInput(task=d["task"], metadata={"row_index": index, **target})

    def target_label(self, index: int) -> dict[str, str]:
        return HumanEvalDataset.record_to_target(self._ds[index])

    def postprocess_prediction(self, raw_answer: Any) -> str:
        return self._ds.postprocess_answer(raw_answer)
