"""SVAMP dataset adapter: word-problem inputs and numeric answers."""
from __future__ import annotations

from typing import Any, Sequence

from topoevo.datasets.svamp_dataset import SVAMPDataset

from topoevo.adapters.base import TaskAdapter
from topoevo.graph.execution_types import TaskInput


class SVAMPAdapter(TaskAdapter):
    """Wrap ``SVAMPDataset`` with the generic TaskAdapter interface."""

    domain = "svamp"

    def __init__(self, split: str = "train", rows: Sequence[dict] | None = None) -> None:
        self._ds = SVAMPDataset(split=split, rows=rows)

    def __len__(self) -> int:
        return len(self._ds)

    def task_input(self, index: int) -> TaskInput:
        record = self._ds[index]
        data = SVAMPDataset.record_to_input(record)
        metadata = {
            "split": self._ds._split,
            "row_index": index,
            "type": record.get("Type", ""),
            "equation": record.get("Equation", ""),
        }
        return TaskInput(task=data["task"], metadata=metadata)

    def target_label(self, index: int) -> str:
        return SVAMPDataset.record_to_target_answer(self._ds[index])

    def postprocess_prediction(self, raw_answer: Any) -> str:
        return self._ds.postprocess_answer(raw_answer)
