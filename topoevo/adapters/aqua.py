"""AQuA task formatting and A-E answer normalization."""
from __future__ import annotations

from typing import Any, Sequence

from topoevo.datasets.aqua_dataset import AQuADataset

from topoevo.adapters.base import TaskAdapter
from topoevo.graph.execution_types import TaskInput


class AQuAAdapter(TaskAdapter):
    """Expose ``AQuADataset`` through the shared task-adapter interface."""

    domain = "aqua"

    def __init__(self, split: str = "train", rows: Sequence[dict] | None = None) -> None:
        self._ds = AQuADataset(split=split, rows=rows)

    def __len__(self) -> int:
        return len(self._ds)

    def task_input(self, index: int) -> TaskInput:
        record = self._ds[index]
        d = AQuADataset.record_to_input(record)
        return TaskInput(task=d["task"], metadata={"split": self._ds._split, "row_index": index})

    def target_label(self, index: int) -> str:
        return AQuADataset.record_to_target_answer(self._ds[index])

    def postprocess_prediction(self, raw_answer: Any) -> str:
        return self._ds.postprocess_answer(raw_answer)
