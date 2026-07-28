"""MMLU task formatting and option-answer normalization."""
from __future__ import annotations

from typing import Any

from topoevo.datasets.mmlu_dataset import MMLUDataset

from topoevo.adapters.base import TaskAdapter
from topoevo.graph.execution_types import TaskInput


class MMLUAdapter(TaskAdapter):
    """Expose ``MMLUDataset`` through the shared task-adapter interface."""

    domain = "mmlu"

    def __init__(self, split: str = "dev", subset: str = "all") -> None:
        """Load the requested dataset split."""
        self._ds = MMLUDataset(split, subset=subset)

    def __len__(self) -> int:
        """Return the number of samples in the current split."""
        return len(self._ds)

    def task_input(self, index: int) -> TaskInput:
        """Format one record as model-readable task text."""
        record = self._ds[index]
        d = MMLUDataset.record_to_input(record)
        return TaskInput(task=d["task"])

    def target_label(self, index: int) -> str:
        """Return the correct option label."""
        return MMLUDataset.record_to_target_answer(self._ds[index])

    def postprocess_prediction(self, raw_answer: Any) -> str:
        """Extract and normalize an option label from model output."""
        return self._ds.postprocess_answer(raw_answer)
