"""GSM8K dataset adapter: grade-school word-problem inputs and numeric answers."""
from __future__ import annotations

from typing import Any, Sequence

from topoevo.datasets.gsm8k_dataset import GSM8KDataset

from topoevo.adapters.base import TaskAdapter
from topoevo.graph.execution_types import TaskInput


class GSM8KAdapter(TaskAdapter):
    """Wrap ``GSM8KDataset`` with the generic TaskAdapter interface."""

    domain = "gsm8k"

    def __init__(self, split: str = "train", rows: Sequence[dict] | None = None) -> None:
        self._ds = GSM8KDataset(split=split, rows=rows)

    def __len__(self) -> int:
        return len(self._ds)

    def task_input(self, index: int) -> TaskInput:
        record = self._ds[index]
        data = GSM8KDataset.record_to_input(record)
        metadata = {
            "split": self._ds._split,
            "row_index": index,
            "question": record.get("question", ""),
        }
        return TaskInput(task=data["task"], metadata=metadata)

    def target_label(self, index: int) -> str:
        return GSM8KDataset.record_to_target_answer(self._ds[index])

    def postprocess_prediction(self, raw_answer: Any) -> str:
        return self._ds.postprocess_answer(raw_answer)
