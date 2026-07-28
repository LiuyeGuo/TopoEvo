"""MAWPS dataset adapter: arithmetic word-problem inputs and numeric answers."""
from __future__ import annotations

from typing import Any, Sequence

from topoevo.datasets.mawps_dataset import MAWPSDataset

from topoevo.adapters.base import TaskAdapter
from topoevo.graph.execution_types import TaskInput


class MAWPSAdapter(TaskAdapter):
    """Wrap ``MAWPSDataset`` with the generic TaskAdapter interface."""

    domain = "mawps"

    def __init__(
        self,
        dataset: str = "MultiArith",
        split: str = "train",
        *,
        rows: Sequence[dict] | None = None,
        split_seed: int = 42,
        train_size: int = 10,
        test_size: int = 100,
    ) -> None:
        self._ds = MAWPSDataset(
            dataset=dataset,
            split=split,
            rows=rows,
            split_seed=split_seed,
            train_size=train_size,
            test_size=test_size,
        )

    def __len__(self) -> int:
        return len(self._ds)

    def task_input(self, index: int) -> TaskInput:
        record = self._ds[index]
        data = MAWPSDataset.record_to_input(record)
        metadata = {
            "split": self._ds._split,
            "row_index": index,
            "dataset": record.get("dataset", ""),
            "question_index": record.get("iIndex", index),
        }
        return TaskInput(task=data["task"], metadata=metadata)

    def target_label(self, index: int) -> str:
        return MAWPSDataset.record_to_target_answer(self._ds[index])

    def postprocess_prediction(self, raw_answer: Any) -> str:
        return self._ds.postprocess_answer(raw_answer)
