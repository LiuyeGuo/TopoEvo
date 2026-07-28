"""Shared task-input, label, and prediction postprocessing interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from topoevo.graph.execution_types import TaskInput


class TaskAdapter(ABC):
    """Bridge between a dataset and the executable agent graph."""

    domain: str

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of samples."""

    @abstractmethod
    def task_input(self, index: int) -> TaskInput:
        """Build graph input text and optional metadata for one sample."""

    @abstractmethod
    def target_label(self, index: int) -> str:
        """Return the target label used for evaluation."""

    @abstractmethod
    def postprocess_prediction(self, raw_answer: Any) -> str:
        """Normalize raw decision output for comparison with the target label."""
