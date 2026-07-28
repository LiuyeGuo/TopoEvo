"""Domain prompt abstraction for roles, constraints, decisions, and tools."""
from abc import ABC, abstractmethod
from typing import Any, Dict


class PromptSet(ABC):
    """Static prompt builders for one task domain."""

    @staticmethod
    @abstractmethod
    def get_role() -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_constraint() -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_format() -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_answer_prompt(question: Any) -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_adversarial_answer_prompt(question: Any) -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_query_prompt(question: Any) -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_file_analysis_prompt(query: Any, file: Any) -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_websearch_prompt(query: Any) -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_distill_websearch_prompt(query: Any, results: Any) -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_reflect_prompt(question: Any, answer: Any) -> str:
        ...

    @staticmethod
    def get_react_prompt(question: Any, solutions: Any, feedback: Any) -> str:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_combine_materials(materials: Dict[str, Any]) -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_decision_constraint() -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_decision_role() -> str:
        ...

    @staticmethod
    @abstractmethod
    def get_decision_few_shot() -> str:
        ...
