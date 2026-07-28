"""Abstract LLM interface for synchronous and asynchronous generation."""
from abc import ABC, abstractmethod
from typing import List, Union, Optional

from topoevo.llm.format import Message


class LLM(ABC):
    """Base class for model backends resolved through the registry."""

    DEFAULT_MAX_TOKENS = 1000
    DEFAULT_TEMPERATURE = 0.2
    DEFUALT_NUM_COMPLETIONS = 1

    @abstractmethod
    async def agen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:
        """Generate one or more responses asynchronously."""
        pass

    @abstractmethod
    def gen(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
        ) -> Union[List[str], str]:
        """Generate a response synchronously."""
        pass
