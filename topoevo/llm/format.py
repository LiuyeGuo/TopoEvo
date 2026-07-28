"""OpenAI-compatible chat messages and lightweight status counters."""
import dataclasses
from typing import List, Literal

MessageRole = Literal["system", "user", "assistant"]

@dataclasses.dataclass()
class Message:
    """One chat message containing a role and text content."""

    role: MessageRole
    content: str

@dataclasses.dataclass
class Status:
    """Generic counters for started, running, successful, and failed tasks."""

    started: int = 0
    in_progress: int = 0
    succeeded: int = 0
    failed: int = 0
