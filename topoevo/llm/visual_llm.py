"""Abstract multimodal LLM interface for image and video inputs."""
from abc import ABC, abstractmethod
from typing import Optional


class VisualLLM(ABC):
    """Base interface for visual or multimodal generation."""

    @abstractmethod
    def gen(self,
            task: Optional[str] = None,
            img: Optional[str] = None) -> str:
        """Generate text from an optional task and image path."""
        pass

    @abstractmethod
    def gen_video(self,
                  task: Optional[str] = None,
                  video: Optional[str] = None) -> str:
        """Generate text from an optional video input."""
        pass
