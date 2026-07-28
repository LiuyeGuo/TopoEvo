"""Registry for visual LLM implementations."""
from typing import Optional
from class_registry import ClassRegistry

from topoevo.llm.visual_llm import VisualLLM


class VisualLLMRegistry:
    """Registry of ``VisualLLM`` subclasses."""

    registry = ClassRegistry()

    @classmethod
    def register(cls, *args, **kwargs):
        """Register a visual-model implementation."""
        return cls.registry.register(*args, **kwargs)
    
    @classmethod
    def keys(cls):
        """Return registered implementation keys."""
        return cls.registry.keys()

    @classmethod
    def get(cls, model_name: Optional[str] = None) -> VisualLLM:
        """Resolve GPT-4V-style and mock visual backends."""
        if model_name is None:
            model_name = "gpt-4-vision-preview"

        if model_name == 'mock':
            model = cls.registry.get(model_name)
        else: # any version of GPT4VChat like "gpt-4-vision-preview"
            model = cls.registry.get('GPT4VChat', model_name)

        return model
