"""Registration and lookup of prompt-set implementations by domain."""
from typing import Type

from class_registry import ClassRegistry

from topoevo.prompt.prompt_set import PromptSet


class PromptSetRegistry:
    """Instantiate prompt sets from string domain names."""

    registry = ClassRegistry()

    @classmethod
    def register(cls, *args, **kwargs):
        """Register a prompt-set class for one domain."""
        return cls.registry.register(*args, **kwargs)

    @classmethod
    def keys(cls):
        """Return registered domain names."""
        return cls.registry.keys()

    @classmethod
    def get(cls, name: str, *args, **kwargs) -> PromptSet:
        """Construct the prompt set registered as ``name``."""
        return cls.registry.get(name, *args, **kwargs)

    @classmethod
    def get_class(cls, name: str) -> Type:
        """Return a registered prompt-set class without instantiating it."""
        return cls.registry.get_class(name)
