"""Registry for constructing agent graph nodes by name."""
from __future__ import annotations

from typing import Type

from class_registry import ClassRegistry

from topoevo.graph import Node


class AgentRegistry:
    """Register agent classes and construct node instances by name."""

    registry = ClassRegistry()

    @classmethod
    def register(cls, *args, **kwargs):
        """Decorator that registers an agent class."""
        return cls.registry.register(*args, **kwargs)

    @classmethod
    def keys(cls):
        """Return registered agent names."""
        return cls.registry.keys()

    @classmethod
    def get(cls, name: str, *args, **kwargs) -> Node:
        """Construct a node instance by registered name."""
        return cls.registry.get(name, *args, **kwargs)

    @classmethod
    def get_class(cls, name: str) -> Type:
        """Return an agent class by registered name."""
        return cls.registry.get_class(name)
