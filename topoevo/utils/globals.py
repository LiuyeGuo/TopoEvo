"""Global runtime counters for API cost, tokens, and optional tokenizers."""
import sys
import random
import os
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Optional, Union, Literal, List
from transformers import AutoTokenizer

class Singleton:
    """Minimal lazily initialized singleton base class."""

    _instance = None

    @classmethod
    def instance(cls,*args, **kwargs):
        """Return the global instance, creating it when necessary."""
        if cls._instance is None:
            cls._instance = cls(*args, **kwargs)
        return cls._instance
    
    def reset(self):
        """Reset the numeric ``value`` counter."""
        self.value = 0.0

class Cost(Singleton):
    """Accumulate estimated API monetary cost."""

    def __init__(self):
        self.value = 0.0

class PromptTokens(Singleton):
    """Accumulate prompt-token usage."""

    def __init__(self):
        self.value = 0.0

class CompletionTokens(Singleton):
    """Accumulate completion-token usage."""

    def __init__(self):
        self.value = 0.0

class Time(Singleton):
    """Reserved timestamp or duration state."""

    def __init__(self):
        self.value = ""

class Mode(Singleton):
    """Reserved runtime-mode state."""

    def __init__(self):
        self.value = ""

class Tokenizer(Singleton):
    """Lazily load a Hugging Face tokenizer by model name."""

    def __init__(self, model):
        self.tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)
        self.value = ""

class Deepseek_Tokenizer(Singleton):
    """Optional locally configured tokenizer for DeepSeek models."""

    def __init__(self, model):
        tokenizer_path = os.getenv("DEEPSEEK_TOKENIZER_PATH", "").strip()
        self.tokenizer = (
            AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True)
            if tokenizer_path
            else None
        )
        self.value = ""


@dataclass
class RunMetrics:
    """Per-run token and cost counters that remain correct under concurrency."""

    prompt_tokens: float = 0.0
    completion_tokens: float = 0.0
    api_cost: float = 0.0


_RUN_METRICS: ContextVar[Optional[RunMetrics]] = ContextVar("run_metrics", default=None)


def begin_run_metrics() -> Token:
    """Start a run-local accounting scope for the current async task."""
    return _RUN_METRICS.set(RunMetrics())


def current_run_metrics() -> Optional[RunMetrics]:
    """Return the current run-local accounting scope, if one exists."""
    return _RUN_METRICS.get()


def end_run_metrics(token: Token) -> RunMetrics:
    """Close the current run-local accounting scope and return its totals."""
    metrics = _RUN_METRICS.get()
    _RUN_METRICS.reset(token)
    return metrics if metrics is not None else RunMetrics()
