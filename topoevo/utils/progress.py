"""Lightweight stderr progress bar without a tqdm dependency."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import TextIO


@dataclass
class ProgressBar:
    """Simple text progress bar."""

    label: str
    total: int
    width: int = 24
    stream: TextIO = field(default_factory=lambda: sys.stderr)

    def render(self, current: int, done: bool = False) -> None:
        """Render the current progress and terminate the line when complete."""
        total = max(int(self.total), 1)
        current = max(0, min(int(current), total))
        ratio = current / total
        filled = int(round(ratio * self.width))
        if filled >= self.width:
            bar = "=" * self.width
        else:
            bar = "=" * filled + ">" + " " * (self.width - filled - 1)
        self.stream.write(f"\r{self.label} [{bar}] {current}/{self.total}")
        if done:
            self.stream.write("\n")
        self.stream.flush()
