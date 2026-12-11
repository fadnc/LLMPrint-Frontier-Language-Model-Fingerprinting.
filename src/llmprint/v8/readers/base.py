"""Common lifecycle contract for independently loaded neural readers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ReaderMetadata:
    """Immutable details required to align and budget a reader."""

    identifier: str
    artifact_version: str
    class_order: tuple[str, ...]
    device: str
    batch_size: int
    max_length: int
    precision: str
    quantization: str | None = None


class BaseReader(ABC):
    """Abstract load/predict/unload lifecycle for a probability reader."""

    metadata: ReaderMetadata

    @abstractmethod
    def load(self) -> None:
        """Load reader weights and tokenizer into the configured runtime."""

    @abstractmethod
    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.floating]:
        """Return a finite row-normalized probability matrix."""

    @abstractmethod
    def unload(self) -> None:
        """Release model resources held by this reader."""
