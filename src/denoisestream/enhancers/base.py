"""The :class:`Enhancer` interface every backend implements.

The server is decoupled from *how* audio is cleaned: it just calls
``process_chunk`` (streaming) or ``process`` (batch). Swap the backend with
``--enhancer`` and nothing else changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Enhancer(ABC):
    """Stateful audio enhancer. One instance serves one stream/request."""

    #: Short identifier reported by ``GET /health`` (e.g. ``"spectral-gate"``).
    name: str = "enhancer"

    def __init__(self, sample_rate: int, chunk_samples: int) -> None:
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)

    @abstractmethod
    def reset(self) -> None:
        """Drop per-stream state so the instance can be reused on a new stream."""

    @abstractmethod
    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Process one ``chunk_samples``-length block; return the same length."""

    def process(self, signal: np.ndarray) -> np.ndarray:
        """Process a whole signal offline (batch). Returns the same length.

        Default implementation streams the signal through ``process_chunk`` in
        ``chunk_samples`` blocks. Backends with a better offline path override it.
        """
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        self.reset()
        hop = self.chunk_samples
        n_pad = (-x.size) % hop
        padded = np.concatenate([x, np.zeros(n_pad, dtype=np.float32)])
        out = [self.process_chunk(padded[i : i + hop]) for i in range(0, padded.size, hop)]
        return np.concatenate(out)[: x.size] if out else x
