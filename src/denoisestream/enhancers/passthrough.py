"""Identity enhancer: returns audio unchanged (optionally with a gain).

Useful as a baseline for A/B comparison and for testing the transport without
any DSP in the way.
"""

from __future__ import annotations

import numpy as np

from .base import Enhancer


class PassthroughEnhancer(Enhancer):
    name = "passthrough"

    def __init__(self, sample_rate: int, chunk_samples: int, gain: float = 1.0) -> None:
        super().__init__(sample_rate, chunk_samples)
        self.gain = float(gain)

    def reset(self) -> None:  # no state
        pass

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if self.gain == 1.0:
            return x.copy()
        return np.clip(x * self.gain, -1.0, 1.0).astype(np.float32)

    def process(self, signal: np.ndarray) -> np.ndarray:
        return self.process_chunk(np.asarray(signal, dtype=np.float32).reshape(-1))
