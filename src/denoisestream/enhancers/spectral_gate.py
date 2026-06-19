"""Spectral-gate enhancer — the default, GPU-free backend.

Thin adapter over :class:`denoisestream.dsp.STFTDenoiser` so it satisfies the
:class:`~denoisestream.enhancers.base.Enhancer` interface.
"""

from __future__ import annotations

import numpy as np

from ..dsp import STFTDenoiser
from .base import Enhancer


class SpectralGateEnhancer(Enhancer):
    name = "spectral-gate"

    def __init__(
        self,
        sample_rate: int,
        chunk_samples: int,
        *,
        oversubtraction: float = 1.5,
        gain_floor: float = 0.10,
    ) -> None:
        super().__init__(sample_rate, chunk_samples)
        self._engine = STFTDenoiser(
            hop=chunk_samples,
            oversubtraction=oversubtraction,
            gain_floor=gain_floor,
        )

    def reset(self) -> None:
        self._engine.reset()

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        return self._engine.process_chunk(chunk)

    def process(self, signal: np.ndarray) -> np.ndarray:
        return self._engine.process(np.asarray(signal, dtype=np.float32).reshape(-1))
