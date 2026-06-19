"""Enhancer backends and a small factory to build them by name."""

from __future__ import annotations

from .. import config
from .base import Enhancer
from .passthrough import PassthroughEnhancer
from .spectral_gate import SpectralGateEnhancer

#: Names accepted by ``--enhancer`` / the ``build`` factory.
AVAILABLE = ("spectral-gate", "passthrough", "deepfilternet")


def build(
    name: str,
    sample_rate: int = config.SAMPLE_RATE,
    chunk_samples: int = config.CHUNK_SAMPLES,
) -> Enhancer:
    """Construct an enhancer by name. ``deepfilternet`` is imported lazily."""
    if name == "spectral-gate":
        return SpectralGateEnhancer(sample_rate, chunk_samples)
    if name == "passthrough":
        return PassthroughEnhancer(sample_rate, chunk_samples)
    if name == "deepfilternet":
        from .deepfilternet import DeepFilterNetEnhancer  # lazy: avoids torch import

        return DeepFilterNetEnhancer(sample_rate, chunk_samples)
    raise ValueError(f"unknown enhancer {name!r}; choose from {AVAILABLE}")


__all__ = [
    "Enhancer",
    "PassthroughEnhancer",
    "SpectralGateEnhancer",
    "AVAILABLE",
    "build",
]
