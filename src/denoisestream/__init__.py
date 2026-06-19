"""Real-time microphone denoising over the network.

A mic-side client streams 20 ms audio chunks to a server that removes
background noise and streams the cleaned audio back — low enough latency to
monitor live, with optional before/after recording.

Public API surface used by the CLIs and tests lives in:

* :mod:`denoisestream.config`    – the client/server contract (rate, chunk size).
* :mod:`denoisestream.protocol`  – binary framing.
* :mod:`denoisestream.enhancers` – pluggable denoising backends.
"""

from __future__ import annotations

from . import audio_io, config, protocol
from .enhancers import Enhancer, build

__version__ = "0.1.0"

__all__ = ["audio_io", "config", "protocol", "Enhancer", "build", "__version__"]
