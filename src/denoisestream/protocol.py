"""Length-prefixed binary framing for streaming float32 audio.

Two endpoints speak this:

* A raw-TCP framing (``build_header`` / ``frame_chunk`` / ``iter_audio_frames``)
  used by the optional low-level TCP transport and exercised by the unit tests.
* The WebSocket transport in :mod:`denoisestream.server` reuses the same chunk
  payload layout (raw little-endian float32) for its binary messages.

Wire format (raw-TCP)::

    header  := magic[8s] sample_rate[u32] chunk_samples[u32]   (16 bytes)
    frame   := num_floats[u32] payload[num_floats * 4 bytes]
    EOS      := num_floats == 0  (no payload)

Everything is little-endian. Floats are IEEE-754 single precision.
"""

from __future__ import annotations

import struct
from typing import AsyncIterator

import numpy as np

from . import config

_HEADER = struct.Struct("<8sII")   # magic, sample_rate, chunk_samples
_LENGTH = struct.Struct("<I")      # num_floats prefix on every frame

HEADER_BYTES = _HEADER.size        # 16
LENGTH_BYTES = _LENGTH.size        # 4


# --- Encoding ---------------------------------------------------------------
def build_header(sample_rate: int, chunk_samples: int) -> bytes:
    """Pack the stream header sent once, before any audio frames."""
    return _HEADER.pack(config.MAGIC, int(sample_rate), int(chunk_samples))


def parse_header(data: bytes) -> tuple[int, int]:
    """Unpack a header, validating the magic. Returns ``(sample_rate, chunk_samples)``."""
    if len(data) != HEADER_BYTES:
        raise ValueError(f"header must be {HEADER_BYTES} bytes, got {len(data)}")
    magic, sample_rate, chunk_samples = _HEADER.unpack(data)
    if magic != config.MAGIC:
        raise ValueError(f"bad magic {magic!r} (wrong protocol or endpoint?)")
    return int(sample_rate), int(chunk_samples)


def frame_chunk(samples: np.ndarray) -> bytes:
    """Pack one mono float32 chunk into a length-prefixed frame.

    Pass an empty array to emit the end-of-stream marker (``num_floats == 0``).
    """
    x = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    n = int(x.size)
    return _LENGTH.pack(n) + (x.tobytes() if n else b"")


def chunk_to_bytes(samples: np.ndarray) -> bytes:
    """Raw float32 payload with no length prefix (used by the WebSocket transport)."""
    return np.ascontiguousarray(samples, dtype=np.float32).reshape(-1).tobytes()


def bytes_to_chunk(payload: bytes) -> np.ndarray:
    """Inverse of :func:`chunk_to_bytes`."""
    return np.frombuffer(payload, dtype=np.float32).copy()


# --- Decoding (raw-TCP) -----------------------------------------------------
async def read_exactly(reader, n: int) -> bytes:
    """Read exactly ``n`` bytes from an ``asyncio`` stream or raise on EOF."""
    parts: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = await reader.read(remaining)
        if not chunk:
            raise ConnectionError("connection closed mid-frame")
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


async def iter_audio_frames(reader) -> AsyncIterator[np.ndarray]:
    """Yield mono float32 chunks from an ``asyncio`` stream until EOS."""
    while True:
        prefix = await read_exactly(reader, LENGTH_BYTES)
        (n,) = _LENGTH.unpack(prefix)
        if n == 0:
            return
        payload = await read_exactly(reader, n * 4)
        yield np.frombuffer(payload, dtype=np.float32).copy()
