"""Tiny WAV helpers (stdlib ``wave`` only) for mono float32 audio."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> None:
    """Write mono int16 WAV from float32 samples in [-1, 1]."""
    pcm16 = _to_pcm16(samples)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm16.tobytes())


def encode_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    """Return WAV file bytes (used by the HTTP batch endpoint)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(_to_pcm16(samples).tobytes())
    return buf.getvalue()


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes to ``(mono_float32, sample_rate)``."""
    with wave.open(io.BytesIO(data)) as w:
        sr = w.getframerate()
        n_channels = w.getnchannels()
        sample_width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sample_width == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        x = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        raise ValueError(f"unsupported sample width: {sample_width} bytes")
    if n_channels > 1:
        x = x.reshape(-1, n_channels).mean(axis=1)
    return x.astype(np.float32), int(sr)


def _to_pcm16(samples: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)
