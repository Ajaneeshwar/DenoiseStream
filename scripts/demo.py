#!/usr/bin/env python3
"""Offline before/after demo — no microphone or server required.

Synthesizes a speech-like tone burst buried in noise, runs the spectral-gate
enhancer, writes ``samples/before.wav`` and ``samples/after.wav``, and reports
the measured noise reduction.

    python scripts/demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow running straight from the repo without installing.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from denoisestream import audio_io, config, enhancers  # noqa: E402


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def make_noisy_clip(sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (clean, noisy): formant-ish tone bursts with gaps, plus hiss."""
    rng = np.random.default_rng(7)
    dur = 4.0
    t = np.arange(int(sr * dur)) / sr
    clean = np.zeros_like(t, dtype=np.float32)
    # three "words": stacked harmonics, each gated on for ~0.5 s with a smooth envelope
    for start, f0 in [(0.4, 150.0), (1.6, 190.0), (2.8, 130.0)]:
        seg = (t >= start) & (t < start + 0.5)
        voiced = sum(0.25 / k * np.sin(2 * np.pi * f0 * k * t) for k in (1, 2, 3))
        clean[seg] += (voiced[seg] * np.hanning(int(seg.sum()))).astype(np.float32)
    noise = rng.standard_normal(t.size).astype(np.float32) * 0.06
    noisy = (clean + noise).astype(np.float32)
    return clean, noisy


def main() -> None:
    sr = config.SAMPLE_RATE
    out_dir = Path(__file__).resolve().parent.parent / "samples"
    out_dir.mkdir(exist_ok=True)

    clean, noisy = make_noisy_clip(sr)
    enhancer = enhancers.build("spectral-gate", sr, config.CHUNK_SAMPLES)
    cleaned = enhancer.process(noisy)

    audio_io.write_wav(out_dir / "before.wav", noisy, sr)
    audio_io.write_wav(out_dir / "after.wav", cleaned, sr)

    # Noise floor measured on the leading 0.4 s gap (no speech there).
    gap = slice(0, int(0.35 * sr))
    before_floor = _rms(noisy[gap])
    after_floor = _rms(cleaned[gap])
    reduction_db = 20 * np.log10(before_floor / max(after_floor, 1e-9))

    print(f"backend         : {enhancer.name}")
    print(f"clip            : {noisy.size / sr:.1f}s @ {sr} Hz")
    print(f"noise floor     : {before_floor:.4f} -> {after_floor:.4f} rms")
    print(f"noise reduction : {reduction_db:.1f} dB")
    print(f"wrote           : {out_dir/'before.wav'}  and  {out_dir/'after.wav'}")


if __name__ == "__main__":
    main()
