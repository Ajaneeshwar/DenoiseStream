"""Optional DeepFilterNet backend (learned, GPU-accelerated denoising).

This module imports nothing heavy at import time — ``torch`` and
``deepfilternet`` are loaded lazily inside :meth:`DeepFilterNetEnhancer.__init__`
so the rest of the project runs with numpy alone.

Install the extra to use it::

    pip install "denoise-stream[deepfilternet]"   # or: pip install deepfilternet

DeepFilterNet runs at 48 kHz; we resample to/from the project rate. It excels at
*non-stationary* noise (other voices, keyboard, traffic) where the stationary
spectral gate cannot. The batch path is the high-quality one; streaming feeds
the model per chunk.
"""

from __future__ import annotations

import numpy as np

from .base import Enhancer

_DF_SR = 48_000


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or x.size == 0:
        return x.astype(np.float32)
    try:  # best quality if available (ships with most torch installs)
        import torch
        import torchaudio.functional as AF

        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        return AF.resample(t, sr_in, sr_out).numpy()
    except Exception:
        # Dependency-free fallback: linear interpolation.
        n_out = int(round(x.size * sr_out / sr_in))
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        xp = np.linspace(0.0, 1.0, num=x.size, endpoint=False)
        fp = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(fp, xp, x).astype(np.float32)


class DeepFilterNetEnhancer(Enhancer):
    name = "deepfilternet"

    def __init__(self, sample_rate: int, chunk_samples: int) -> None:
        super().__init__(sample_rate, chunk_samples)
        try:
            import torch  # noqa: F401
            from df.enhance import enhance, init_df
        except ImportError as exc:  # pragma: no cover - exercised only with extra installed
            raise RuntimeError(
                "DeepFilterNet backend requires extra deps. Install with:\n"
                '    pip install "denoise-stream[deepfilternet]"'
            ) from exc

        self._enhance = enhance
        self._model, self._df_state, _ = init_df()
        self.reset()

    def reset(self) -> None:
        # Per-chunk streaming is stateless here; batch holds no state either.
        pass

    def _run(self, x16: np.ndarray) -> np.ndarray:
        import torch

        x48 = _resample(x16, self.sample_rate, _DF_SR)
        with torch.no_grad():
            audio = torch.from_numpy(np.ascontiguousarray(x48, dtype=np.float32)).unsqueeze(0)
            out48 = self._enhance(self._model, self._df_state, audio).squeeze(0).cpu().numpy()
        return _resample(out48, _DF_SR, self.sample_rate)

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        out = self._run(x)
        # Keep the duplex contract: return exactly chunk_samples.
        if out.size >= x.size:
            return out[: x.size].astype(np.float32)
        return np.pad(out, (0, x.size - out.size)).astype(np.float32)

    def process(self, signal: np.ndarray) -> np.ndarray:
        return self._run(np.asarray(signal, dtype=np.float32).reshape(-1)).astype(np.float32)
