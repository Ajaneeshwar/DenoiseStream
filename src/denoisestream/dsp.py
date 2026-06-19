"""Spectral-gating noise reduction on a streaming overlap-add STFT.

This is a classic, dependency-free (numpy-only) speech enhancer:

1. Buffer incoming audio into overlapping frames (50% overlap, Hann window).
2. Per frame, estimate the stationary noise spectrum with minima-controlled
   recursive averaging (track quiet bins quickly, rise slowly so speech is not
   mistaken for noise).
3. Apply a Wiener-style gain mask: bins dominated by the noise estimate are
   attenuated toward ``gain_floor``; bins well above it pass through.
4. Reconstruct with weighted overlap-add, dividing out the window energy so a
   unity mask reproduces the input exactly (one-hop algorithmic latency).

It removes *stationary* noise (hiss, fans, hum) well. Non-stationary noise
(a second talker, keyboard clacks) is what a learned model like DeepFilterNet
handles — see :mod:`denoisestream.enhancers.deepfilternet`.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-10


def hann(n: int) -> np.ndarray:
    """Periodic Hann window (matches the COLA assumptions used below)."""
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)


class STFTDenoiser:
    """Stateful, frame-synchronous spectral-gate denoiser.

    One instance per audio stream. ``process_chunk`` consumes and returns
    exactly ``hop`` samples; ``process`` runs a whole signal offline.
    """

    def __init__(
        self,
        hop: int,
        *,
        oversubtraction: float = 1.5,
        gain_floor: float = 0.06,
        noise_smooth: float = 0.5,
        noise_track_up: float = 0.95,
        speech_ratio: float = 3.0,
        dd_alpha: float = 0.98,
        freq_smooth_bins: int = 1,
    ) -> None:
        if hop <= 0:
            raise ValueError("hop must be positive")
        self.hop = int(hop)
        self.frame_len = 2 * self.hop  # 50% overlap
        self.oversubtraction = float(oversubtraction)  # bias applied to the noise estimate
        self.gain_floor = float(gain_floor)
        self.noise_smooth = float(noise_smooth)  # temporal smoothing of the instantaneous PSD
        self.noise_track_up = float(noise_track_up)  # how slowly the noise floor may rise
        self.speech_ratio = float(speech_ratio)  # PSD/noise above this -> freeze (signal present)
        self.dd_alpha = float(dd_alpha)  # decision-directed smoothing of a priori SNR
        self.freq_smooth_bins = int(freq_smooth_bins)

        self._win = hann(self.frame_len)
        self._wsq = self._win * self._win  # analysis * synthesis window energy
        self.reset()

    def reset(self) -> None:
        """Clear all per-stream state (call before reusing on a new signal)."""
        hop = self.hop
        self._prev_in = np.zeros(hop, dtype=np.float32)
        self._prev_tail = np.zeros(hop, dtype=np.float32)
        self._norm_prev_tail = self._wsq[hop:].copy()
        self._noise_psd: np.ndarray | None = None
        self._psd_smooth: np.ndarray | None = None
        self._gain_prev: np.ndarray | None = None
        self._psd_prev: np.ndarray | None = None

    def process_chunk(self, x: np.ndarray) -> np.ndarray:
        """Denoise one ``hop``-sample chunk; returns ``hop`` samples (1-hop latency)."""
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size != self.hop:
            raise ValueError(f"expected {self.hop} samples, got {x.size}")

        frame = np.concatenate([self._prev_in, x]) * self._win
        spec = np.fft.rfft(frame)
        gain = self._gain_mask(np.abs(spec))
        y = np.fft.irfft(spec * gain, n=self.frame_len) * self._win

        # Weighted overlap-add of the 50%-overlapping frames.
        out = y[: self.hop] + self._prev_tail
        norm = self._wsq[: self.hop] + self._norm_prev_tail
        out = out / np.maximum(norm, _EPS)

        self._prev_tail = y[self.hop :]
        self._norm_prev_tail = self._wsq[self.hop :]
        self._prev_in = x
        return out.astype(np.float32)

    def process(self, signal: np.ndarray) -> np.ndarray:
        """Denoise a whole signal offline; returns an array of the same length."""
        x = np.asarray(signal, dtype=np.float32).reshape(-1)
        self.reset()
        hop = self.hop
        n_pad = (-x.size) % hop
        padded = np.concatenate([x, np.zeros(n_pad, dtype=np.float32)])

        out_blocks = [self.process_chunk(padded[i : i + hop]) for i in range(0, padded.size, hop)]
        out_blocks.append(self.process_chunk(np.zeros(hop, dtype=np.float32)))  # flush 1-hop latency

        full = np.concatenate(out_blocks)
        return full[hop : hop + x.size]  # realign (drop the priming hop) and trim padding

    # --- internals ----------------------------------------------------------
    def _gain_mask(self, mag: np.ndarray) -> np.ndarray:
        """Decision-directed Wiener gain (Ephraim–Malah) with an adaptive noise floor."""
        psd = mag * mag
        if self._noise_psd is None:  # first frame: assume it is noise
            self._psd_smooth = psd.copy()
            self._noise_psd = psd.copy()
            self._psd_prev = psd.copy()
            self._gain_prev = np.ones_like(psd)

        # 1) Smooth the instantaneous PSD over time to tame single-frame variance.
        b = self.noise_smooth
        self._psd_smooth = b * self._psd_smooth + (1.0 - b) * psd

        # 2) Minima-controlled noise floor with a speech-presence guard: always snap
        #    down to quiet bins; rise slowly only where the bin is NOT dominated by
        #    signal, so sustained tones/speech are never absorbed into the estimate.
        up = self.noise_track_up
        lower = self._psd_smooth < self._noise_psd
        signal_bin = self._psd_smooth > self.speech_ratio * self._noise_psd
        risen = up * self._noise_psd + (1.0 - up) * self._psd_smooth
        self._noise_psd = np.where(
            lower, self._psd_smooth, np.where(signal_bin, self._noise_psd, risen)
        )
        noise = self._noise_psd * self.oversubtraction + _EPS

        # 3) Decision-directed a priori SNR, then the Wiener gain it implies.
        gamma = psd / noise  # a posteriori SNR
        xi = self.dd_alpha * (self._gain_prev**2 * self._psd_prev / noise) + (
            1.0 - self.dd_alpha
        ) * np.maximum(gamma - 1.0, 0.0)
        gain = xi / (1.0 + xi)
        gain = np.maximum(gain, self.gain_floor)

        if self.freq_smooth_bins > 1:
            gain = _smooth(gain, self.freq_smooth_bins)

        self._gain_prev = gain
        self._psd_prev = psd
        return gain


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    """Simple odd-width moving average along the frequency axis."""
    width = max(1, width | 1)  # force odd
    kernel = np.ones(width, dtype=np.float64) / width
    pad = width // 2
    padded = np.pad(x, pad, mode="edge")
    return np.convolve(padded, kernel, mode="valid")
