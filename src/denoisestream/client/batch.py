"""Batch client: record a segment, POST it to ``/api/enhance``, save/play result.

Uses stdlib ``urllib`` for the HTTP round-trip (no extra deps); only the mic
capture/playback needs ``sounddevice``.
"""

from __future__ import annotations

import urllib.request

import numpy as np

from .. import audio_io, config


def enhance_pcm(http_base: str, pcm_float32: bytes, sample_rate: int) -> bytes:
    """POST raw float32 PCM to the server and return the denoised WAV bytes."""
    url = http_base.rstrip("/") + config.ROUTE_ENHANCE
    req = urllib.request.Request(url, data=pcm_float32, method="POST")
    req.add_header("Content-Type", "application/octet-stream")
    req.add_header("X-Sample-Rate", str(sample_rate))
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        return resp.read()


def run_batch(
    http_base: str,
    *,
    seconds: float = 3.0,
    sample_rate: int = config.SAMPLE_RATE,
    play: bool = True,
    before_wav: str | None = None,
    after_wav: str | None = None,
    input_device: int | None = None,
) -> None:
    try:
        import sounddevice as sd
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("batch needs: pip install sounddevice\n" + str(exc)) from exc

    frames = max(1, int(round(seconds * sample_rate)))
    kw = {"device": input_device} if input_device is not None else {}
    print(f"recording {seconds:.1f}s @ {sample_rate} Hz...", flush=True)
    rec = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32", blocking=True, **kw)
    mono = np.asarray(rec, dtype=np.float32).reshape(-1)

    if before_wav:
        audio_io.write_wav(before_wav, mono, sample_rate)
        print(f"saved raw: {before_wav}", flush=True)

    print("enhancing...", flush=True)
    wav = enhance_pcm(http_base, mono.tobytes(), sample_rate)
    cleaned, sr_out = audio_io.decode_wav(wav)

    if after_wav:
        audio_io.write_wav(after_wav, cleaned, sr_out)
        print(f"saved denoised: {after_wav}", flush=True)
    if play:
        print("playing denoised...", flush=True)
        sd.play(cleaned, sr_out, **kw)
        sd.wait()
