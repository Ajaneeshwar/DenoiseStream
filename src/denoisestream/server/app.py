"""aiohttp server: WebSocket streaming + HTTP batch enhancement.

Endpoints
---------
``GET  /health``        JSON describing the audio contract and active backend.
``POST /api/enhance``   Body = raw float32 PCM; header ``X-Sample-Rate``.
                        Returns a denoised WAV (``audio/wav``).
``GET  /ws/stream``     Duplex WebSocket. Client sends a JSON handshake, then
                        binary float32 chunks; server replies with one denoised
                        binary chunk per input chunk.

The active backend is chosen once at startup (``--enhancer``); a fresh enhancer
instance is created per request/connection so streams never share state.
"""

from __future__ import annotations

import json
import logging

import numpy as np
from aiohttp import WSMsgType, web

from .. import __version__, audio_io, config, enhancers

log = logging.getLogger("denoisestream.server")

_ENHANCER_KEY = web.AppKey("enhancer_name", str)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response(
        {
            "ok": True,
            "service": "denoise-stream",
            "version": __version__,
            "sample_rate_hz": config.SAMPLE_RATE,
            "chunk_samples": config.CHUNK_SAMPLES,
            "enhancer": request.app[_ENHANCER_KEY],
        }
    )


async def handle_enhance(request: web.Request) -> web.Response:
    """Batch: raw float32 PCM in, denoised WAV out."""
    sample_rate = int(request.headers.get("X-Sample-Rate", config.SAMPLE_RATE))
    raw = await request.read()
    if not raw or len(raw) % 4 != 0:
        raise web.HTTPBadRequest(text="body must be non-empty raw float32 PCM (len % 4 == 0)")

    signal = np.frombuffer(raw, dtype=np.float32).copy()
    enhancer = enhancers.build(request.app[_ENHANCER_KEY], sample_rate, config.CHUNK_SAMPLES)
    cleaned = enhancer.process(signal)
    wav = audio_io.encode_wav(cleaned, sample_rate)
    log.info("batch enhance: %d samples (%.2fs) via %s", signal.size, signal.size / sample_rate, enhancer.name)
    return web.Response(body=wav, content_type="audio/wav")


async def handle_stream(request: web.Request) -> web.WebSocketResponse:
    """Duplex streaming: JSON handshake, then binary chunk in / binary chunk out."""
    ws = web.WebSocketResponse(max_msg_size=0)
    await ws.prepare(request)

    # --- handshake (first text message) ---
    first = await ws.receive()
    if first.type != WSMsgType.TEXT:
        await ws.close(code=1003, message=b"expected JSON handshake")
        return ws
    try:
        hs = json.loads(first.data)
        chunk_samples = int(hs.get("chunk_samples", config.CHUNK_SAMPLES))
        vad = bool(hs.get("vad", False))
        if chunk_samples <= 0:
            raise ValueError("chunk_samples must be positive")
    except (ValueError, json.JSONDecodeError) as exc:
        await ws.send_json({"ok": False, "error": f"bad handshake: {exc}"})
        await ws.close(code=1003)
        return ws

    enhancer = enhancers.build(request.app[_ENHANCER_KEY], config.SAMPLE_RATE, chunk_samples)
    await ws.send_json(
        {
            "ok": True,
            "sample_rate": config.SAMPLE_RATE,
            "chunk_samples": chunk_samples,
            "enhancer": enhancer.name,
            "vad": vad,
        }
    )
    log.info("stream open: chunk=%d vad=%s enhancer=%s", chunk_samples, vad, enhancer.name)

    vad_threshold = 1e-3
    n_chunks = 0
    async for msg in ws:
        if msg.type == WSMsgType.BINARY:
            chunk = np.frombuffer(msg.data, dtype=np.float32).copy()
            if chunk.size != chunk_samples:
                await ws.send_json({"ok": False, "error": f"chunk size {chunk.size} != {chunk_samples}"})
                continue
            out = enhancer.process_chunk(chunk)
            if vad and _rms(chunk) < vad_threshold:
                out = out * 0.0  # gate out residual noise during clear silence
            await ws.send_bytes(np.ascontiguousarray(out, dtype=np.float32).tobytes())
            n_chunks += 1
        elif msg.type == WSMsgType.TEXT:
            if msg.data == "bye":
                break
        elif msg.type in (WSMsgType.CLOSE, WSMsgType.CLOSING, WSMsgType.ERROR):
            break

    log.info("stream closed after %d chunks", n_chunks)
    return ws


def create_app(enhancer_name: str = "spectral-gate") -> web.Application:
    """Build the aiohttp application with the chosen backend bound to it."""
    if enhancer_name not in enhancers.AVAILABLE:
        raise ValueError(f"unknown enhancer {enhancer_name!r}; choose from {enhancers.AVAILABLE}")
    app = web.Application()
    app[_ENHANCER_KEY] = enhancer_name
    app.add_routes(
        [
            web.get(config.ROUTE_HEALTH, handle_health),
            web.post(config.ROUTE_ENHANCE, handle_enhance),
            web.get(config.ROUTE_STREAM, handle_stream),
        ]
    )
    return app
