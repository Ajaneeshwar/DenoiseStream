"""End-to-end tests against the real aiohttp app (no mocks, no network port)."""

import asyncio
import json

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from denoisestream import audio_io, config
from denoisestream.server import create_app


def _run(coro):
    return asyncio.run(coro)


def test_health():
    async def go():
        async with TestClient(TestServer(create_app("spectral-gate"))) as client:
            resp = await client.get(config.ROUTE_HEALTH)
            assert resp.status == 200
            body = await resp.json()
            assert body["ok"] is True
            assert body["sample_rate_hz"] == config.SAMPLE_RATE
            assert body["enhancer"] == "spectral-gate"

    _run(go())


def test_batch_enhance_returns_wav():
    async def go():
        sr = config.SAMPLE_RATE
        rng = np.random.default_rng(3)
        sig = (rng.standard_normal(sr) * 0.05).astype(np.float32)
        async with TestClient(TestServer(create_app("spectral-gate"))) as client:
            resp = await client.post(
                config.ROUTE_ENHANCE,
                data=sig.tobytes(),
                headers={"X-Sample-Rate": str(sr), "Content-Type": "application/octet-stream"},
            )
            assert resp.status == 200
            assert resp.headers["Content-Type"].startswith("audio/wav")
            cleaned, sr_out = audio_io.decode_wav(await resp.read())
            assert sr_out == sr
            # pure-noise input should come out quieter
            assert np.sqrt(np.mean(cleaned**2)) < np.sqrt(np.mean(sig**2))

    _run(go())


def test_batch_rejects_bad_body():
    async def go():
        async with TestClient(TestServer(create_app("passthrough"))) as client:
            resp = await client.post(config.ROUTE_ENHANCE, data=b"\x00\x00\x00")  # not % 4
            assert resp.status == 400

    _run(go())


def test_websocket_stream_roundtrip():
    async def go():
        chunk = config.CHUNK_SAMPLES
        async with TestClient(TestServer(create_app("passthrough"))) as client:
            ws = await client.ws_connect(config.ROUTE_STREAM)
            await ws.send_str(json.dumps({"chunk_samples": chunk, "vad": False}))
            ack = json.loads((await ws.receive()).data)
            assert ack["ok"] is True and ack["chunk_samples"] == chunk

            sent = []
            for i in range(5):
                x = (np.ones(chunk, dtype=np.float32) * (i + 1) * 0.01)
                sent.append(x)
                await ws.send_bytes(x.tobytes())
                back = np.frombuffer((await ws.receive()).data, dtype=np.float32)
                assert back.size == chunk
                # passthrough echoes the input exactly
                assert np.allclose(back, x)
            await ws.close()

    _run(go())


def test_websocket_rejects_wrong_chunk_size():
    async def go():
        async with TestClient(TestServer(create_app("passthrough"))) as client:
            ws = await client.ws_connect(config.ROUTE_STREAM)
            await ws.send_str(json.dumps({"chunk_samples": 320}))
            await ws.receive()  # ack
            await ws.send_bytes(np.zeros(100, dtype=np.float32).tobytes())  # wrong size
            err = json.loads((await ws.receive()).data)
            assert err["ok"] is False
            await ws.close()

    _run(go())
