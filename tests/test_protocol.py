import asyncio

import numpy as np
import pytest

from denoisestream import config, protocol


def test_header_roundtrip():
    raw = protocol.build_header(16000, 320)
    assert len(raw) == protocol.HEADER_BYTES
    assert protocol.parse_header(raw) == (16000, 320)


def test_header_rejects_bad_magic():
    bad = b"XXXXXXXX" + protocol.build_header(16000, 320)[8:]
    with pytest.raises(ValueError):
        protocol.parse_header(bad)


def test_chunk_bytes_roundtrip():
    x = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
    assert np.array_equal(protocol.bytes_to_chunk(protocol.chunk_to_bytes(x)), x)


def test_frame_and_eos():
    x = np.arange(320, dtype=np.float32) / 320.0
    framed = protocol.frame_chunk(x)
    assert len(framed) == protocol.LENGTH_BYTES + 320 * 4
    eos = protocol.frame_chunk(np.zeros(0, dtype=np.float32))
    assert eos == b"\x00\x00\x00\x00" and len(eos) == protocol.LENGTH_BYTES


def test_iter_audio_frames_until_eos():
    async def go():
        chunks = [np.arange(i, i + 320, dtype=np.float32) for i in range(3)]
        payload = b"".join(protocol.frame_chunk(c) for c in chunks)
        payload += protocol.frame_chunk(np.zeros(0, dtype=np.float32))  # EOS

        reader = asyncio.StreamReader()
        reader.feed_data(payload)
        reader.feed_eof()

        got = [c async for c in protocol.iter_audio_frames(reader)]
        assert len(got) == 3
        for a, b in zip(got, chunks):
            assert np.array_equal(a, b)

    asyncio.run(go())


def test_magic_is_eight_bytes():
    assert len(config.MAGIC) == 8
