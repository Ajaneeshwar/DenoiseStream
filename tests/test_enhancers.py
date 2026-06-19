import numpy as np
import pytest

from denoisestream import enhancers


def test_factory_builds_known_backends():
    assert enhancers.build("spectral-gate").name == "spectral-gate"
    assert enhancers.build("passthrough").name == "passthrough"


def test_factory_rejects_unknown():
    with pytest.raises(ValueError):
        enhancers.build("nope")


def test_passthrough_is_identity():
    enh = enhancers.build("passthrough", 16000, 320)
    x = np.linspace(-1, 1, 320, dtype=np.float32)
    assert np.array_equal(enh.process_chunk(x), x)


def test_spectral_gate_preserves_length():
    enh = enhancers.build("spectral-gate", 16000, 320)
    sig = np.random.default_rng(2).standard_normal(5000).astype(np.float32) * 0.1
    assert enh.process(sig).shape == sig.shape


def test_streaming_matches_chunk_contract():
    enh = enhancers.build("spectral-gate", 16000, 320)
    for _ in range(10):
        out = enh.process_chunk(np.zeros(320, dtype=np.float32))
        assert out.shape == (320,)
