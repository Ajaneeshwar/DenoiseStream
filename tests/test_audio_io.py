import numpy as np

from denoisestream import audio_io


def test_wav_bytes_roundtrip():
    sr = 16000
    t = np.linspace(0, 1, sr, endpoint=False, dtype=np.float32)
    sig = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    decoded, sr_out = audio_io.decode_wav(audio_io.encode_wav(sig, sr))
    assert sr_out == sr
    assert decoded.shape == sig.shape
    # int16 quantization error only
    assert np.max(np.abs(decoded - sig)) < 1e-3


def test_write_wav_file(tmp_path):
    sr = 16000
    sig = np.zeros(sr, dtype=np.float32)
    path = tmp_path / "out.wav"
    audio_io.write_wav(path, sig, sr)
    assert path.exists() and path.stat().st_size > 44  # header + data


def test_clipping_is_safe():
    sig = np.array([2.0, -2.0, 0.0], dtype=np.float32)  # out of range
    decoded, _ = audio_io.decode_wav(audio_io.encode_wav(sig, 16000))
    assert np.all(np.abs(decoded) <= 1.0)
