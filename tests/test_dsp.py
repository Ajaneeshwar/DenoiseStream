import numpy as np

from denoisestream.dsp import STFTDenoiser


def _rms(x):
    return float(np.sqrt(np.mean(x * x)))


def test_unity_mask_reconstructs_signal():
    # gain_floor=1.0 forces unity gain -> the STFT/overlap-add must be transparent.
    eng = STFTDenoiser(hop=320, oversubtraction=0.0, gain_floor=1.0, freq_smooth_bins=1)
    rng = np.random.default_rng(0)
    sig = rng.standard_normal(320 * 20).astype(np.float32) * 0.1
    out = eng.process(sig)
    assert out.shape == sig.shape
    # interior reconstructs near-exactly (edges carry warmup/flush effects)
    assert np.max(np.abs(out[640:-640] - sig[640:-640])) < 1e-4


def test_chunk_io_length_is_preserved():
    eng = STFTDenoiser(hop=320)
    out = eng.process_chunk(np.ones(320, dtype=np.float32) * 0.1)
    assert out.shape == (320,)


def test_wrong_chunk_size_raises():
    eng = STFTDenoiser(hop=320)
    try:
        eng.process_chunk(np.zeros(100, dtype=np.float32))
    except ValueError:
        return
    raise AssertionError("expected ValueError on wrong chunk size")


def test_reduces_stationary_noise_floor():
    sr = 16000
    rng = np.random.default_rng(1)
    silence = np.zeros(sr // 2, dtype=np.float32)
    t = np.linspace(0, 0.5, sr // 2, endpoint=False, dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    clean = np.concatenate([silence, tone, silence])
    noise = rng.standard_normal(clean.size).astype(np.float32) * 0.05
    noisy = clean + noise

    eng = STFTDenoiser(hop=320, oversubtraction=2.0, gain_floor=0.05)
    out = eng.process(noisy)

    n = sr // 2
    # measure the trailing silence region (noise estimate has converged by now)
    in_noise = _rms(noisy[2 * n + 320 :])
    out_noise = _rms(out[2 * n + 320 :])
    in_tone = _rms(noisy[n : 2 * n])
    out_tone = _rms(out[n : 2 * n])

    reduction_db = 20 * np.log10(in_noise / max(out_noise, 1e-9))
    assert reduction_db > 6.0, f"expected >6 dB noise reduction, got {reduction_db:.1f} dB"
    # tone energy mostly preserved
    assert out_tone > 0.5 * in_tone
