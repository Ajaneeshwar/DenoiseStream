"""Shared configuration for the real-time denoiser.

These constants form the *contract* between client and server. If you change
the sample rate or chunk size, change it in one place here and both sides stay
in sync (the streaming handshake also re-validates them at connection time).
"""

from __future__ import annotations

# --- Network ----------------------------------------------------------------
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

# --- Audio format (must match on client and server) -------------------------
SAMPLE_RATE = 16_000          # Hz
CHANNELS = 1                  # mono
DTYPE = "float32"             # samples are float32 in [-1.0, 1.0]

# --- Streaming --------------------------------------------------------------
# 320 samples = 20 ms at 16 kHz. Small blocks keep latency low; the STFT
# enhancer uses a frame of 2x this with 50% overlap.
CHUNK_SAMPLES = 320

# --- Binary protocol --------------------------------------------------------
# 8-byte magic that prefixes the raw-TCP header so a wrong endpoint fails fast.
MAGIC = b"DNSTREAM"

# --- HTTP routes ------------------------------------------------------------
ROUTE_HEALTH = "/health"
ROUTE_ENHANCE = "/api/enhance"
ROUTE_STREAM = "/ws/stream"
