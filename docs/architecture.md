# Architecture

## Overview

```
┌─────────────────────────── client machine (has mic) ───────────────────────────┐
│                                                                                 │
│   sounddevice InputStream ──in_cb──▶ in_q ──┐                                    │
│                                              │  net_worker thread               │
│                                              ▼                                   │
│                                      WebSocket client ───────────┐              │
│   sounddevice OutputStream ◀─out_cb─ out_q ◀─────────────────────┘              │
│                                                                                 │
└──────────────────────────────────────────│────────────────────────────────────┘
                                            │  ws://host/ws/stream  (float32 chunks)
                                            ▼
┌─────────────────────────── server machine (does denoise) ──────────────────────┐
│                                                                                 │
│   aiohttp app                                                                   │
│     GET  /health        → contract + active backend                             │
│     POST /api/enhance   → raw float32 PCM in, denoised WAV out (batch)          │
│     GET  /ws/stream     → handshake, then chunk-in / chunk-out (streaming)      │
│                                                                                 │
│   Enhancer (per connection)                                                     │
│     spectral-gate  → STFTDenoiser (numpy)                                       │
│     deepfilternet  → learned model (torch, optional)                            │
│     passthrough    → identity (baseline)                                        │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## Threading model (streaming client)

`sounddevice` calls audio callbacks on a high-priority real-time thread, so the
callbacks must never block. The client therefore uses queues as bounded mailboxes
between three roles:

| Thread             | Role                                                        |
|--------------------|-------------------------------------------------------------|
| input callback     | copy each mic chunk into `in_q`                             |
| network worker     | `in_q` → WebSocket send → recv → `out_q` (and recording)   |
| output callback    | pull a chunk from `out_q` (or output silence on underrun)   |

**Backpressure policy** is the key design decision:

- **Live mode** (`--play`, no `--record`): `in_q` is bounded and drops the
  *oldest* chunk when full. Latency stays bounded at the cost of dropping audio
  under load — correct for live monitoring.
- **Record mode** (`--record`): `in_q` is unbounded and never drops, so the
  saved before/after WAVs are complete even if the machine briefly can't keep up.

## Latency budget

| Source                          | Latency             |
|---------------------------------|---------------------|
| Capture block                   | 20 ms (chunk size)  |
| STFT overlap-add algorithmic    | 20 ms (one hop)     |
| Network round-trip              | link-dependent      |
| Output buffering                | ~one block          |

The chunk size (`config.CHUNK_SAMPLES`) is the master latency knob and is
re-validated on both sides during the WebSocket handshake.

## Why a pluggable enhancer

The transport, framing, and client know nothing about *how* audio is cleaned —
they only call `Enhancer.process_chunk` / `Enhancer.process`. This makes the
DSP swappable (`--enhancer`) and independently testable, and lets the heavyweight
DeepFilterNet dependency stay optional and lazy-imported.
