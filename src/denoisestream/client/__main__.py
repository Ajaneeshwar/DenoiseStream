"""CLI: ``python -m denoisestream.client`` (also installed as ``denoisestream-client``).

Examples::

    # live duplex (mic -> denoise -> speakers)
    denoisestream-client --url http://SERVER:8765 stream --play

    # record the before/after to WAV while streaming (Ctrl+C to stop)
    denoisestream-client stream --record --before before.wav --after after.wav

    # one-shot: record 3s, enhance, play it back
    denoisestream-client --url http://SERVER:8765 batch --seconds 3 --play
"""

from __future__ import annotations

import argparse
from urllib.parse import urlparse

from .. import config
from .batch import run_batch
from .stream import run_stream


def _http_base(url: str) -> str:
    u = url.strip()
    if u.startswith("ws://"):
        return "http://" + u[len("ws://") :].split("/")[0]
    if u.startswith("wss://"):
        return "https://" + u[len("wss://") :].split("/")[0]
    return u.rstrip("/")


def _ws_url(url: str) -> str:
    u = url.strip().rstrip("/")
    if u.startswith(("ws://", "wss://")):
        return u if "/ws/" in u else u + config.ROUTE_STREAM
    p = urlparse(u if "://" in u else "http://" + u)
    scheme = "wss" if p.scheme == "https" else "ws"
    return f"{scheme}://{p.netloc or p.path}{config.ROUTE_STREAM}"


def main(argv: list[str] | None = None) -> None:
    default_url = f"http://{config.DEFAULT_HOST}:{config.DEFAULT_PORT}"
    p = argparse.ArgumentParser(description="Real-time denoise client (stream or batch).")
    p.add_argument("--url", default=default_url, help="Server base URL (http(s) or ws(s))")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("stream", help="Low-latency duplex: mic -> server -> speakers")
    ps.add_argument("--no-play", dest="play", action="store_false", help="Don't play denoised audio")
    ps.add_argument("--record", action="store_true", help="Save before/after WAVs on exit")
    ps.add_argument("--before", default="before.wav")
    ps.add_argument("--after", default="after.wav")
    ps.add_argument("--no-vad", dest="vad", action="store_false", help="Disable silence gating")
    ps.add_argument("--input-device", type=int, default=None)
    ps.add_argument("--output-device", type=int, default=None)

    pb = sub.add_parser("batch", help="Record a segment, enhance via HTTP, save/play")
    pb.add_argument("--seconds", type=float, default=3.0)
    pb.add_argument("--no-play", dest="play", action="store_false")
    pb.add_argument("--before", default=None)
    pb.add_argument("--after", default=None)
    pb.add_argument("--input-device", type=int, default=None)

    args = p.parse_args(argv)

    if args.cmd == "batch":
        run_batch(
            _http_base(args.url),
            seconds=args.seconds,
            play=args.play,
            before_wav=args.before,
            after_wav=args.after,
            input_device=args.input_device,
        )
    else:
        run_stream(
            _ws_url(args.url),
            play=args.play,
            record=args.record,
            before_wav=args.before,
            after_wav=args.after,
            input_device=args.input_device,
            output_device=args.output_device,
            use_vad=args.vad,
        )


if __name__ == "__main__":
    main()
