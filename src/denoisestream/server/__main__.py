"""CLI: ``python -m denoisestream.server`` (also installed as ``denoisestream-server``)."""

from __future__ import annotations

import argparse
import logging

from aiohttp import web

from .. import config, enhancers
from .app import create_app


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Real-time denoise server (WebSocket stream + HTTP batch).")
    p.add_argument("--host", default="0.0.0.0", help="Bind address (default: all interfaces)")
    p.add_argument("--port", type=int, default=config.DEFAULT_PORT)
    p.add_argument(
        "--enhancer",
        default="spectral-gate",
        choices=enhancers.AVAILABLE,
        help="Denoising backend (default: spectral-gate, numpy-only, no GPU)",
    )
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = p.parse_args(argv)

    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("denoisestream.server")
    log.info("starting on %s:%d  enhancer=%s", args.host, args.port, args.enhancer)
    log.info("  health: http://%s:%d%s", args.host, args.port, config.ROUTE_HEALTH)
    log.info("  stream: ws://%s:%d%s", args.host, args.port, config.ROUTE_STREAM)

    web.run_app(create_app(args.enhancer), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
