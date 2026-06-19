"""Low-latency duplex streaming client: mic -> WebSocket -> speakers.

Three threads, two queues:

* sounddevice **input** callback  -> ``in_q``  (mic chunks)
* a **network** worker            : ``in_q`` -> WebSocket -> ``out_q``
* sounddevice **output** callback <- ``out_q`` (denoised chunks)

``sounddevice`` and ``websocket-client`` are imported lazily so the module
imports on machines without an audio device.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from typing import Any

import numpy as np

from .. import audio_io, config


def _put_drop_oldest(q: "queue.Queue[np.ndarray]", item: np.ndarray) -> None:
    """Low-latency enqueue: drop the oldest chunk when full instead of blocking."""
    try:
        q.put_nowait(item)
        return
    except queue.Full:
        pass
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


def run_stream(
    ws_url: str,
    *,
    play: bool = True,
    record: bool = False,
    before_wav: str = "before.wav",
    after_wav: str = "after.wav",
    input_device: int | None = None,
    output_device: int | None = None,
    chunk_samples: int = config.CHUNK_SAMPLES,
    sample_rate: int = config.SAMPLE_RATE,
    use_vad: bool = True,
) -> None:
    try:
        import sounddevice as sd
        from websocket import create_connection
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("stream needs: pip install sounddevice websocket-client\n" + str(exc)) from exc

    ms = 1000.0 * chunk_samples / sample_rate
    print(f"stream: {chunk_samples} samples / {ms:.0f} ms @ {sample_rate} Hz", flush=True)

    # Recording must keep every chunk (unbounded); playback-only drops to stay live.
    in_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=0 if record else 32)
    out_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=32)
    stop = threading.Event()
    ws_holder: list[Any] = [None]
    before_chunks: list[np.ndarray] = []
    after_chunks: list[np.ndarray] = []

    def in_cb(indata, frames, time_info, status) -> None:  # noqa: ANN001
        chunk = indata[:, 0].copy()
        if record:
            in_q.put_nowait(chunk)
        else:
            _put_drop_oldest(in_q, chunk)

    def out_cb(outdata, frames, time_info, status) -> None:  # noqa: ANN001
        try:
            outdata[:, 0] = out_q.get_nowait()
        except queue.Empty:
            outdata.fill(0.0)

    in_kw = {"device": input_device} if input_device is not None else {}
    out_kw = {"device": output_device} if output_device is not None else {}
    stream_in = sd.InputStream(
        samplerate=sample_rate, channels=1, dtype="float32",
        blocksize=chunk_samples, callback=in_cb, **in_kw,
    )
    stream_out = (
        sd.OutputStream(
            samplerate=sample_rate, channels=1, dtype="float32",
            blocksize=chunk_samples, callback=out_cb, **out_kw,
        )
        if play
        else None
    )

    def net_worker() -> None:
        ws = None
        try:
            ws = create_connection(ws_url, timeout=30)
            ws_holder[0] = ws
            ws.send(json.dumps({"chunk_samples": chunk_samples, "vad": use_vad}))
            ack = json.loads(ws.recv())
            if not ack.get("ok"):
                raise RuntimeError(f"handshake rejected: {ack}")
            print(f"connected: {ack['enhancer']} @ {ack['sample_rate']} Hz. Ctrl+C to stop.", flush=True)

            while not (stop.is_set() and in_q.empty()):
                try:
                    chunk = in_q.get(timeout=0.15)
                except queue.Empty:
                    continue
                ws.send_binary(np.ascontiguousarray(chunk, dtype=np.float32).tobytes())
                raw = ws.recv()
                if isinstance(raw, str):  # error/control frame
                    print(f"server: {raw}", file=sys.stderr, flush=True)
                    continue
                out = np.frombuffer(raw, dtype=np.float32).copy()
                if record:
                    before_chunks.append(chunk.copy())
                    after_chunks.append(out.copy())
                if play:
                    try:
                        out_q.put(out, timeout=0.5)
                    except queue.Full:
                        pass
        except Exception as exc:  # noqa: BLE001
            print(f"network thread: {exc}", file=sys.stderr, flush=True)
        finally:
            stop.set()
            if ws is not None:
                try:
                    ws.close()
                except Exception:  # noqa: BLE001
                    pass

    stream_in.start()
    if stream_out:
        stream_out.start()
    net = threading.Thread(target=net_worker, daemon=True)
    net.start()

    try:
        while net.is_alive() and not stop.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nstopping...", flush=True)
    finally:
        stop.set()
        stream_in.stop(); stream_in.close()
        if stream_out:
            stream_out.stop(); stream_out.close()
        if ws_holder[0] is not None:
            try:
                ws_holder[0].close()
            except Exception:  # noqa: BLE001
                pass
        net.join(timeout=30.0)
        if record:
            _save_recordings(before_chunks, after_chunks, before_wav, after_wav, sample_rate)


def _save_recordings(
    before_chunks: list[np.ndarray],
    after_chunks: list[np.ndarray],
    before_wav: str,
    after_wav: str,
    sample_rate: int,
) -> None:
    if not before_chunks:
        print("no audio captured.", flush=True)
        return
    before = np.concatenate(before_chunks)
    after = np.concatenate(after_chunks) if after_chunks else np.zeros(0, dtype=np.float32)
    if after.size and after.size != before.size:
        n = min(before.size, after.size)
        before, after = before[:n], after[:n]
    audio_io.write_wav(before_wav, before, sample_rate)
    if after.size:
        audio_io.write_wav(after_wav, after, sample_rate)
        print(f"saved {before_wav} and {after_wav} ({before.size / sample_rate:.2f}s)", flush=True)
    else:
        print(f"saved {before_wav} (no denoised audio received)", flush=True)
