#!/usr/bin/env python3
"""Quick test of Moonshine streaming over WebSocket using live mic audio."""
import os, sys, asyncio, base64, json
os.environ.setdefault("PULSE_SERVER", "unix:/run/user/1000/pulse/native")

import sounddevice as sd
import numpy as np
import websockets

WS_URL = "ws://127.0.0.1:9000/realtime?model=Moonshine-Medium-Streaming"
SAMPLE_RATE = 16000


def record_seconds(n):
    audio = sd.rec(int(n * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1,
                   dtype="float32", device="pulse")
    sd.wait()
    return (audio.flatten() * 32767).astype(np.int16).tobytes()


async def main():
    print("Recording 5s from mic...", flush=True)
    pcm = record_seconds(5)
    print(f"Recorded {len(pcm)} bytes. Connecting...", flush=True)

    async with websockets.connect(WS_URL, max_size=2**26) as ws:
        await ws.send(json.dumps({"type": "session.update",
                                  "session": {"model": "Moonshine-Medium-Streaming"}}))
        print("session.update sent", flush=True)

        # Stream in ~100ms chunks (3200 bytes = 0.1s * 16000 * 2)
        chunk = 3200
        events = set()
        final = ""
        recv_task = asyncio.ensure_future(_reader(ws, events))

        for i in range(0, len(pcm), chunk):
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(pcm[i:i+chunk]).decode()}))
            await asyncio.sleep(0.1)

        # trailing silence + commit
        for _ in range(10):
            await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                      "audio": base64.b64encode(b"\x00" * chunk).decode()}))
            await asyncio.sleep(0.1)

        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        await asyncio.sleep(4)
        recv_task.cancel()

    print("EVENTS:", sorted(events), flush=True)


async def _reader(ws, events):
    try:
        async for raw in ws:
            m = json.loads(raw)
            events.add(m.get("type"))
            t = m.get("type", "")
            if "transcription" in t:
                print(f"  [{t}] {m.get('transcript', m.get('delta', ''))!r}", flush=True)
    except Exception as e:
        print("reader done:", e, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
