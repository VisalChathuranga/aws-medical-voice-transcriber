#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Live microphone -> Amazon Transcribe Streaming (real-time captions).

- Prints partial and final transcripts with timestamps.
- Saves a clean transcript to ./live_output/<session>.txt
- Works best with a good mic, 16 kHz, mono.

Notes:
- Streaming API does NOT provide speaker labels. Use your batch script later
  for diarization or route each speaker to a separate mic/process.
- Choose language with --language (e.g., en-US, es-US). Default: en-US.
- Region must match your Transcribe service region (you use us-east-1).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import queue
import signal
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np
import sounddevice as sd

try:
    from amazon_transcribe.client import TranscribeStreamingClient
    from amazon_transcribe.handlers import TranscriptResultStreamHandler
    from amazon_transcribe.model import TranscriptEvent
except ImportError:
    print(
        "Import error for amazon_transcribe. Install the package in your venv:\n"
        "    pip install amazon-transcribe\n",
        file=sys.stderr,
    )
    raise

# ------------ Settings ------------

SAMPLE_RATE = 16000  # Hz (recommended for streaming)
CHANNELS = 1         # mono
DTYPE = np.int16     # 16-bit PCM
MEDIA_ENCODING = "pcm"  # use raw strings (no enums import)

# ------------ Logging ------------

def setup_logger() -> logging.Logger:
    logger = logging.getLogger("live")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", "%H:%M:%S"))
    logger.addHandler(ch)
    return logger

log = setup_logger()

# ------------ Mic capture → asyncio queue ------------

@dataclass
class MicStream:
    """Capture audio from the default microphone into an asyncio.Queue as bytes."""
    samplerate: int = SAMPLE_RATE
    channels: int = CHANNELS
    dtype: str = "int16"
    frames_per_buffer: int = 3200  # ~0.2s at 16k mono (adjust for latency)
    device: Optional[int] = None   # set to an index from sd.query_devices() if needed

    def __post_init__(self):
        self._q: "queue.Queue[bytes]" = queue.Queue()
        self._stream: Optional[sd.InputStream] = None

    def _callback(self, indata, frames, time_, status):
        if status:
            log.warning(f"Audio status: {status}")  # Over/Underflows, device messages, etc.
        self._q.put(indata.copy().tobytes())

    def start(self):
        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            dtype=self.dtype,
            blocksize=self.frames_per_buffer,
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()
        log.info("🎤 Microphone stream started")

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()
            log.info("Microphone stream stopped")

    async def generator(self):
        """Async generator yielding audio chunks (bytes) from the mic queue."""
        loop = asyncio.get_event_loop()
        while True:
            data = await loop.run_in_executor(None, self._q.get)
            yield data

# ------------ Transcribe output handling ------------

class SimpleTranscriptHandler(TranscriptResultStreamHandler):
    """
    Handle Transcript events:
    - print partial/final to console
    - append finals to an output file
    """
    def __init__(self, stream, outfile_path: str):
        super().__init__(stream)
        self.outfile_path = outfile_path
        os.makedirs(os.path.dirname(outfile_path), exist_ok=True)

    async def handle_transcript_event(self, event: TranscriptEvent):
        results = event.transcript.results
        for res in results:
            text = "".join([alt.transcript for alt in res.alternatives])
            if not text:
                continue
            ts = datetime.now().strftime("%H:%M:%S")
            if getattr(res, "is_partial", False):
                # partial hypothesis (overwrite effect)
                print(f"\r[{ts}] (partial) {text[:100]}...", end="", flush=True)
            else:
                # final line
                print(f"\r[{ts}] {text}                    ")
                with open(self.outfile_path, "a", encoding="utf-8") as f:
                    f.write(f"[{ts}] {text}\n")

# ------------ Main async pipeline ------------

async def run(language: str, region: str, session_name: Optional[str], frames_per_buffer: int, device: Optional[int]):
    """
    Start microphone, stream to Transcribe, display captions.
    """
    # Validate args
    if not region or not region.strip():
        raise ValueError("Region is empty. Pass --region us-east-1")
    if not language or not isinstance(language, str):
        raise ValueError("Language is invalid. Try --language en-US or es-US")

    # Output file
    session_id = session_name or datetime.utcnow().strftime("%Y%m%dT%H%M%S")
    outdir = os.path.join("live_output")
    outfile = os.path.join(outdir, f"live_{session_id}.txt")
    log.info(f"Saving transcript to: {outfile}")

    # Create client WITHOUT endpoint parameter
    client = TranscribeStreamingClient(region=region.strip())
    log.info(f"Transcribe client created for region: {region.strip()}")

    # Start bidirectional stream
    stream = await client.start_stream_transcription(
        language_code=language,              # e.g., 'en-US' or 'es-US'
        media_sample_rate_hz=SAMPLE_RATE,
        media_encoding=MEDIA_ENCODING,       # 'pcm'
        # enable_partial_results_stabilization=True,
        # partial_results_stability='medium',
    )

    # Set up microphone
    mic = MicStream(frames_per_buffer=frames_per_buffer, device=device)
    mic.start()

    # Graceful shutdown on Ctrl+C
    stop_event = asyncio.Event()
    def _sigint(*_):
        stop_event.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sigint)
        except Exception:
            pass  # Windows quirks for SIGTERM

    # Two concurrent coroutines:
    async def sender():
        async for chunk in mic.generator():
            await stream.input_stream.send_audio_event(audio_chunk=chunk)
            if stop_event.is_set():
                break
        await stream.input_stream.end_stream()

    handler = SimpleTranscriptHandler(stream.output_stream, outfile)
    async def receiver():
        await handler.handle_events()

    log.info(f"Streaming started  (region: {region.strip()}, language: {language})")
    log.info("Speak now... (Ctrl+C to stop)")
    try:
        await asyncio.gather(sender(), receiver())
    finally:
        mic.stop()
        log.info("Session ended")

# ------------ CLI ------------

def parse_args():
    p = argparse.ArgumentParser(description="Live microphone -> Amazon Transcribe Streaming")
    p.add_argument("--region", default="us-east-1", help="AWS region (default: us-east-1).")
    p.add_argument("--language", default="en-US", help="Language code, e.g., en-US or es-US. Default: en-US")
    p.add_argument("--session_name", default=None, help="Name for output file; default = UTC timestamp.")
    p.add_argument("--frames_per_buffer", type=int, default=3200, help="Mic frames per buffer (lower = lower latency).")
    p.add_argument("--device", type=int, default=None, help="Explicit input device index from sounddevice.")
    return p.parse_args()

def main():
    args = parse_args()
    try:
        asyncio.run(run(
            language=args.language,
            region=args.region,
            session_name=args.session_name,
            frames_per_buffer=args.frames_per_buffer,
            device=args.device,
        ))
    except Exception as e:
        log.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(2)

if __name__ == "__main__":
    main()