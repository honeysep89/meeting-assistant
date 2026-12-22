"""Meeting audio, kept encrypted on this PC.

One file per meeting: recordings/<meeting id>.maudio. It holds 10-second blocks of lossless
16 kHz mono sound (FLAC, roughly 60 MB an hour), each encrypted with the same AES-256-GCM key as the
meeting history. Blocks are written while the meeting runs, so a crash loses a few seconds at most.
"""
from __future__ import annotations

import io
import logging
import os
import queue
import struct
import threading
import wave
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .audio import TARGET_SR
from .config import app_home

log = logging.getLogger(__name__)

MAGIC = b"MAAUD1"
BLOCK = 10 * TARGET_SR
_HEAD = struct.Struct("<II")    # encrypted size, number of samples


def recordings_dir() -> Path:
    d = app_home() / "recordings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def recording_path(meeting_id: int) -> Path:
    return recordings_dir() / f"{meeting_id}.maudio"


def _to_flac(pcm: np.ndarray) -> bytes:
    import av

    buf = io.BytesIO()
    with av.open(buf, "w", format="flac") as c:
        stream = c.add_stream("flac", rate=TARGET_SR)
        stream.codec_context.layout = "mono"
        stream.codec_context.format = "s16"
        frame = av.AudioFrame.from_ndarray(pcm[None], format="s16", layout="mono")
        frame.sample_rate = TARGET_SR
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            c.mux(packet)
    return buf.getvalue()


def _from_flac(data: bytes) -> np.ndarray:
    import av

    with av.open(io.BytesIO(data)) as c:
        return np.concatenate([f.to_ndarray().reshape(-1) for f in c.decode(audio=0)]).astype(np.int16)


class RecordingWriter:
    """Takes sound from the live meeting and writes it on its own thread. A full disk or any other
    problem is reported once and never disturbs the meeting."""

    def __init__(self, meeting_id: int, key: bytes, on_error=lambda msg: None):
        self.path = recording_path(meeting_id)
        self.on_error = on_error
        self.failed = False
        self._gcm = AESGCM(key)
        self._id = os.urandom(16)
        self._parts: list[np.ndarray] = []
        self._have = self._count = 0
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True, name="recording")
        self._thread.start()

    def write(self, audio: np.ndarray) -> None:
        if not self.failed:
            self._queue.put(audio)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=60)

    def _run(self) -> None:
        try:
            with open(self.path, "wb") as f:
                f.write(MAGIC + self._id)
                while (audio := self._queue.get()) is not None:
                    self._parts.append(audio)
                    self._have += len(audio)
                    if self._have >= BLOCK:
                        self._flush(f)
                if self._have:
                    self._flush(f)
        except Exception as e:
            self.failed = True
            log.exception("recording failed")
            self.on_error(f"The audio could not be saved: {e}. The transcript is not affected.")

    def _flush(self, f) -> None:
        audio = np.concatenate(self._parts)
        self._parts, self._have = [], 0
        for i in range(0, len(audio), BLOCK):
            pcm = (np.clip(audio[i:i + BLOCK], -1, 1) * 32767).astype(np.int16)
            nonce = os.urandom(12)
            data = nonce + self._gcm.encrypt(nonce, _to_flac(pcm), self._id + struct.pack("<I", self._count))
            f.write(_HEAD.pack(len(data), len(pcm)) + data)
            self._count += 1
        f.flush()


class Recording:
    """Reads a saved recording; any part of it can be decoded on its own."""

    def __init__(self, path: Path, key: bytes):
        self.path = path
        self._gcm = AESGCM(key)
        self._blocks: list[tuple[int, int, int, int]] = []   # file offset, size, first sample, samples
        size, first = path.stat().st_size, 0
        with open(path, "rb") as f:
            head = f.read(len(MAGIC) + 16)
            if not head.startswith(MAGIC) or len(head) < len(MAGIC) + 16:
                raise ValueError("This is not a Meeting Assistant recording.")
            self._id = head[len(MAGIC):]
            while len(h := f.read(_HEAD.size)) == _HEAD.size:
                n, samples = _HEAD.unpack(h)
                if f.tell() + n > size:     # the PC lost power while this block was written
                    break
                self._blocks.append((f.tell(), n, first, samples))
                first += samples
                f.seek(n, 1)
        self.samples = first

    @property
    def seconds(self) -> float:
        return self.samples / TARGET_SR

    def _block(self, i: int) -> np.ndarray:
        offset, n, _, _ = self._blocks[i]
        with open(self.path, "rb") as f:
            f.seek(offset)
            data = f.read(n)
        try:
            return _from_flac(self._gcm.decrypt(data[:12], data[12:], self._id + struct.pack("<I", i)))
        except InvalidTag as e:
            raise ValueError("The recording is damaged or belongs to another Windows user.") from e

    def read(self, start: int = 0, count: int | None = None) -> np.ndarray:
        """int16 samples from ``start``; shorter at the end of the recording."""
        end = self.samples if count is None else min(self.samples, start + count)
        parts = [self._block(i)[max(0, start - first):end - first]
                 for i, (_, _, first, n) in enumerate(self._blocks) if first < end and first + n > start]
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)

    def save_wav(self, path: Path) -> None:
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(TARGET_SR)
            for i in range(len(self._blocks)):
                w.writeframes(self._block(i).tobytes())
