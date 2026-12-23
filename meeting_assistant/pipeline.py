"""Live meeting pipeline: audio -> voice activity -> speech recognition -> speaker -> translation.

Runs on background threads and reports through callbacks:
  on_segment(Segment, speaker_name)  a finished line of the transcript
  on_speakers(dict[key, name])       speaker list changed
  on_status(str)                     progress / errors for the status bar
"""
from __future__ import annotations

import gc
import logging
import queue
import threading
import time
from datetime import datetime

import numpy as np

from .asr import Transcriber
from .audio import TARGET_SR, AudioCapture
from .config import Settings, models_dir
from .recording import RecordingWriter
from .speakers import SpeakerTracker
from .storage import Segment, Store
from .translate import Translator
from .vocab import load_vocabulary
from .voice import VoiceEngine

log = logging.getLogger(__name__)

VAD_MODEL = "silero_vad.onnx"


class Models:
    """Heavy models, loaded once and reused across meetings."""

    def __init__(self):
        self.asr: Transcriber | None = None
        self.translator: Translator | None = None
        self.speakers_ready = False
        self.settings_sig = None
        self.voice: VoiceEngine | None = None   # CPU only, so release() keeps it

    def load_voice(self) -> VoiceEngine:
        if self.voice is None:
            self.voice = VoiceEngine()
        return self.voice

    def load(self, settings: Settings, status=lambda s: None) -> None:
        sig = (settings.whisper_model, settings.device, settings.translation_model)
        if self.asr and self.settings_sig == sig:
            return
        self.release()
        terms, corrections = load_vocabulary()
        status("Loading speech recognition model…")
        self.asr = Transcriber(settings, terms, corrections)
        status("Loading translation model…")
        try:
            self.translator = Translator(settings)
        except FileNotFoundError as e:
            log.warning("%s", e)
            status(str(e))
            self.translator = None
        self.settings_sig = sig
        status(f"Models ready ({self.asr.device.upper()})")

    def release(self) -> None:
        """Free GPU memory (e.g. before the local LLM writes the minutes)."""
        self.asr = None
        self.translator = None
        self.settings_sig = None
        gc.collect()


class MeetingSession:
    def __init__(self, settings: Settings, models: Models, store: Store, title: str,
                 on_segment, on_speakers, on_status):
        self.settings, self.models, self.store = settings, models, store
        self.on_segment, self.on_speakers, self.on_status = on_segment, on_speakers, on_status
        self.title = title
        self.calendar: dict | None = None   # Outlook meeting linked to this recording
        self.meeting_id: int | None = None
        self.capture: AudioCapture | None = None
        self.tracker: SpeakerTracker | None = None
        self.recorder: RecordingWriter | None = None
        self._utterances: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._idx = 0
        self._t0 = 0.0
        self.pending = 0

    # ------------------------------------------------------------------ control
    def start(self) -> int:
        import sherpa_onnx

        self.models.load(self.settings, self.on_status)
        self.tracker = SpeakerTracker(self.settings, known_voices=self.store.known_voices(),
                                      me=self.settings.my_name)
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(models_dir() / VAD_MODEL), threshold=self.settings.vad_threshold,
                min_silence_duration=self.settings.min_silence_s, min_speech_duration=0.3,
                max_speech_duration=self.settings.max_segment_s),
            sample_rate=TARGET_SR, num_threads=1)
        self.vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=120)
        self.meeting_id = self.store.create_meeting(self.title, self.settings.audio_source, datetime.now(),
                                                    me=self.settings.my_name)
        if self.calendar:
            self.store.set_calendar(self.meeting_id, self.calendar)
        self.store.save()
        self.capture = AudioCapture(self.settings.audio_source, self.settings.mic_device,
                                    self.settings.speaker_device, on_error=self.on_status)
        if self.settings.save_audio:
            self.recorder = RecordingWriter(self.meeting_id, self.store.key, on_error=self.on_status)
        self._stop.clear()
        self._t0 = time.monotonic()
        self._threads = [threading.Thread(target=self._vad_loop, daemon=True, name="vad"),
                         threading.Thread(target=self._process_loop, daemon=True, name="asr")]
        for t in self._threads:
            t.start()
        self.capture.start()
        self.on_status("Listening…")
        return self.meeting_id

    def stop(self) -> None:
        """Stop listening; finish transcribing what was already heard."""
        if self.capture:
            self.capture.stop()
        self._stop.set()
        for t in self._threads:
            t.join(timeout=120)
        if self.recorder:
            self.recorder.close()
        if self.meeting_id is not None:
            self._save_speakers()
            self.on_status("Grouping voices…")
            try:
                n = self.store.regroup_speakers(self.meeting_id, self.settings.expected_speakers or 0,
                                                self.settings.regroup_threshold)
                log.info("regrouped into %d speakers", n)
            except Exception:
                log.exception("regrouping failed; keeping live speakers")
            self.store.end_meeting(self.meeting_id)
        self.on_status("Meeting saved")

    @property
    def level(self) -> float:
        return self.capture.level if self.capture else 0.0

    @property
    def problem(self) -> str:
        return self.capture.problem if self.capture else ""

    @property
    def audio_status(self) -> str:
        return self.capture.status if self.capture else ""

    # ------------------------------------------------------------------ speakers
    def speaker_names(self) -> dict[int, str]:
        return {k: c.name for k, c in self.tracker.clusters.items()} if self.tracker else {}

    def rename_speaker(self, key: int, name: str) -> None:
        if self.tracker:
            self.tracker.rename(key, name)
            self._save_speakers()
            self.store.save()

    def mark_me(self, key: int) -> None:
        """The user says: this speaker is me."""
        me = self.settings.my_name
        for k, name in self.speaker_names().items():
            if k != key and name == me:
                self.merge_speakers(k, key)
        self.tracker.me = me
        self.tracker.known_voices = self.store.known_voices()
        self.store.set_me(self.meeting_id, me)
        self.rename_speaker(key, me)

    def merge_speakers(self, from_key: int, into_key: int) -> None:
        if self.tracker:
            self.tracker.merge(from_key, into_key)
            self.store.merge_speakers(self.meeting_id, from_key, into_key)
            self._save_speakers()
            self.store.save()

    def _save_speakers(self) -> None:
        if not self.tracker or self.meeting_id is None:
            return
        for k, c in self.tracker.clusters.items():
            emb = c.centroid if c.centroid.size > 1 else None
            self.store.set_speaker(self.meeting_id, k, c.name, emb, c.clip)

    def speaker_clip(self, key: int):
        c = self.tracker.clusters.get(key) if self.tracker else None
        return c.clip if c else None

    # ------------------------------------------------------------------ threads
    def _vad_loop(self) -> None:
        window = 512
        buf = np.zeros(0, np.float32)
        samples_seen = 0
        while True:
            try:
                chunk = self.capture.chunks.get(timeout=0.2)
            except queue.Empty:
                if self._stop.is_set():
                    break
                continue
            if self.recorder:
                self.recorder.write(chunk)
            buf = np.concatenate([buf, chunk])
            while len(buf) >= window:
                self.vad.accept_waveform(buf[:window])
                buf = buf[window:]
                samples_seen += window
                self._drain_vad()
        self.vad.flush()
        self._drain_vad()
        self._utterances.put(None)

    def _drain_vad(self) -> None:
        while not self.vad.empty():
            seg = self.vad.front
            audio = np.array(seg.samples, dtype=np.float32)
            start = seg.start / TARGET_SR
            self.vad.pop()
            self.pending += 1
            self._utterances.put((start, start + len(audio) / TARGET_SR, audio))

    def _process_loop(self) -> None:
        while True:
            item = self._utterances.get()
            if item is None:
                break
            start, end, audio = item
            try:
                self._process(start, end, audio)
            except Exception as e:
                log.exception("processing failed")
                self.on_status(f"Error: {e}")
            finally:
                self.pending -= 1

    def _process(self, start: float, end: float, audio: np.ndarray) -> None:
        res = self.models.asr.transcribe(audio)
        if res is None:
            return
        key, changed = self.tracker.assign(audio)
        if changed:
            self._save_speakers()
            self.on_speakers(self.speaker_names())
        translations = {}
        if self.models.translator:
            translations = self.models.translator.translate_all(res.text, res.lang, self.settings.translate_to)
        seg = Segment(idx=self._idx, start=start, end=end, speaker_key=key, lang=res.lang,
                      text=res.text, translations=translations, embedding=self.tracker.utterances[-1].emb)
        self._idx += 1
        self.store.add_segment(self.meeting_id, seg)
        self.on_segment(seg, self.tracker.clusters[key].name)
