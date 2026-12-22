"""Two-way voice translation between me (Urdu or English) and another person (Arabic).

microphone -> voice activity -> language detection + speech recognition -> translation -> voice

The spoken language decides the direction: Arabic is spoken to me in English or Urdu,
everything else is spoken to the other person in Arabic. Three threads run side by side
(listen, translate, speak), so the next sentence is understood while the last one plays.

With loudspeakers the microphone would hear the translation and translate it again, so by
default it is ignored while a translation plays. A translation never starts while someone
is still talking.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .audio import TARGET_SR, AudioCapture, VoicePlayer
from .config import Settings, models_dir
from .pipeline import VAD_MODEL, Models
from .storage import Segment, Store
from .voice import VoiceEngine

log = logging.getLogger(__name__)

ME, THEM = 1, 2                 # speaker keys, also in History
NAMES = {ME: "Me", THEM: "Other person"}
MY_LANGUAGES = ["en", "ur"]
THEIR_LANGUAGE = "ar"
ECHO_TAIL_S = 0.4               # room echo and sound-card delay after a translation ends
PRE_ROLL_S = 0.3                # the voice detector can react late; keeps the first word whole
MAX_WAIT_S = 8.0                # longest a translation waits for a pause in the talking


@dataclass
class Turn:
    idx: int
    side: int                   # ME or THEM
    lang: str
    text: str
    target: str
    translation: str
    start: float
    end: float
    heard_at: float             # time.monotonic() when the sentence was complete


class ConversationSession:
    """Callbacks: on_turn(Turn), on_voice(idx, seconds) when its translation starts playing
    (seconds since the speaker finished), on_state(str) and on_status(str)."""

    def __init__(self, settings: Settings, models: Models, store: Store | None, on_turn, on_voice, on_state,
                 on_status):
        self.settings, self.models, self.store = settings, models, store
        self.on_turn, self.on_voice, self.on_state, self.on_status = on_turn, on_voice, on_state, on_status
        self.who: int | None = None            # None = detect; ME or THEM = fixed by the user
        self.capture: AudioCapture | None = None
        self.voice: VoiceEngine | None = None
        self.meeting_id: int | None = None
        self._utterances: queue.Queue = queue.Queue()
        self._to_speak: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._skip = threading.Event()         # the user pressed "Stop voice"
        self._playing = threading.Event()
        self._talking = threading.Event()      # someone is talking right now
        self._mute_until = 0.0
        self._recent = np.zeros(0, np.float32)  # last seconds given to the voice detector
        self._fed = 0                           # samples given to it since its last reset
        self._last_end = 0
        self._threads: list[threading.Thread] = []
        self._idx = 0
        self._voice_problem = ""
        self._heard = self._handled = 0        # sentences; each counter has one writing thread

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        import sherpa_onnx

        self.models.load(self.settings, self.on_status)
        if self.models.translator is None:
            raise RuntimeError("The translation model is missing. Run setup.bat once with internet.")
        self.on_status("Loading voices…")
        self.voice = self.models.load_voice()
        self.vad = sherpa_onnx.VoiceActivityDetector(sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(models_dir() / VAD_MODEL), threshold=self.settings.vad_threshold,
                min_silence_duration=self.settings.conv_silence_s, min_speech_duration=0.25,
                max_speech_duration=self.settings.max_segment_s),
            sample_rate=TARGET_SR, num_threads=1), buffer_size_in_seconds=60)
        self.capture = AudioCapture("mic", self.settings.conv_mic, on_error=self.on_status)
        self._threads = [threading.Thread(target=f, daemon=True, name=n) for f, n in
                         ((self._listen_loop, "conv-listen"), (self._translate_loop, "conv-translate"),
                          (self._speak_loop, "conv-speak"))]
        for t in self._threads:
            t.start()
        self.capture.start()
        self.on_status("Conversation started")
        self._report_state()

    def stop(self) -> None:
        self._stop.set()
        self._skip.set()
        if self.capture:
            self.capture.stop()
        for t in self._threads:
            t.join(timeout=60)
        if self.meeting_id is not None:
            self.store.end_meeting(self.meeting_id)
        self.on_status("Conversation saved in History" if self.meeting_id is not None else "Conversation ended")

    def stop_voice(self) -> None:
        """Silence the translation that is playing and drop the ones waiting."""
        while True:
            try:
                item = self._to_speak.get_nowait()
            except queue.Empty:
                break
            if item is None:                    # keep the end marker
                self._to_speak.put(None)
                break
        if self._playing.is_set():
            self._skip.set()

    @property
    def level(self) -> float:
        return self.capture.level if self.capture else 0.0

    @property
    def problem(self) -> str:
        return "\n".join(p for p in (self.capture.problem if self.capture else "", self._voice_problem) if p)

    def _report_state(self) -> None:
        if self._playing.is_set():
            self.on_state("speaking")
        elif self._heard > self._handled:
            self.on_state("translating")
        else:
            self.on_state("hearing" if self._talking.is_set() else "listening")

    # ------------------------------------------------------------------ listen
    def _muted(self) -> bool:
        return self.settings.conv_pause_mic and (self._playing.is_set() or time.monotonic() < self._mute_until)

    def _listen_loop(self) -> None:
        window, buf, was_muted = 512, np.zeros(0, np.float32), False
        keep = int((self.settings.max_segment_s + 10) * TARGET_SR)
        while not self._stop.is_set():
            try:
                chunk = self.capture.chunks.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._muted():
                if not was_muted:
                    was_muted, buf = True, buf[:0]
                    self.vad.reset()
                    self._recent, self._fed, self._last_end = self._recent[:0], 0, 0
                    self._talking.clear()
                continue
            was_muted = False
            buf = np.concatenate([buf, chunk])
            while len(buf) >= window:
                self.vad.accept_waveform(buf[:window])
                self._recent = np.concatenate([self._recent[-keep:], buf[:window]])
                self._fed += window
                buf = buf[window:]
                self._drain_vad()
            talking = self.vad.is_speech_detected()
            if talking != self._talking.is_set():
                (self._talking.set if talking else self._talking.clear)()
                self._report_state()
        self.vad.flush()
        self._drain_vad()
        self._utterances.put(None)

    def _drain_vad(self) -> None:
        while not self.vad.empty():
            seg = self.vad.front
            audio, start = np.array(seg.samples, dtype=np.float32), seg.start
            self.vad.pop()
            offset = self._fed - len(self._recent)              # position of _recent[0]
            begin = max(start - int(PRE_ROLL_S * TARGET_SR), self._last_end, offset)
            if begin < start:
                audio = np.concatenate([self._recent[begin - offset:start - offset], audio])
            self._last_end = start + len(seg.samples)
            self._heard += 1
            self._utterances.put((audio, time.monotonic(), self.who))

    # ------------------------------------------------------------------ translate
    def _translate_loop(self) -> None:
        t0 = time.monotonic()
        while (item := self._utterances.get()) is not None:
            audio, heard_at, who = item
            self._report_state()
            try:
                turn = self._translate(audio, heard_at, who, t0)
                if turn:
                    self._save(turn)
                    self.on_turn(turn)
                    if not self._stop.is_set():
                        self._to_speak.put(turn)
            except Exception as e:
                log.exception("conversation turn failed")
                self.on_status(f"Error: {e}")
            finally:
                self._handled += 1
                self._report_state()
        self._to_speak.put(None)

    def _translate(self, audio: np.ndarray, heard_at: float, who: int | None, t0: float) -> Turn | None:
        languages = {ME: MY_LANGUAGES, THEM: [THEIR_LANGUAGE]}.get(who, [THEIR_LANGUAGE, *MY_LANGUAGES])
        res = self.models.asr.transcribe(audio, languages=languages)
        if res is None:
            return None
        side = THEM if res.lang == THEIR_LANGUAGE else ME
        target = self.settings.conv_hear if side == THEM else THEIR_LANGUAGE
        translation = self.models.translator.translate(res.text, res.lang, target)
        end = heard_at - t0
        turn = Turn(self._idx, side, res.lang, res.text, target, translation,
                    max(0.0, end - len(audio) / TARGET_SR), max(0.0, end), heard_at)
        self._idx += 1
        return turn

    def _save(self, turn: Turn) -> None:
        if not (self.store and self.settings.conv_save):
            return
        if self.meeting_id is None:             # only conversations with something said are kept
            now = datetime.now()
            self.meeting_id = self.store.create_meeting(f"Conversation {now:%Y-%m-%d %H:%M}", "conversation", now)
            for key, name in NAMES.items():
                self.store.set_speaker(self.meeting_id, key, name)
        self.store.add_segment(self.meeting_id, Segment(
            idx=turn.idx, start=turn.start, end=turn.end, speaker_key=turn.side, lang=turn.lang,
            text=turn.text, translations={turn.target: turn.translation}))

    # ------------------------------------------------------------------ speak
    def _speak_loop(self) -> None:
        while (turn := self._to_speak.get()) is not None:
            if self._stop.is_set():
                continue
            try:
                self._speak(turn)
                self._voice_problem = ""
            except Exception as e:
                log.exception("speaking failed")
                self._voice_problem = f"The translation could not be spoken: {e}"
                self.on_status(self._voice_problem)
            finally:
                if self._playing.is_set():
                    self._mute_until = time.monotonic() + ECHO_TAIL_S
                    self._playing.clear()
                self._skip.clear()
                self._report_state()

    def _speak(self, turn: Turn) -> None:
        s = self.settings
        to_them = turn.side == ME
        speech = self.voice.stream(turn.translation, turn.target, s.conv_their_voice if to_them else s.conv_my_voice)
        with ThreadPoolExecutor(1, "conv-synth") as pool:
            part = next(speech, None)           # prepare the sound first, then wait for a pause
            if part is None:
                return
            self._wait_for_pause()
            if self._stop.is_set():
                return
            self._playing.set()
            self._report_state()
            with VoicePlayer(s.conv_their_output if to_them else s.conv_my_output, part.samplerate) as out:
                self.on_voice(turn.idx, time.monotonic() - turn.heard_at)
                while part is not None and not self._skip.is_set():
                    following = pool.submit(next, speech, None)   # made while this sentence plays
                    if not out.play(part.samples, self._skip):
                        break
                    part = following.result()
                out.finish(self._skip)

    def _wait_for_pause(self) -> None:
        if not self.settings.conv_pause_mic:
            return
        deadline = time.monotonic() + MAX_WAIT_S
        while self._talking.is_set() and time.monotonic() < deadline and not self._stop.is_set():
            time.sleep(0.05)
