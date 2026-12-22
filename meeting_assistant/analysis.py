"""Analysis of a saved recording: less background noise, who spoke when, then text and translation.

It hears the whole meeting at once, so it separates people better than the live view:
* A segmentation network (pyannote 3.0) finds the moments where one voice stops and another starts,
  also inside one breath of speech.
* The turns are grouped by voice over the whole meeting, and remembered voices get their names.
Background noise can be removed first (GTCRN). That is off by default: on test recordings, cleaned sound did
not separate people better and made noisy Arabic slightly harder to recognise.
The result is stored next to the live transcript and never replaces it.
"""
from __future__ import annotations

import hashlib
import logging
import shutil
import tarfile
import threading
import urllib.request
from typing import Callable

import numpy as np

from .audio import TARGET_SR
from .config import Settings, models_dir
from .recording import Recording, recording_path
from .speakers import EMBED_MODEL, MIN_EMBED_S, SpeakerTracker, is_default_name, name_groups, recognise, regroup, to_clip
from .storage import Segment, Store

log = logging.getLogger(__name__)

GITHUB = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
DENOISER = "gtcrn_simple.onnx"
SEGMENTER = "sherpa-onnx-pyannote-segmentation-3-0"
# file that must exist -> (address, sha256 of the download)
MODELS = {
    DENOISER: (f"{GITHUB}/speech-enhancement-models/{DENOISER}", "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534"),
    f"{SEGMENTER}/model.onnx": (f"{GITHUB}/speaker-segmentation-models/{SEGMENTER}.tar.bz2", "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"),
}
JOIN_GAP_S = 1.0        # a pause shorter than this does not split one person's line
MAX_LINE_S = 25.0       # Whisper hears at most 30 seconds at a time


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------------- models
def missing_models() -> list[str]:
    return [name for name in MODELS if not (models_dir() / name).exists()]


def download_models(progress: Callable[[str], None] = lambda m: None) -> None:
    """About 8 MB, once."""
    for name in missing_models():
        url, sha256 = MODELS[name]
        progress("Downloading the models for analysis (8 MB)…")
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError("The download is damaged. Please try again.")
        part = models_dir() / (url.rsplit("/", 1)[1] + ".part")
        part.write_bytes(data)
        try:
            if url.endswith(".tar.bz2"):
                staging = models_dir() / f"{SEGMENTER}.unpack"
                shutil.rmtree(staging, ignore_errors=True)
                with tarfile.open(part, "r:bz2") as t:
                    t.extractall(staging, filter="data")
                shutil.rmtree(models_dir() / SEGMENTER, ignore_errors=True)
                (staging / SEGMENTER).replace(models_dir() / SEGMENTER)
                shutil.rmtree(staging, ignore_errors=True)
            else:
                part.replace(models_dir() / name)
        finally:
            part.unlink(missing_ok=True)


class Denoiser:
    """Removes steady noise such as air conditioning, fans and hum."""
    CONTEXT = TARGET_SR     # the network needs a moment of sound to learn what the noise is

    def __init__(self):
        import sherpa_onnx as so
        self._net = so.OfflineSpeechDenoiser(so.OfflineSpeechDenoiserConfig(
            model=so.OfflineSpeechDenoiserModelConfig(
                gtcrn=so.OfflineSpeechDenoiserGtcrnModelConfig(model=str(models_dir() / DENOISER)), num_threads=2)))

    def clean(self, audio: np.ndarray, before: np.ndarray | None = None) -> np.ndarray:
        """``before`` is the sound just ahead of ``audio``; it is used as context and not returned."""
        k = 0 if before is None else len(before)
        x = audio if not k else np.concatenate([before, audio])
        y = np.asarray(self._net.run(x.astype(np.float32), TARGET_SR).samples, np.float32)[k:k + len(audio)]
        return np.pad(y, (0, len(audio) - len(y)))


def as_float(pcm: np.ndarray) -> np.ndarray:
    return pcm.astype(np.float32) / 32768.0


# ---------------------------------------------------------------------- who spoke when
def find_turns(audio: np.ndarray, progress: Callable[[float], None] = lambda f: None,
               cancel: threading.Event | None = None) -> list[tuple[float, float]]:
    """Stretches of speech by one person: (start, end) in seconds."""
    import sherpa_onnx as so
    # The clustering is left practically off here (threshold 0.05): only the borders are used, the
    # voices are grouped by regroup(), which made fewer mistakes on real meetings.
    d = so.OfflineSpeakerDiarization(so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(models_dir() / SEGMENTER / "model.onnx")),
            num_threads=4),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=str(models_dir() / EMBED_MODEL), num_threads=4),
        clustering=so.FastClusteringConfig(num_clusters=-1, threshold=0.05),
        min_duration_on=0.3, min_duration_off=0.5))
    size, out = 600 * TARGET_SR, []
    for i in range(0, len(audio), size):    # ten minutes at a time keeps memory low and Cancel quick
        if cancel and cancel.is_set():
            raise Cancelled
        part = audio[i:i + size]
        if len(part) >= TARGET_SR:
            out += [(s.start + i / TARGET_SR, s.end + i / TARGET_SR)
                    for s in d.process(part).sort_by_start_time()]
        progress(min(1.0, (i + size) / len(audio)))
    return out


def join_turns(turns: list[tuple[float, float]], labels: list[int]) -> list[tuple[float, float, int]]:
    """Neighbouring turns of one person become one line of at most MAX_LINE_S; longer turns are cut."""
    out: list[list] = []
    for (s, e), lab in sorted(zip(turns, labels)):
        if out and out[-1][2] == lab and s - out[-1][1] <= JOIN_GAP_S and e - out[-1][0] <= MAX_LINE_S:
            out[-1][1] = max(e, out[-1][1])
            continue
        while e - s > MAX_LINE_S:
            out.append([s, s + MAX_LINE_S, lab])
            s += MAX_LINE_S
        out.append([s, e, lab])
    return [tuple(x) for x in out]


# ---------------------------------------------------------------------- the whole job
class Analyzer:
    def __init__(self, settings: Settings, models, store: Store):
        self.settings, self.models, self.store = settings, models, store
        self.cancel = threading.Event()

    def _check(self) -> None:
        if self.cancel.is_set():
            raise Cancelled

    def _denoise(self, audio: np.ndarray, progress) -> np.ndarray:
        net, size = Denoiser(), 30 * TARGET_SR
        out = np.empty_like(audio)
        for i in range(0, len(audio), size):
            self._check()
            progress("Removing background noise…", 2)
            out[i:i + size] = net.clean(audio[i:i + size], audio[max(0, i - net.CONTEXT):i])
        return out

    def run(self, meeting_id: int, people: int = 0, denoise: bool = False,
            progress: Callable[[str, int], None] = lambda text, percent: None) -> int:
        """Returns the id of the stored result. ``people`` 0 = find out."""
        st = self.settings
        if missing_models():
            download_models(lambda m: progress(m, 0))
        progress("Opening the recording…", 1)
        audio = as_float(Recording(recording_path(meeting_id), self.store.key).read())
        if len(audio) < TARGET_SR:
            raise ValueError("This recording is empty.")
        meeting = self.store.get_meeting(meeting_id)

        if denoise:
            audio = self._denoise(audio, progress)
        turns = find_turns(audio, lambda f: progress("Finding out who speaks when…", 3 + int(27 * f)), self.cancel)
        if not turns:
            raise ValueError("Nobody speaks in this recording.")
        tracker = SpeakerTracker(st)
        embs, durs = [], []
        for i, (s, e) in enumerate(turns):
            self._check()
            piece = audio[int(s * TARGET_SR):int(e * TARGET_SR)]
            embs.append(tracker.embed(piece) if len(piece) >= MIN_EMBED_S * TARGET_SR else None)
            durs.append(e - s)
            if i % 20 == 0:
                progress("Comparing the voices…", 30 + 10 * i // len(turns))
        labels = regroup(embs, durs, people, st.regroup_threshold)
        me = st.my_name or meeting.me
        labels, names = recognise(labels, embs, durs, name_groups(labels, [0] * len(labels), {}, durs),
                                  self._known(meeting, me), me, st.voice_match_threshold)

        lines = join_turns(turns, labels)
        progress("Loading speech recognition…", 41)
        self.models.load(st, lambda m: progress(m, 41))
        segments: list[Segment] = []
        clips: dict[int, np.ndarray] = {}
        for i, (s, e, lab) in enumerate(lines):
            self._check()
            progress(f"Writing down what was said… {i + 1} of {len(lines)}", 42 + 43 * i // len(lines))
            piece = audio[int(s * TARGET_SR):int(e * TARGET_SR)]
            if len(piece) > len(clips.get(lab, ())):
                clips[lab] = piece
            res = self.models.asr.transcribe(piece)
            if res is None:
                continue
            tr = self.models.translator
            segments.append(Segment(
                idx=len(segments), start=s, end=e, speaker_key=lab + 1, lang=res.lang, text=res.text,
                translations=tr.translate_all(res.text, res.lang, st.translate_to) if tr else {},
                embedding=tracker.embed(piece) if len(piece) >= MIN_EMBED_S * TARGET_SR else None))
        if not segments:
            raise ValueError("No words could be understood in this recording.")
        used = sorted({s.speaker_key for s in segments})
        return self.store.save_analysis(meeting_id, segments, {k: names[k - 1] for k in used}, me,
                                        {k: to_clip(clips[k - 1]) for k in used})

    def _known(self, meeting, me: str) -> dict[str, np.ndarray]:
        """Remembered voices, plus the people who were named in the live meeting."""
        known = {}
        for key, name in meeting.speakers.items():
            emb = self.store.speaker_embedding(meeting.id, key)
            if emb is not None and not is_default_name(name):
                known[name] = emb
        return known | self.store.known_voices()
