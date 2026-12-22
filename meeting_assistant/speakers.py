"""Speaker detection, counting and voice recognition.

Each utterance gets a voice fingerprint (CAM++ speaker embedding, via sherpa-onnx).

* Live: utterances are grouped on the fly. A new "Speaker N" is only created for a clear,
  long-enough utterance that resembles nobody heard so far, and never beyond the expected
  number of people when you set one.
* After the meeting: every utterance is grouped again in one pass over the whole meeting
  (average-linkage clustering), which is far more reliable than the live guess. Tiny
  "speakers" with one or two short lines are merged into the closest real speaker.
* Speakers you named and saved ("Remember voice") are recognised in later meetings.
* Your own voice ("My voice") is checked first on every line, so your words are always marked as yours.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import numpy as np

from .config import Settings, models_dir

log = logging.getLogger(__name__)

EMBED_MODEL = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
MIN_EMBED_S = 1.0        # shorter clips give unreliable fingerprints
MIN_NEW_SPEAKER_S = 2.0  # only a clear, longer utterance may start a new speaker
CLIP_S = 6.0             # length of the voice sample kept for "Play voice"
ME_THRESHOLD = 0.50      # similarity to your own voiceprint. On 40 speakers, clean and phone-quality sound:
                         # 90-98% of single lines found, about 1 in 1,000 lines of other people mistaken
DEFAULT_NAME = re.compile(r"^Speaker \d+$")


def _norm(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def is_default_name(name: str) -> bool:
    return bool(DEFAULT_NAME.match(name or ""))


def to_clip(audio: np.ndarray) -> np.ndarray:
    """Middle CLIP_S seconds as int16 (small, and enough to recognise a voice)."""
    n = int(CLIP_S * 16000)
    if len(audio) > n:
        start = (len(audio) - n) // 2
        audio = audio[start:start + n]
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16)


@dataclass
class SpeakerCluster:
    key: int
    name: str
    centroid: np.ndarray
    weight: float = 0.0          # seconds of speech behind the centroid
    count: int = 1
    seconds: float = 0.0
    auto_named: bool = False
    clip: np.ndarray | None = None

    def add(self, emb: np.ndarray, dur: float) -> None:
        w = min(dur, 10.0)
        self.centroid = _norm(self.centroid * self.weight + emb * w)
        self.weight += w


@dataclass
class Utterance:
    key: int
    emb: np.ndarray | None
    dur: float


@dataclass
class SpeakerTracker:
    settings: Settings
    known_voices: dict[str, np.ndarray] = field(default_factory=dict)
    clusters: dict[int, SpeakerCluster] = field(default_factory=dict)
    utterances: list[Utterance] = field(default_factory=list)
    last_key: int | None = None
    extractor: object = None
    me: str = ""     # name of the app's user; their voiceprint is known_voices[me]

    def __post_init__(self):
        if self.extractor is None:
            import sherpa_onnx

            path = models_dir() / EMBED_MODEL
            if not path.exists():
                raise FileNotFoundError(f"Speaker model missing: {path}. Run setup.bat first.")
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=2)
            self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def embed(self, audio: np.ndarray) -> np.ndarray:
        s = self.extractor.create_stream()
        s.accept_waveform(16000, audio.astype(np.float32))
        s.input_finished()
        return _norm(np.array(self.extractor.compute(s), dtype=np.float32))

    def _match_known(self, emb: np.ndarray) -> str | None:
        best, best_sim = None, self.settings.voice_match_threshold
        for name, v in self.known_voices.items():
            sim = float(np.dot(emb, _norm(v)))
            if sim > best_sim:
                best, best_sim = name, sim
        return best or (self.me if self._is_me(emb) else None)

    def _is_me(self, emb: np.ndarray) -> bool:
        v = self.known_voices.get(self.me)
        return v is not None and v.shape == emb.shape and float(np.dot(emb, _norm(v))) >= ME_THRESHOLD

    def _my_cluster(self) -> SpeakerCluster | None:
        return next((c for c in self.clusters.values() if c.name == self.me), None)

    def _new_cluster(self, emb: np.ndarray, dur: float) -> SpeakerCluster:
        key = max(self.clusters, default=0) + 1
        c = SpeakerCluster(key=key, name=f"Speaker {key}", centroid=emb, weight=min(dur, 10.0), seconds=0.0,
                           count=0)
        self.clusters[key] = c
        return c

    def assign(self, audio: np.ndarray) -> tuple[int, bool]:
        """Return (speaker key, speaker list changed)."""
        dur = len(audio) / 16000
        emb = self.embed(audio) if dur >= MIN_EMBED_S else None
        changed = False
        if emb is None:
            if self.last_key is None:  # very first words of the meeting
                c, changed = self._new_cluster(np.zeros(1, np.float32), dur), True
            else:
                c = self.clusters[self.last_key]
        else:
            best, best_sim = None, -1.0
            for cl in self.clusters.values():
                if cl.centroid.shape != emb.shape:  # placeholder from a short first line
                    cl.centroid, cl.weight = emb, 0.0
                sim = float(np.dot(emb, cl.centroid))
                if sim > best_sim:
                    best, best_sim = cl, sim
            limit = self.settings.expected_speakers or 0
            room = not limit or len(self.clusters) < limit
            may_create = room and (dur >= MIN_NEW_SPEAKER_S or best is None)
            mine = self._is_me(emb)
            if mine and self._my_cluster():
                c = self._my_cluster()
                c.add(emb, dur)
            elif mine and room and (best is None or best_sim < self.settings.speaker_threshold):
                c, changed = self._new_cluster(emb, dur), True
                c.name, c.auto_named = self.me, True
            elif best is not None and (best_sim >= self.settings.speaker_threshold or not may_create):
                c = best
                if best_sim >= self.settings.speaker_threshold:  # a forced, doubtful match must not
                    c.add(emb, dur)                              # blur this speaker's voiceprint
            else:
                c, changed = self._new_cluster(emb, dur), True
        c.count += 1
        c.seconds += dur
        if dur >= 1.5 and (c.clip is None or len(c.clip) < min(len(audio), CLIP_S * 16000)):
            c.clip = to_clip(audio)
        if emb is not None and not c.auto_named and is_default_name(c.name):
            known = self._match_known(c.centroid)
            if known and known not in {x.name for x in self.clusters.values()}:
                c.name, c.auto_named, changed = known, True, True
        self.utterances.append(Utterance(c.key, emb, dur))
        self.last_key = c.key
        return c.key, changed

    def rename(self, key: int, name: str) -> None:
        if key in self.clusters:
            self.clusters[key].name = name

    def merge(self, from_key: int, into_key: int) -> None:
        a, b = self.clusters.pop(from_key, None), self.clusters.get(into_key)
        if a and b:
            if a.centroid.shape == b.centroid.shape:
                b.centroid = _norm(b.centroid * b.weight + a.centroid * a.weight)
            b.weight += a.weight
            b.count += a.count
            b.seconds += a.seconds
            if b.clip is None or (a.clip is not None and len(a.clip) > len(b.clip)):
                b.clip = a.clip
        for u in self.utterances:
            if u.key == from_key:
                u.key = into_key
        if self.last_key == from_key:
            self.last_key = into_key

    @property
    def count(self) -> int:
        return len(self.clusters)


# ====================================================================== your own voice
def voiceprint(audio: np.ndarray, extractor=None, min_seconds: float = 8.0) -> np.ndarray:
    """The fingerprint of one person's voice from a short recording. Raises ValueError, in words for
    the user, when the recording is not good enough."""
    import sherpa_onnx

    vad = sherpa_onnx.VoiceActivityDetector(sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(model=str(models_dir() / "silero_vad.onnx"), threshold=0.5,
                                                    min_silence_duration=0.3, min_speech_duration=0.3,
                                                    max_speech_duration=5.0),
        sample_rate=16000, num_threads=1), buffer_size_in_seconds=60)
    parts = []
    for i in range(0, len(audio) - 511, 512):
        vad.accept_waveform(audio[i:i + 512])
    vad.flush()
    while not vad.empty():
        parts.append(np.array(vad.front.samples, np.float32))
        vad.pop()
    heard = sum(len(p) for p in parts) / 16000
    if heard < min_seconds:
        raise ValueError(f"Only {heard:.0f} seconds of speech were heard. Please speak louder, closer to the "
                         "microphone and without long pauses.")
    tracker = SpeakerTracker(Settings(), extractor=extractor)
    embs = np.stack([tracker.embed(p) for p in parts if len(p) >= 1.5 * 16000] or [tracker.embed(np.concatenate(parts))])
    mean = _norm(embs.mean(axis=0))
    if float(np.median(embs @ mean)) < 0.6:
        raise ValueError("The recording is not clear enough. Please try again in a quiet place, with only you talking.")
    return mean


# ====================================================================== whole-meeting regrouping
def regroup(embs: list[np.ndarray | None], durs: list[float], n_speakers: int = 0,
            threshold: float = 0.30, min_seconds: float = 8.0, min_lines: int = 2,
            fold_similarity: float = 0.20) -> list[int]:
    """Group all utterances of a meeting. Returns a label 0..k-1 per utterance, numbered in
    order of first appearance.

    1. Average-linkage clustering of all fingerprints, cut at ``threshold`` similarity.
    2. Tiny groups (< ``min_seconds`` of speech and <= ``min_lines`` lines) are folded into
       the most similar group: they are almost always the same person on a bad line.
    3. With ``n_speakers`` set, the most similar groups are merged until that many remain.
    4. A few rounds of "move each line to the nearest speaker" clean up the borders.
    Short lines without a reliable fingerprint follow the nearest voice / the neighbouring line.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    n = len(durs)
    if n == 0:
        return []
    good = [i for i in range(n) if embs[i] is not None and durs[i] >= 1.5]
    if len(good) < 2:
        return [0] * n
    E = {i: _norm(embs[i]) for i in range(n) if embs[i] is not None}
    X = np.stack([E[i] for i in good])
    lab = fcluster(linkage(X, method="average", metric="cosine"), t=1.0 - threshold, criterion="distance")
    groups: dict[int, list[int]] = {}
    for i, l in zip(good, lab):
        groups.setdefault(int(l), []).append(i)

    def centroid(members):
        return _norm(sum(E[i] * min(durs[i], 10.0) for i in members))

    def seconds(members):
        return sum(durs[i] for i in members)

    def nearest(g):
        cg = centroid(groups[g])
        sims = {h: float(np.dot(cg, centroid(groups[h]))) for h in groups if h != g}
        h = max(sims, key=sims.get)
        return h, sims[h]

    # A tiny group is folded in when its voice is still somewhat close to a real speaker
    # (typical for one person on a bad line), or when it is too short to be trusted at all.
    # In a recording of a minute or two everybody speaks little, so the limits shrink with it.
    speech = sum(durs)
    min_seconds, too_short = min(min_seconds, 0.05 * speech), min(3.0, 0.05 * speech)
    kept: set[int] = set()
    while len(groups) > max(1, n_speakers):
        small = [g for g, m in groups.items()
                 if g not in kept and seconds(m) < min_seconds and len(m) <= min_lines]
        if not small:
            break
        g = min(small, key=lambda x: seconds(groups[x]))
        h, sim = nearest(g)
        if sim >= fold_similarity or seconds(groups[g]) < too_short:
            groups[h] += groups.pop(g)
        else:
            kept.add(g)
    while n_speakers and len(groups) > n_speakers:
        keys = list(groups)
        C = np.stack([centroid(groups[k]) for k in keys])
        S = C @ C.T
        np.fill_diagonal(S, -2)
        a, b = np.unravel_index(np.argmax(S), S.shape)
        ga, gb = keys[a], keys[b]
        if seconds(groups[ga]) < seconds(groups[gb]):
            ga, gb = gb, ga
        groups[ga] += groups.pop(gb)

    # refine: reassign every fingerprinted line to its nearest speaker
    for _ in range(3):
        cents = {g: centroid(m) for g, m in groups.items() if m}
        keys = list(cents)
        C = np.stack([cents[k] for k in keys])
        new: dict[int, list[int]] = {k: [] for k in keys}
        for i in good:
            new[keys[int(np.argmax(C @ E[i]))]].append(i)
        new = {k: v for k, v in new.items() if v}
        if new == groups:
            break
        groups = new

    cents = {g: centroid(m) for g, m in groups.items()}
    label: list = [None] * n
    for g, m in groups.items():
        for i in m:
            label[i] = g
    for i in range(n):  # short lines that still have a fingerprint
        if label[i] is None and i in E:
            label[i] = max(cents, key=lambda g: float(np.dot(E[i], cents[g])))
    for i in range(n):  # no fingerprint at all: same speaker as the line before (or after)
        if label[i] is None:
            prev = next((label[j] for j in range(i - 1, -1, -1) if label[j] is not None), None)
            nxt = next((label[j] for j in range(i + 1, n) if label[j] is not None), None)
            label[i] = prev if prev is not None else nxt
    order: dict[int, int] = {}
    for g in label:
        order.setdefault(g, len(order))
    return [order[g] for g in label]


def name_groups(labels: list[int], old_keys: list[int], old_names: dict[int, str],
                durs: list[float]) -> dict[int, str]:
    """Carry names the user gave (or recognised voices) over to the new groups."""
    votes: dict[tuple[int, str], float] = {}
    for lab, ok, d in zip(labels, old_keys, durs):
        nm = old_names.get(ok, "")
        if nm and not is_default_name(nm):
            votes[lab, nm] = votes.get((lab, nm), 0.0) + d
    names: dict[int, str] = {}
    used: set[str] = set()
    # A name goes to the group where most of that person's lines ended up, so that one stray
    # line cannot give their name to somebody else.
    for lab, nm in sorted(votes, key=votes.get, reverse=True):
        if lab not in names and nm not in used:
            names[lab] = nm
            used.add(nm)
    k = 1
    for lab in sorted(set(labels)):
        if lab not in names:
            while f"Speaker {k}" in used:
                k += 1
            names[lab] = f"Speaker {k}"
            used.add(names[lab])
    return names


def recognise(labels: list[int], embs: list[np.ndarray | None], durs: list[float], names: dict[int, str],
              known: dict[str, np.ndarray], me: str = "", threshold: float = 0.62) -> tuple[list[int], dict[int, str]]:
    """Name whole-meeting groups by their voice. Names already given are kept. Several groups with
    your own voice become one. Returns (labels, names)."""
    names = dict(names)
    cents = {}
    for lab in set(labels):
        good = [i for i, l in enumerate(labels) if l == lab and embs[i] is not None]
        if good:
            cents[lab] = _norm(sum(embs[i] * min(durs[i], 10.0) for i in good))

    def sim(lab, name):
        v = known.get(name)
        return float(np.dot(cents[lab], _norm(v))) if v is not None and v.shape == cents[lab].shape else -1.0

    if me:
        mine = [l for l in cents if names[l] == me or
                (is_default_name(names[l]) and sim(l, me) >= ME_THRESHOLD)]
        if mine:
            keep = min(mine)
            labels = [keep if l in mine else l for l in labels]
            names = {l: n for l, n in names.items() if l not in mine} | {keep: me}
            cents = {l: c for l, c in cents.items() if l not in mine}
    pairs = sorted(((sim(l, n), l, n) for l in cents if is_default_name(names[l]) for n in known if n != me),
                   reverse=True)
    for s, lab, name in pairs:
        if s >= threshold and is_default_name(names[lab]) and name not in names.values():
            names[lab] = name
    unnamed = (lab for lab in sorted(names) if is_default_name(names[lab]))
    return labels, names | {lab: f"Speaker {i}" for i, lab in enumerate(unnamed, 1)}     # no gaps in the numbers
