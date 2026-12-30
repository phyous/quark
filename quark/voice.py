"""Speech for the videos: Quark's voice, the people's voices, and Quark's small sounds.

Two providers, both cached by content. ``say``: the Mac's own speech, free and local, used for the
examination previews. ``elevenlabs``: ElevenLabs' fast model with its stock voices, used for the
films that get posted (needs ELEVENLABS_API_KEY in the repo's .env; only the lines of dialogue are
sent). Quark's voice is a bright voice shifted up a little so that it sounds small. The rest of the
system only needs a sound file and its length.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import wave
from pathlib import Path

import numpy as np

from . import keys
from .sounds import SOUNDS16, base, shade

ROOT = Path(__file__).resolve().parent.parent
RATE = 44100

# ElevenLabs stock voices (voice id, pitch shift) standing in for the Mac voices the scenes name.
EL_MODEL = "eleven_flash_v2_5"
EL_QUARK = ("JBFqnCBsd6RMkjVDRZzb", 1.08)  # George: a warm, dry storyteller, in a small body
# Pitch shifts the voice and its resonances together to suggest a small body.
QUARK_VOICE = dict(id=EL_QUARK[0], name="George", model="eleven_v4_turbo", pitch=EL_QUARK[1], tempo=0.97)
# the light machine edge: two short reflections as from inside a plastic shell, a little presence, no boom
MACHINE = "highpass=f=130,aecho=0.85:0.5:7|13:0.16|0.09,equalizer=f=2600:t=q:w=1.1:g=2.5,equalizer=f=320:t=q:w=1:g=-1.5"
EL_VOICES = {
    "Grandma": ("pFZP5JQG7iQjIQuC4Bku", 0.95),  # Lily
    "Grandpa": ("pqHfZKP75CvOlQylNhV4", 1.0),  # Bill
    "Daniel": ("iP95p4xoKVk53GoZ742B", 1.0),  # Chris
    "Karen": ("EXAVITQu4vr4xnSDxMaL", 1.0),  # Sarah
    "Tessa": ("XrExE9yKIg1WjnnlVkGX", 1.0),  # Matilda
    "Samantha": ("FGY2WhTYpPnrIDTdsKH5", 1.0),  # Laura
    "Alex": ("bIHbv24MWmeRgasZH58o", 1.0),  # Will
    "Fred": ("CwhRBWXzGAHq8TQ4Fs17", 1.0),  # Roger
    "Moira": ("Xb7hH8MSUJpSbSDYk0k2", 1.0),  # Alice
    "Rishi": ("cjVigY5qzO86Huf0OWal", 1.0),  # Eric (George is Quark)
}


def _clean(text: str) -> str:
    """What is actually said: stage directions such as *sniff* are not read out."""
    import re

    return re.sub(r"\s+", " ", re.sub(r"\*[^*]*\*", " ", text)).strip() or "Hm."


class Voice:
    def __init__(self, cache: Path = ROOT / "work" / "voice", quark_voice: str = "Samantha", pitch: float = 1.32, tempo: float = 1.06,
                 provider: str = "say"):
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.quark_voice, self.pitch, self.tempo = quark_voice, pitch, tempo
        self.provider = provider
        self._key = keys.get("ELEVENLABS_API_KEY") if provider == "elevenlabs" else None
        if provider == "elevenlabs" and not self._key:
            raise RuntimeError("provider elevenlabs needs ELEVENLABS_API_KEY in the environment or the repo's .env")

    def _eleven(self, text: str, voice_id: str, pitch: float = 1.0, model: str = "", machine: bool = False, tempo: float = 1.0) -> Path:
        model = model or EL_MODEL
        key = hashlib.sha1((f"el|{model}|{voice_id}|{pitch}|{text}" + (f"|{MACHINE}|{tempo}" if machine else "")).encode()).hexdigest()[:16]
        out = self.cache / f"el_{key}.wav"
        if out.exists():
            return out
        import httpx

        r = httpx.post(f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}", params={"output_format": "mp3_44100_128"},
                       headers={"xi-api-key": self._key}, timeout=60,
                       json={"text": text, "model_id": model, "voice_settings": {"stability": 0.45, "similarity_boost": 0.75}})
        r.raise_for_status()
        raw = self.cache / f"el_{key}.mp3"
        raw.write_bytes(r.content)
        filt = f"aresample={RATE},asetrate={RATE}*{pitch},aresample={RATE},atempo={tempo / pitch:.4f}" if pitch != 1.0 or tempo != 1.0 else f"aresample={RATE}"
        if machine:
            filt += "," + MACHINE
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-af", filt, "-ar", str(RATE), "-ac", "1", str(out)], check=True)
        raw.unlink(missing_ok=True)
        return out

    def _say(self, text: str, voice: str, pitch: float = 1.0, tempo: float = 1.0, rate: int = 175) -> Path:
        key = hashlib.sha1(f"{voice}|{pitch}|{tempo}|{rate}|{text}".encode()).hexdigest()[:16]
        out = self.cache / f"{key}.wav"
        if out.exists():
            return out
        raw = self.cache / f"{key}.aiff"
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(raw), text], check=True, capture_output=True)
        filt = f"asetrate={RATE}*{pitch},aresample={RATE},atempo={tempo / pitch:.4f}" if pitch != 1.0 or tempo != 1.0 else f"aresample={RATE}"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ar", str(RATE), "-af", f"aresample={RATE}," + filt, "-ac", "1",
                        str(out)], check=True)
        raw.unlink(missing_ok=True)
        return out

    @staticmethod
    def seconds(path: Path) -> float:
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()

    def quark(self, text: str) -> tuple[str, float]:
        """Quark says something: (sound file, seconds)."""
        text = _clean(text)
        if self.provider == "elevenlabs":
            p = self._eleven(text, QUARK_VOICE["id"], QUARK_VOICE["pitch"], QUARK_VOICE["model"], True, QUARK_VOICE["tempo"])
            return str(p), self.seconds(p) + 0.15
        p = self._say(text, self.quark_voice, self.pitch, self.tempo, rate=185)
        return str(p), self.seconds(p) + 0.15

    def person(self, text: str, voice: str) -> str:
        text = _clean(text)
        pitch = 1.22 if voice.startswith("child:") else 1.0
        voice = voice.split(":", 1)[-1]
        if self.provider == "elevenlabs":
            vid, shift = EL_VOICES.get(voice, EL_VOICES["Samantha"])
            return str(self._eleven(text, vid, round(shift * (1.16 if pitch > 1 else 1.0), 3)))
        try:
            return str(self._say(text, voice, pitch, 1.0))
        except subprocess.CalledProcessError:
            return str(self._say(text, "Samantha", pitch, 1.0))

    def chirp(self, kind: str) -> str:
        """A small sound Quark makes without words (SOUNDS): a file, synthesized once and kept."""
        out = self.cache / f"sound2_{_sound_key(kind)}.wav"
        if not out.exists():
            pcm = (synth_sound(kind) * 32767).astype(np.int16)
            with wave.open(str(out), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(pcm.tobytes())
        return str(out)


# Quark's sounds without words. Each is one or more glides (start Hz, end Hz, seconds, gap after), a loudness, and what
# the sound is called in a transcript. "mm" and "hm?" are the two it has had since generation 0; the rest came with
# generation 14, after Ben Burtt's rule for WALL-E: part voice, part machine, never a word.
SOUNDS = {
    "mm": dict(notes=[(620, 540, 0.28, 0.0)], gain=0.32, words="a small mm"),
    "hm?": dict(notes=[(520, 820, 0.36, 0.0)], gain=0.32, words="a questioning hm"),
    "oh": dict(notes=[(500, 740, 0.13, 0.0)], gain=0.30, words="a quick rising chirp"),
    "hum": dict(notes=[(330, 350, 0.42, 0.0)], gain=0.20, vibrato=6.0, words="a low thinking hum"),
    "hello": dict(notes=[(520, 660, 0.14, 0.05), (680, 900, 0.18, 0.0)], gain=0.32, words="a two-note hello"),
    "yes": dict(notes=[(520, 640, 0.11, 0.04), (700, 860, 0.14, 0.0)], gain=0.30, words="two bright rising notes"),
    "no": dict(notes=[(620, 500, 0.13, 0.05), (500, 380, 0.17, 0.0)], gain=0.28, words="two falling notes"),
    "happy": dict(notes=[(600, 880, 0.09, 0.02), (720, 1000, 0.09, 0.02), (840, 1150, 0.13, 0.0)], gain=0.30, words="a pleased trill"),
    "sad": dict(notes=[(560, 380, 0.55, 0.0)], gain=0.24, words="a soft falling note"),
    "curious": dict(notes=[(460, 540, 0.14, 0.03), (560, 800, 0.20, 0.0)], gain=0.28, words="a curious rising chirp"),
    "uhoh": dict(notes=[(640, 620, 0.13, 0.07), (440, 400, 0.20, 0.0)], gain=0.30, words="an uh-oh, high then low"),
    "sleepy": dict(notes=[(500, 300, 0.85, 0.0)], gain=0.20, vibrato=3.0, words="a long sleepy sigh"),
    "thanks": dict(notes=[(700, 880, 0.12, 0.04), (800, 680, 0.16, 0.0)], gain=0.28, words="a warm little up-and-down chirp"),
}


SOUNDS.update(SOUNDS16)  # generation 16's (quark/sounds.py)


def _sound_key(kind: str) -> str:
    return kind.strip("?").replace("~", "_v") + ("_q" if "?" in kind else "")


def sound_seconds(kind: str) -> float:
    spec = SOUNDS.get(base(kind), SOUNDS["mm"])
    return float(sum(n[2] + n[3] for n in spec["notes"])) * shade(kind)[1]


def synth_sound(kind: str) -> np.ndarray:
    """The sound as samples in -1..1: each glide a sine with two soft overtones, a quick attack and a decaying tail."""
    spec = SOUNDS.get(base(kind), SOUNDS["mm"])
    pitch, length = shade(kind)
    breath, trill = spec.get("breath", 0.0), spec.get("trill", 0.0)
    air = np.random.default_rng(len(kind) + 7)  # (the same air every time: a sound is made once and kept)
    parts = []
    for f0, f1, dur, gap in spec["notes"]:
        f0, f1, dur, gap = f0 * pitch, f1 * pitch, dur * length, gap * length
        t = np.arange(int(RATE * dur)) / RATE
        f = f0 + (f1 - f0) * (t / dur) ** 1.5
        if spec.get("vibrato"):
            f = f * (1.0 + 0.012 * np.sin(2 * math.pi * spec["vibrato"] * t))
        phase = 2 * math.pi * np.cumsum(f) / RATE
        tone = np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase)
        if breath:  # air: noise with the hiss taken off, louder low than high
            noise = np.convolve(air.standard_normal(len(t)), np.ones(9) / 9.0, mode="same") * 3.0
            tone = (1.0 - breath) * tone + breath * noise
        if trill:  # a rattle: the sound is chopped, softly, this many times a second
            tone = tone * (0.35 + 0.65 * (0.5 + 0.5 * np.sin(2 * math.pi * trill * t)) ** 2)
        env = np.minimum(t / 0.025, 1.0) * np.exp((-1.2 if trill else -3.0) * t / dur) * np.minimum((dur - t) / 0.035, 1.0)
        parts.append(spec["gain"] * tone * env)
        parts.append(np.zeros(int(RATE * gap)))
    return np.concatenate(parts)
