"""Generation 16's wider repertoire of sounds without words, and how each is varied so that it is never quite the same twice.

Each is written like those in voice.py (glides: start Hz, end Hz, seconds, gap after), with two more parts a voice has:
``breath`` (how much of the sound is air rather than tone: a snort, a hush) and ``trill`` (a fast rattle: a purr).
A name with a suffix ("giggle~2") is the same sound a shade higher or lower and quicker or slower: ``base`` strips it.

Lower than the first set on purpose: Quark's voice is George now, and a small warm body should not whistle like a bird.
"""

from __future__ import annotations

SOUNDS16 = {
    # small replies
    "bye": dict(notes=[(620, 560, 0.16, 0.05), (520, 470, 0.16, 0.05), (430, 400, 0.30, 0.0)], gain=0.28, words="three soft notes going down, like a wave of the hand"),
    "giggle": dict(notes=[(560, 640, 0.07, 0.03), (600, 690, 0.07, 0.03), (570, 650, 0.07, 0.04), (520, 600, 0.09, 0.0)], gain=0.28, words="a small bubbling giggle"),
    "ooh": dict(notes=[(300, 470, 0.55, 0.0)], gain=0.28, vibrato=4.0, words="a long impressed ooh"),
    "coo": dict(notes=[(340, 380, 0.22, 0.04), (400, 330, 0.38, 0.0)], gain=0.24, vibrato=5.0, words="a low tender coo"),
    "purr": dict(notes=[(150, 165, 0.9, 0.0)], gain=0.26, trill=24.0, words="a low contented purr"),
    "sigh": dict(notes=[(420, 270, 0.65, 0.0)], gain=0.20, breath=0.45, words="a small patient sigh"),
    "snort": dict(notes=[(260, 200, 0.13, 0.0)], gain=0.30, breath=0.75, words="a dry little snort"),
    "hmph": dict(notes=[(330, 300, 0.10, 0.02), (300, 230, 0.20, 0.0)], gain=0.28, breath=0.25, words="a small offended hmph"),
    "gasp": dict(notes=[(380, 760, 0.16, 0.0)], gain=0.24, breath=0.55, words="a tiny gasp"),
    "puzzled": dict(notes=[(400, 470, 0.18, 0.02), (460, 410, 0.16, 0.02), (420, 560, 0.24, 0.0)], gain=0.26, words="a wobbling, puzzled note"),
    "tada": dict(notes=[(400, 400, 0.10, 0.03), (500, 500, 0.10, 0.03), (640, 660, 0.42, 0.0)], gain=0.30, vibrato=6.0, words="a three-note ta-da"),
    "drumroll": dict(notes=[(190, 190, 0.8, 0.0)], gain=0.30, trill=17.0, breath=0.3, words="a tiny drumroll"),
    "whistle": dict(notes=[(780, 830, 0.16, 0.05), (930, 880, 0.16, 0.05), (700, 760, 0.30, 0.0)], gain=0.18, words="a few notes of innocent whistling"),
    "wahwah": dict(notes=[(360, 330, 0.22, 0.05), (330, 300, 0.22, 0.05), (300, 210, 0.55, 0.0)], gain=0.26, vibrato=5.0, words="a small sinking wah-wah"),
    "beep": dict(notes=[(660, 660, 0.22, 0.0)], gain=0.24, words="one solemn beep"),
    "tune": dict(notes=[(330, 330, 0.24, 0.05), (415, 415, 0.24, 0.05), (370, 370, 0.24, 0.05), (330, 325, 0.45, 0.0)], gain=0.20, vibrato=5.0, words="hums three bars of something"),
    "psst": dict(notes=[(900, 820, 0.20, 0.0)], gain=0.22, breath=0.95, words="a quick psst"),
    "hush": dict(notes=[(500, 380, 0.60, 0.0)], gain=0.16, breath=0.9, words="a soft falling hush"),
    # what its reflexes draw on: a voice begins, a thought begins, a pause it took for the end of a sentence
    "oh2": dict(notes=[(420, 560, 0.15, 0.0)], gain=0.26, words="a soft rising note"),
    "oh3": dict(notes=[(470, 430, 0.10, 0.03), (450, 600, 0.12, 0.0)], gain=0.26, words="a quick little two-step chirp"),
    "oh4": dict(notes=[(360, 410, 0.18, 0.0)], gain=0.26, words="a low mm?"),
    "hum2": dict(notes=[(290, 270, 0.50, 0.0)], gain=0.18, vibrato=5.0, words="a low considering hum"),
    "hum3": dict(notes=[(310, 330, 0.20, 0.06), (320, 300, 0.28, 0.0)], gain=0.18, words="a small mm, mm"),
    "mm2": dict(notes=[(430, 390, 0.24, 0.0)], gain=0.24, words="a small mm"),
}
VARIANTS = {"": (1.0, 1.0), "1": (1.0, 1.0), "2": (1.07, 0.94), "3": (0.94, 1.08)}  # pitch and length of each


def base(kind: str) -> str:
    return kind.split("~", 1)[0]


def shade(kind: str) -> tuple[float, float]:
    return VARIANTS.get(kind.split("~", 1)[1] if "~" in kind else "", (1.0, 1.0))
