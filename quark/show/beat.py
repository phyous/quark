"""Hearing the beat of a song: when the next beats will sound, how fast it is, and whether the duck may believe it. Generation 21, step 4 of the show. Numpy only; nothing here knows of the robot.

    b = Beat(rate=16000)
    b.hear(samples)              # what ONE microphone brought, -1 to 1, in pieces of any length; call it every 20 to 50 ms
    b.hear(samples, moving=1.0)  # while the body moves: nothing of it is believed, tempo and beat are kept from memory (0 to 1: how little it is believed)
    b.has                        # True: it has the beat. Dance only then
    b.sure                       # 0 to 1: how likely the next beat announced lies within 50 ms of a real one
    b.tempo                      # beats a minute, or None
    b.now                        # s of sound heard so far: the clock of everything below
    for t in b.due(0.15): ...    # call it after every hear(): each beat once, at least 0.15 s before it SOUNDS at the microphone; nothing while it has not got the beat
    b.beats(4)                   # the next four beats as it sees them now (they still move by some ms)
    b.stopped                    # there was music and now it is quiet (within some 0.6 s; not while the servos are loud)
    b.forget()                   # another song, or the duck was carried to another room

How it works. Everything looks back, never ahead, and nothing is needed but sums, one FFT of 512 a hundredth of a second and a table of numbers (beat_table.json), so that it can be written again for the browser.
 1. Ear. A hundred times a second the loudness of 22 bands, against each band's own last seconds. From it eight numbers: in four groups, low to high, how much has just begun to sound (a rise that a neighbouring band
    had before does not count: that is a voice sliding), and how loud it is.
 2. Drums. For each of 130 tempi from 64 to 168 a drum of 64 slots that turns once in two beats. The eight numbers go into the slot under the needle; old marks fade within some 5 s. Under the right tempo the marks
    pile up in the same slots, under every other they smear.
 3. Table. Four times a second every drum, at every turn, is held against a few kinds of two beats of music (learnt from 504 pieces made for it and 151 songs under CC0). That gives a likelihood for
    every tempo and phase.
 4. Follow. The beat it follows is dragged to the best place nearby; another tempo or phase takes over only if it has been likelier for a while. How much of the likelihood lies where it follows is what it is sure of.
Tempi beyond 64 to 168 are heard at half or twice their speed.

What to expect (2026-12-22, work/gen21/show/beat, simulated room, pieces never heard before, beats from 8 s on, announced 0.15 s ahead, within 50 ms; chance 0.16 to 0.21):
    servos still 0.95 of made pieces, 0.68 of real recordings; servos 5 dB below the music 0.75 and 0.65. Of real recordings by other people than the one learnt from, only 0.66 and 0.49 (eight pieces).
    Its commonest mistake with songs is to be steadily half a beat off. When ``sure`` is over 0.8 it is right 98 times in 100 on the made pieces, but only 85 to 87 on songs by
    other people (a second person's count on 60 songs and 19 recordings): one song in seven it dances to wrongly and does not know it.
How to dance with it: listen standing still for 8 s; dance 8 s with moving=1 all the while; stand still and listen for 2.5 s; dance on. Do not switch ``moving`` with every bob: then it misses just the beats and slips by
    half a beat. While the servos are loud it cannot tell that the music has stopped, and it may take servos or speech for music: only the pauses tell.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

FPS = 100  # frames a second
LOW, HIGH, STEP = 64.0, 168.0, 0.0075  # tempi: from, to, relative step
SLOTS, HALF = 64, 32  # slots of a drum: two beats; one beat
EDGES = (50, 110, 170, 230, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700, 4400, 5300, 6400, 7700)  # Hz
GROUPS = ((0, 3), (3, 9), (9, 16), (16, 22))  # which bands belong together
FADE = 5.0  # s: how long marks last
DEAF_FADE = 0.5  # how quickly they fade while nothing is believed, against that
SLOW = 3.0  # s: over which loudness and liveliness are levelled
FLOOR = 0.4  # of a band's usual loudness: what is quieter counts as silence
LAG = 3  # frames: a rise is measured against so long ago
EVERY = 25  # frames between two judgements
DROP, HOLD, BACK = 12.0, 0.15, 7.0  # dB, s, dB: so far under the loudness of the last seconds, for so long, and the music has stopped; so near to it again, and it is back
GONE = 8.0  # s of that until it is forgotten


class Ear:
    def __init__(self, rate: int = 16000):
        self.rate, self.hop = rate, rate // FPS
        n = 1
        while n < 0.028 * rate:
            n *= 2
        self.n, self.window = n, np.hanning(n + 1)[:n].astype(np.float32)
        f = np.fft.rfftfreq(n, 1.0 / rate)
        nb = len(EDGES) - 1
        self.band = np.zeros((nb, len(f)), np.float32)
        for i, (a, b) in enumerate(zip(EDGES, EDGES[1:])):
            m = (f >= a) & (f < b)
            if not m.any():
                m = np.abs(f - (a + b) / 2) == np.abs(f - (a + b) / 2).min()
            self.band[i, m] = 1.0 / m.sum()
        self.gather = np.zeros((nb, len(GROUPS)), np.float32)
        for g, (i, j) in enumerate(GROUPS):
            self.gather[i:j, g] = 1.0 / (j - i)
        self.delay = n / 2 / rate  # s: the middle of a frame lies this long before its end
        self.start()

    def start(self) -> None:
        nb, c = len(EDGES) - 1, 2 * len(GROUPS)
        self.buf, self.rest = np.zeros(self.n, np.float32), np.zeros(0, np.float32)
        self.k = 0
        self.level = np.zeros(nb)
        self.past = [np.zeros(nb)] * LAG
        self.mean, self.var = np.zeros(c), np.ones(c)
        self.power, self.loud, self.usual = None, 0.0, 0.0  # over a sixth of a second; the same in dB; over some seconds, while there is music
        self.low = 0  # frames since it became quiet
        self.stopped = False
        self.deaf = False  # while the body makes noise: stay tuned as it was

    def frames(self, x):
        """Eight numbers for every whole hundredth of a second heard."""
        x = np.concatenate([self.rest, np.asarray(x, np.float32)])
        n = len(x) // self.hop
        self.rest = x[n * self.hop :]
        for i in range(n):
            self.buf[: -self.hop] = self.buf[self.hop :].copy()
            self.buf[-self.hop :] = x[i * self.hop : (i + 1) * self.hop]
            s = np.fft.rfft(self.buf * self.window)
            yield self.eight(self.band @ (s.real**2 + s.imag**2) + 1e-9)

    def _silence(self, e: np.ndarray) -> None:
        """Has the music stopped? Only a clear drop counts: with the duck's own servos going it is not to be heard."""
        x = float(e[1:].sum())  # (without the lowest band: doors and steps)
        if self.power is None:
            self.power, self.usual = x, 10.0 * math.log10(x + 1e-12)
        self.power += 0.06 * (x - self.power)  # power, not dB: between two beats of a drum it is quiet too
        self.loud = 10.0 * math.log10(self.power + 1e-12)
        if self.stopped:
            self.low += 1
            if self.loud > self.usual - BACK:
                self.stopped, self.low = False, 0
            elif self.low > GONE * FPS:
                self.usual = self.loud  # whatever comes now is new
        else:
            self.low = self.low + 1 if self.loud < self.usual - DROP else 0
            if not self.low:
                self.usual += 0.004 * (self.loud - self.usual)
            self.stopped = self.low > HOLD * FPS

    def eight(self, e: np.ndarray) -> np.ndarray:
        self.k += 1
        if not self.deaf:
            self._silence(e)
            if self.stopped and self.k > 5:  # the ear stays as it was tuned to the music
                return np.zeros(2 * len(GROUPS))
        a = 0.0 if self.deaf and self.k > SLOW * FPS else max(1.0 / self.k, 1.0 / (SLOW * FPS))
        self.level += a * (e - self.level)
        v = np.log(FLOOR + e / (self.level + 1e-9))
        p = self.past.pop(0)
        q = p.copy()  # the loudest of a band and its two neighbours, LAG frames ago
        q[1:] = np.maximum(q[1:], p[:-1])
        q[:-1] = np.maximum(q[:-1], p[1:])
        self.past.append(v)
        o = np.concatenate([np.maximum(v - q, 0.0) @ self.gather, v @ self.gather])
        if self.k < 5:
            return np.zeros(len(o))
        self.mean += a * (o - self.mean)
        self.var += a * ((o - self.mean) ** 2 - self.var)
        return np.clip((o - self.mean) / np.sqrt(self.var + 1e-6), -1.0, 5.0)


class Drums:
    def __init__(self):
        n = int(math.ceil(math.log(HIGH / LOW) / STEP)) + 1
        self.tempo = LOW * np.exp(np.arange(n) * STEP)
        self.turn = self.tempo / 60.0 / 2.0 / FPS * SLOTS  # slots a frame
        self.row = np.arange(n)
        self.fade = math.exp(-1.0 / (FADE * FPS))
        self.start()

    def start(self) -> None:
        n = len(self.tempo)
        self.at = np.zeros(n)  # where the needle is, in slots
        self.marks = np.zeros((n, 2 * len(GROUPS), SLOTS), np.float32)
        self.weight = 0.0  # the sum of the squared weights: how much has been gathered

    def add(self, o: np.ndarray, w: float = 1.0) -> None:
        """One frame on. w: how far it is believed; at 0 the drums only turn."""
        self.at += self.turn
        self.at[self.at >= SLOTS] -= SLOTS
        if w <= 0.0:  # old marks fade all the same, more slowly: over a long pause even a tempo a little wrong would smear them
            self.marks *= np.float32(self.fade**DEAF_FADE)
            self.weight *= self.fade ** (2 * DEAF_FADE)
            return
        fade = self.fade**w
        self.marks *= np.float32(fade)
        self.weight = self.weight * fade * fade + w * w
        i = self.at.astype(np.int64)
        f = (self.at - i)[:, None]
        v = (w * o)[None]
        self.marks[self.row, :, i] += (v * (1.0 - f)).astype(np.float32)
        self.marks[self.row, :, (i + 1) % SLOTS] += (v * f).astype(np.float32)


class Table:
    """The kinds of two beats, kept as waves over the turn of a drum, and a small second layer that weighs them: how likely is a beat at each slot of each drum."""

    def __init__(self, spec: dict):
        t = np.array(spec["waves"], float)  # [kinds, eight, cosine and sine, waves]
        k, c, _, h = t.shape
        w = np.arange(1, h + 1)
        t = t / 8.0 / np.sinc(w / SLOTS) ** 2  # marks are spread over two slots: that dulls the quicker waves
        ang = 2 * np.pi * np.arange(SLOTS)[:, None] * w[None] / SLOTS
        shape = np.einsum("kcw,jw->kcj", t[:, :, 0], np.cos(ang)) + np.einsum("kcw,jw->kcj", t[:, :, 1], np.sin(ang))
        j = (np.arange(SLOTS)[None] - np.arange(SLOTS)[:, None]) % SLOTS  # [turn, slot]
        self.w = shape[:, :, j].transpose(0, 2, 1, 3).reshape(k * SLOTS, c * SLOTS).T.astype(np.float32)  # every kind at every turn
        self.prior = np.array(spec["prior"], np.float32)[:, None]  # [tempi, 1]
        self.a, self.b, self.o = (np.array(spec[n], np.float32) for n in ("a", "b", "o"))
        self.none = float(spec["none"])  # log likelihood that there is no beat
        self.kinds = k

    def judge(self, d: Drums) -> np.ndarray:
        """[tempi, slots]: log likelihood of a beat falling there."""
        n = len(d.tempo)
        y = (d.marks.reshape(n, -1) @ self.w).reshape(n, self.kinds, SLOTS) * np.float32(SLOTS**0.5 / max(d.weight, 1.0) ** 0.5)
        f = np.maximum(y, 0.0)
        off = np.roll(f, HALF // 2, 2)  # the same kind half a beat off
        top = np.broadcast_to(f.max(2, keepdims=True), f.shape)  # and at its best place at this tempo
        z = np.concatenate([f, off, top], 1).transpose(0, 2, 1).reshape(n * SLOTS, -1)
        h = np.maximum(z @ self.a.T + self.b, 0.0) @ self.o
        return h.reshape(n, SLOTS) + y[:, 0] + self.prior  # (the first kind also counts by itself)


class Follow:
    """From four judgements a second to one beat that is kept, dragged along, given up, and owned up to."""

    OLD = 0.15  # how much what was likely over the last seconds counts beside what is likely now
    OLDER = 6.0  # s: over how long that is
    NEAR_T, NEAR_P = 0.035, 0.05  # what counts as the same beat: tempo within 3.5%, phase within 50 ms
    DRAG_P, DRAG_T = 0.5, 0.3  # how far phase and tempo go towards the best place nearby at every judgement
    TAKE = 15.0  # another beat must gather this much (in natural logs, times judgements) to take over; twice as much from one it has
    QUICK = 0.15  # how quickly certainty follows what is heard, at every judgement
    ON, OFF = 0.55, 0.35  # sure enough to say "I have it"; so unsure that it is lost
    FIRST = 4.0  # s of listening before it says so for the first time
    A, B = 0.74, 0.59  # from the likelihood gathered to how often it was right: measured on music held back from the learning (calib.py)
    ENOUGH, TRIM = 1.5, 0.8  # s of listening after a dance until the tempo is set right by it, and how far
    LOSE = 25.0  # s of moving until the memory is worth a third

    def __init__(self, spec: dict | None = None):
        for k, v in (spec or {}).items():
            setattr(self, k, v)
        self.start()

    def start(self) -> None:
        self.past = None  # likelihoods of the last seconds
        self.t0 = None  # s: when one of its beats sounded
        self.period = 0.5
        self.against = 0.0
        self.raw, self.sure, self.has, self.n = 0.0, 0.0, False, 0
        self.listened, self.anchor = 0.0, None  # s of listening since it last moved; a beat from before it moved
        self.moved = False

    def _mass(self, p: np.ndarray, d: Drums, now: float, t0: float, period: float) -> tuple:
        """How much of the likelihood lies about this beat; and where in there: seconds later, relative tempo."""
        rows = np.flatnonzero(np.abs(np.log(d.tempo * period / 60.0)) < self.NEAR_T)
        if not len(rows):
            return 0.0, 0.0, 0.0
        per = 60.0 / d.tempo[rows]
        last = now - ((now - t0) % period)  # its last beat
        slot = (d.at[rows] - (now - last) / per * HALF) % HALF
        off = (np.arange(HALF)[None] - slot[:, None] + HALF / 2) % HALF - HALF / 2  # slots after that beat
        s = off / HALF * per[:, None]
        m = np.where(np.abs(s) < self.NEAR_P, p[rows], 0.0)
        w = float(m.sum())
        if w < 1e-9:
            return 0.0, 0.0, 0.0
        return w, float((m * s).sum() / w), float((m.sum(1) * np.log(d.tempo[rows] * period / 60.0)).sum() / w)

    def step(self, s: np.ndarray, d: Drums, now: float, none: float = -99.0) -> None:
        """s: Table.judge, none: Table.none. now: the sound's time at the needle."""
        dt = EVERY / FPS
        self.n += 1
        if self.past is None:
            self.past = np.zeros_like(s)
        none -= float(s.max())
        s = s - s.max()
        a = max(dt / self.OLDER, 1.0 / (self.n + 1))
        b = s + self.OLD * self.past
        self.past += a * (s - self.past)
        p = np.exp(b - b.max())
        p /= p.sum() + math.exp(min(none, 50.0))
        p = p[:, :HALF] + p[:, HALF:]  # either of its two beats
        # the likeliest place, with its neighbours (in the same drum only: the needles of two drums are not at the same slot)
        q = p + np.roll(p, 1, 1) + np.roll(p, -1, 1)
        i, j = np.unravel_index(int(np.argmax(q)), q.shape)
        per = 60.0 / d.tempo[i]
        t = now - ((d.at[i] - j) % HALF) / HALF * per
        best, bs, bt = self._mass(p, d, now, t, per)
        if self.t0 is None:
            self.t0, self.period = t + bs, per * math.exp(-bt)
            self.raw = best
        mine, ms, mt = self._mass(p, d, now, self.t0, self.period)
        same = abs(math.log(per / self.period)) < self.NEAR_T and abs((t - self.t0 + self.period / 2) % self.period - self.period / 2) < self.NEAR_P
        if not same and best > mine:
            self.against += min(math.log((best + 1e-3) / (mine + 1e-3)), 3.0)
        else:
            self.against = max(0.0, self.against - 1.0)
        if self.against > self.TAKE * (2.0 if self.has else 1.0):
            self.t0, self.period, self.against = t + bs, per * math.exp(-bt), 0.0
            mine, self.raw, self.anchor = best, best * 0.5, None
        elif mine > 0.02:
            self.t0 += self.DRAG_P * ms
            self.period *= math.exp(-self.DRAG_T * mt * (min(1.0, self.listened / 6.0) if self.moved else 1.0))
        while self.t0 < now - self.period:
            self.t0 += self.period
        self.listened += dt
        if self.anchor is not None and self.listened >= self.ENOUGH:
            # it has moved in between: how many beats was that, and so how long is one? Nothing measures a tempo better than a long time between two beats
            n = round((self.t0 - self.anchor) / self.period)
            if n > 4 and mine > 0.1:
                self.period += self.TRIM * ((self.t0 - self.anchor) / n - self.period)
            self.anchor = None
        self.raw += self.QUICK * (mine - self.raw)
        x = min(max(self.raw, 1e-3), 1 - 1e-3)
        self.sure = 1.0 / (1.0 + math.exp(-(self.A + self.B * math.log(x / (1 - x)))))
        self.has = self.sure > (self.OFF if self.has else self.ON) and self.n * dt >= self.FIRST - 1.5  # (it does not judge before it has heard a second and a half)

    def coast(self, seconds: float) -> None:
        """Nothing was heard, or nothing that may be believed."""
        if self.t0 is not None and self.listened > 1.0:
            self.anchor, self.moved, self.listened = self.t0, True, 0.0
        self.sure *= math.exp(-seconds / self.LOSE)
        self.has = self.has and self.sure > self.OFF * 0.6


class Beat:
    def __init__(self, rate: int = 16000, spec: dict | None = None):
        spec = spec or json.loads(Path(__file__).with_name("beat_table.json").read_text())
        self.ear, self.drums, self.table, self.follow = Ear(rate), Drums(), Table(spec=spec), Follow(spec.get("follow"))
        self.forget()

    def forget(self) -> None:
        self.ear.start()
        self.drums.start()
        self.follow.start()
        self.k = 0  # frames heard
        self.heard = 0.0  # weight of what was heard since the last judgement
        self.given = -1e9  # the last beat handed out by due()

    def hear(self, x, moving: float = 0.0) -> None:
        self.ear.deaf = moving > 0.5
        for o in self.ear.frames(x):
            self.frame(o, 1.0 - moving)

    def frame(self, o: np.ndarray, w: float = 1.0) -> None:
        self.k += 1
        if self.ear.stopped and not self.ear.deaf:  # the drums turn on in silence, so that it comes in right if the song goes on
            w = 0.0
            self.follow.sure, self.follow.has = 0.0, False
            if self.ear.low > GONE * FPS and self.follow.t0 is not None:
                self.drums.start()
                self.follow.start()
        self.drums.add(o, w)
        self.heard += w
        if self.k % EVERY == 0:
            if self.ear.stopped and not self.ear.deaf:
                pass
            elif self.heard > 0.2 * EVERY and self.drums.weight > (1.2 if not self.follow.moved else 0.3) * FPS:  # (from about a second and a half on)
                self.follow.step(self.table.judge(self.drums), self.drums, self.now - self.ear.delay, self.table.none)
            else:
                self.follow.coast(EVERY / FPS)
            self.heard = 0.0

    @property
    def now(self) -> float:
        return self.k / FPS

    @property
    def has(self) -> bool:
        return self.follow.has

    @property
    def stopped(self) -> bool:
        """There was music, and now it is quiet: for musical statues. Not to be had while the servos make noise."""
        return self.ear.stopped

    @property
    def sure(self) -> float:
        return self.follow.sure

    @property
    def tempo(self) -> float | None:
        return None if self.follow.t0 is None else 60.0 / self.follow.period

    def beats(self, n: int = 4, after: float | None = None) -> list[float]:
        """The next n beats, whether it is sure or not; empty before it has heard anything."""
        f = self.follow
        if f.t0 is None:
            return []
        i = math.floor(((self.now if after is None else after) - f.t0) / f.period) + 1
        return [f.t0 + (i + j) * f.period for j in range(n)]

    def due(self, lead: float = 0.15, step: float = 0.05) -> list[float]:
        """Beats to be prepared for now: each once, between lead and lead + step before it sounds (step: how often you call). Never two within 0.6 of a beat, however the estimate jumps."""
        if not self.has:
            return []
        out = [t for t in self.beats(1, self.now + lead) if t <= self.now + lead + step and t - self.given > 0.6 * self.follow.period]
        self.given = out[-1] if out else self.given
        return out


def main() -> None:
    """python -m quark.show.beat song.wav   what it makes of a recording (16 bit); without a file: a drum machine of its own, 104 a minute, and silence after it."""
    import sys
    import wave

    if len(sys.argv) > 1:
        with wave.open(sys.argv[1]) as w:
            rate = w.getframerate()
            x = np.frombuffer(w.readframes(10**9), np.int16).reshape(-1, w.getnchannels()).mean(1) / 32768.0
    else:
        rate, r = 16000, np.random.default_rng(46000)
        x = 0.001 * r.standard_normal(20 * rate)
        for i in range(int(14 * 104 / 60 * 2)):  # a low thump on the beat, a hiss on beat and half beat
            j, n = int((0.3 + i * 30 / 104) * rate), rate // 10
            e = np.exp(-np.arange(n) / (0.02 * rate))
            x[j : j + n] += 0.1 * r.standard_normal(n) * e + (0.5 * np.sin(2 * np.pi * 70 * np.arange(n) / rate) * e if i % 2 == 0 else 0.0)
    b, had, step = Beat(rate), None, rate // 20
    for i in range(0, len(x) - step + 1, step):
        b.hear(x[i : i + step])
        for t in b.due():
            print(f"  {b.now:6.2f} s: a beat will sound at {t:.3f}   {b.tempo:.1f} a minute, sure {b.sure:.2f}")
        if (b.has, b.stopped) != had:
            had = (b.has, b.stopped)
            print(f"{b.now:8.2f} s: {'it has the beat' if b.has else 'the music has stopped' if b.stopped else 'it has not got the beat'}")


if __name__ == "__main__":
    main()
