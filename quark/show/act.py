"""The ten seconds: the four parts of the show in one go, on one body.

    It stands at ease. A tune begins (its own, quark/show/tune.py). It cocks its head and listens for two seconds. Then it has the beat: it bobs, its rump wags, its eyes stay on you.
    Somebody pushes it from the side. It lets go of the beat, catches itself, looks down at the hand and up at whose it is, and picks up the beat again, in time. It ends in a small bow.

    score = Score(107.0, first=t0 + 0.2)              # when the tune's first beat SOUNDS, on the clock that ``step`` is told by: the loudspeaker's own delay is in there (``Score`` says how)
    act = Act(score, person=(1.15, 0.6, 0.45))        # where your eyes are, m from where it stands: ahead, to its left, up
    act.join(duck)                                    # robot/body.py's Duck, or quark/body.py's Body
    every 20 ms:  duck.ask(act.step(t)); duck.tick()       (body.step(act.step(t)))
                  act.sound                           # in one step: the name of a sound (quark/sounds.py) that it makes about a push. The tune goes on, quieter for a moment (``HUSH``)
    if act.done(t): act.leave()

To a visitor's song: ``ToYourSong(Heard(ears, began))``, further down. Its ears are right less often than its tune is: quark/show/beat.py says how often.

ONE ORDER ON THE BODY, and it is made here and nowhere else (``join``; tests/test_show.py holds on to it). In the place of standing at ease (quark/rest.py) stands ONE player of poses, quark/show/pose.py's:
it listens, bobs, wags and bows with the same solver and the same guards. (quark/show/dance.py brings a player of its own, ``Planted``: the two are never on a body together.) Over it, last, lies
quark/show/push.py: it feels, and while it catches itself nobody but the walking legs has the legs. The command goes the same way: what the act asks, then the player's head, then the look at who did it.

When it is pushed two things may notice. The player knows what it has ordered: a hard shove it feels at once (80 ms) and gives the legs back. The table in push.py knows what bobbing feels like, and that this
is something else, and where from (180 ms): then the legs go back as well, and it looks round.

The beat runs on whatever happens to the duck. Nothing here steps, walks or circles, and nothing here is trained but the table that feels a push.

What it dances (``Groove``) was danced by people: motion capture, laid on the beat (people.json says whose, and what has to be said about it).

What came of it (2026-12-23, 96 robots as built and zeroed on the stand, seeds 47000 to 47095, legs v10, two packs, on the robot's own program over the emulated wires, 107 beats a minute; simulated, no real duck):
    went over 0 of 288 acts; untouched, lowest within 50 ms of the beat on 2394 of 2400 beats; looked round at nobody once; servo temperature if it did nothing else for ever 44 C in the middle robot, 52 in the worst
    a hand from the side, 0.3 to 0.45 m/s: 57 of 96 looked round at the right side, a quick poke (7 N and more, on the mean) 33 of 34, a slow lean of under 5 N 3 of 26. In time again after 5.6 beats in the middle
    air between trunk and thighs 7.0 mm at the least (12 robots): not for small fingers. Beside a small child that it has seen its rump keeps still: quark/show/whole.py
    (with its weight 3 mm further back, 11 mm and not 8.5 behind the middle, one robot in 24 tipped over its heels when it was pushed and took up the twist again)"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .pose import AXES, Poses
from .push import Push

HERE = Path(__file__).resolve().parent
BARS = (0, 1, 2, 3, 6, 7, 9, 12, 13)  # of the tune: one to listen, seven to bob, one to bow (56 beats are too many for an act)
FORM = dict(listen=(0, 4), groove=(4, 32), bow=(32, 36))  # from beat, to beat
BEATS = 36

ENOUGH = 5.0  # evidence for a push while a piece runs (push.py); the table's own is 7. On 96 robots in this dance: a hand from the side found 57 times, looked round at nobody once in 96 acts
HUSH = (9.0, 0.7)  # dB, s: the tune goes down so much for so long while it says its "hmph": else nobody hears that
HEAD = 2.3  # rad/s: no faster is a head joint asked to go while it dances (its servo runs over by a tenth)
QUICK = 107.0  # beats a minute: above that it dances a little smaller, so that no leg servo has to go faster than 4.6 rad/s (``Plain``: 4)
UP = dict(bob=0.095, wag=0.093)  # s from an order until the trunk is there, over the servos' bus


class Score:
    """The beat is known, because it plays the tune itself. ``first``: when the tune's first beat SOUNDS: the time at which the sound was handed to the sound card, and TUNE.HEAD, and what the card and the
    loudspeaker add. That last one nobody knows beforehand, and 40 ms of it, forgotten, are most of the 50 that still look in time: ``sounds_late`` finds it with the duck's own microphone."""

    def __init__(self, bpm: float, first: float):
        self.bpm, self.first = float(bpm), float(first)

    def beat(self, t: float) -> float:
        return (t - self.first) * self.bpm / 60.0


class Heard:
    """The beat of somebody's song, as quark/show/beat.py hears it. It is taken from the ears only while the duck stands still (``take``), and from then on it is kept from memory: so tempo and beat are
    set anew in every pause, and nothing jumps while it moves. ``began``: when the ears heard their first sample, on the clock of ``step``.

    The ears tell tempi from 64 to 168. Up to ``FAST`` it bobs on every beat; to quicker songs on every second one, that is 65 to 84 times a minute (the knees could not do more than 130)."""

    FAST = 130.0

    def __init__(self, ears, began: float):
        self.ears, self.began, self.bpm, self.first, self.half = ears, float(began), None, float(began), False

    def hear(self, samples, moving: float) -> None:
        self.ears.hear(samples, moving)

    def take(self) -> bool:
        """The beat as the ears have it now. False: they have none, and it stays as it was."""
        e = self.ears
        if not e.has:
            return False
        next_, per, was = e.beats(1)[0] + self.began, 60.0 / e.tempo, self.bpm
        self.half = e.tempo > (self.FAST if not self.half else 0.95 * self.FAST)
        n = self.beat(next_) if was else 0.0
        if self.half and was:  # of its two beats the one that it has been bobbing on
            m = self.beat(next_ + per)
            next_, n = (next_ + per, m) if abs(m - round(m)) < abs(n - round(n)) else (next_, n)
        self.bpm = e.tempo / (2.0 if self.half else 1.0)
        self.first = next_ - round(n) * 60.0 / self.bpm
        return True

    def beat(self, t: float) -> float:
        return (t - self.first) * (self.bpm or 60.0) / 60.0


def sounds_late(sent, heard, rate: int, most: float = 0.5) -> float:
    """By how many seconds what was handed to the sound card (``sent``: a second of the tune will do) reaches the duck's own microphone late. ``heard``: what that recorded, from the moment of handing it over, ``most``
    longer than ``sent``. Two feet of air are 2 ms: that is in it, and right so."""
    n = 1 << int(math.ceil(math.log2(len(heard) + len(sent))))
    f = np.fft.rfftfreq(n, 1.0 / rate)
    S = np.fft.rfft(sent, n) * ((f > 150) & (f < 4000))
    X = np.fft.rfft(heard, n) * np.conj(S)
    x = np.abs(np.fft.irfft(X / np.maximum(np.abs(X), 1e-3 * np.abs(X).max()) ** 0.7, n)[: int(most * rate)])
    return float(np.argmax(x)) / rate


def smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


class Plain:
    """The dance as it was until 2026-12-23: bobbing and wagging, lowest on every beat, farthest to one side on one and to the other on the next, by the beat and not by its own clock. Everything turns round at
    the same instant, and every two bars are alike: on the beat, and like a machine (``Groove`` is what it dances now)."""

    # (loose: at 1.0, what is right for one piece, 15 robots in 48 took their own bobbing for a shove, some at every second beat: odd 1.0 to 1.3. A jump of 0.3 m/s is 3 and more; a hand's push is felt by push.py)
    name, seconds, loose, begin, end = "groove", math.inf, 1.7, 0.6, 0.6
    BOB, WAG, SIDE = 13.0, 13.0, 6.0  # mm, degrees, mm. (At 15 degrees the gap between thighs and trunk went down to 4.7 mm, at 13 to 6.3: the head does the rest)
    LOW, LEAN, NECK = -8.0, 11.0, -4.0  # mm under the easy stand, degrees nose down (the rump comes up), and the neck a little out
    AHEAD = -8.0  # mm: its weight a little back: at 0 the lowest point of a bob rocked one robot in twelve onto its toes by 4 degrees and more
    NOD, TILT = 12.0, 13.0  # degrees: the beak dips with every beat, and the head leans from one side to the other against the rump
    # Where it turns round: (beat, how far), and after how many beats that begins again. DOWNS in BOBs under its middle: deep on the first and third beat of a bar, a small dip on the others. People see a
    # dance by its big slow movement and hear the beat in the small ones. SWAYS: 1 its left, -1 its right, a side for every beat; at the end of a bar it stays where it is for one, so that the deep ones
    # fall on its left in one bar and on its right in the next (a reader who saw them always on the same side found it lopsided). Beside the dance before it (13 mm to either side on every beat), 96 robots:
    # its trunk goes 37 mm instead of 24, nobody went over with either, on the beat 99% with both, its hottest servo as warm. It feels a hand of under 5 N less often (4 of 26, not 10), a quick poke as well.
    DOWNS, ROUND = ((0.0, 1.7), (0.65, -1.2), (1.0, -0.2), (1.35, -1.2)), 2.0
    SWAYS, TURN = tuple((float(k), side) for k, side in enumerate((1, -1, 1, -1, -1, 1, -1, 1))), 8.0

    def __init__(self, act, since: float, wag_from: float):
        self.act, self.since, self.wag_from = act, since, wag_from  # (beats: from when it bobs, from when it wags as well)

    def at(self, _t: float) -> np.ndarray:
        a = self.act
        beat = lambda late: a.beats.beat(a.t + late)
        b, w, small = beat(a.late["bob"]), beat(a.late["wag"]), min(1.0, QUICK / a.beats.bpm)
        bob, wag = smooth((b - self.since) / 2.0), smooth((w - self.wag_from) / 2.0)
        out = dict.fromkeys(AXES, 0.0)
        nod, down, sway = math.cos(2 * math.pi * b), through(b, self.DOWNS, self.ROUND), through(w, self.SWAYS, self.TURN)  # (nod: 1 on the beat)
        out.update(up=self.LOW * bob - self.BOB * small * bob * down, lean=self.LEAN * (0.4 * bob + 0.6 * wag), twist=self.WAG * wag * sway, side=self.SIDE * wag * sway,
                   ahead=self.AHEAD * bob, neck=self.NECK * bob, el=-self.NOD * bob * 0.5 * (1.0 + nod), tilt=self.TILT * wag * sway)
        return np.array([out[k] for k in AXES])


class Groove(Plain):
    """It dances as people did: people.npz holds PEOPLE's movements, taken from motion capture (see people.json for recordings and terms), laid on the beat and made as
    large as this body can. The pelvis is its trunk's height, side, weight ahead and half its twist; the chest its roll, its lean and the other half; the head its head. All of a phrase went through one warp
    of time, so that who leads and by how much is the dancer's: hips, then chest, then head. Every beat is a lowest point of the dancer's hips. ``y``: PER rows a beat, AXES across, round and round."""

    name, loose, begin, end = "groove", 1.7, 0.6, 0.6
    _d = np.load(HERE / "people.npz")
    Y, PER, ROUND = _d["y"].astype(np.float64), int(_d["per"]), float(_d["beats"])
    MID = Y.mean(axis=0)  # about which it dances: to a quicker tune everything goes less far from there
    # s from an order until it is there, by axis (work/gen21/fluid/human/tools/trace.py), so that what the dancer did together comes together
    LATE = dict(up=0.092, lean=0.112, side=0.092, roll=0.092, twist=0.087, neck=0.122, az=0.125, el=0.112, tilt=0.145, ahead=0.100)
    IN = 2.5  # beats until it is all there (at 1.5, one that had just been pushed and began again took its own start for the next hand)

    def at(self, _t: float) -> np.ndarray:
        a, late = self.act, dict(self.LATE)
        small = min(1.0, QUICK / a.beats.bpm) * self.BOB / Plain.BOB
        shift = {k: a.late[k] - UP[k] for k in UP}  # (whoever knows better how late this body is says so in the act)
        out = np.empty(len(AXES))
        n = len(self.Y)
        for k, x in enumerate(AXES):
            b = a.beats.beat(a.t + late[x] + shift["bob" if x in ("up", "lean", "ahead", "neck") else "wag"])
            u = ((b - FORM["groove"][0]) * self.PER) % n
            i = int(u)
            f, y = u - i, self.Y
            p0, p1, p2, p3 = y[i - 1, k], y[i, k], y[(i + 1) % n, k], y[(i + 2) % n, k]
            v = p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))  # (Catmull and Rom's curve: no corner at a row)
            out[k] = smooth((b - self.since) / self.IN) * (self.MID[k] + small * (v - self.MID[k]))
        aside = min(self.WAG / Plain.WAG, 1.0)  # (0 beside a small child: its rump keeps still)
        out[[2, 3, 4]] *= aside * (self.SIDE / Plain.SIDE if self.SIDE < Plain.SIDE else 1.0)
        return out

    @classmethod
    def seen(cls, k: float) -> float:
        """How deep the dancer goes on beat ``k`` of the tune, mm below the tops on either side of it; 0: nothing happens there."""
        n = len(cls.Y)
        i = int(round((k - FORM["groove"][0]) * cls.PER)) % n
        u = cls.Y[(np.arange(i - cls.PER, i + cls.PER + 1)) % n, 0]
        m = cls.PER
        j = m - 3 + int(np.argmin(u[m - 3 : m + 4]))
        return float(max(0.0, min(u[:j].max(), u[j:].max()) - u[j])) if 0 < j < 2 * m and u[j] <= u[m - 5 : m + 6].min() + 1e-6 else 0.0


def through(b: float, turns, period: float) -> float:
    """From one turning point to the next, at rest at each of them (two alike: it stays)."""
    x = b % period
    k = max(i for i, d in enumerate(turns) if d[0] <= x)
    (t0, a), (t1, z) = turns[k], turns[k + 1] if k + 1 < len(turns) else (period, turns[0][1])
    return a + (z - a) * 0.5 * (1.0 - math.cos(math.pi * (x - t0) / (t1 - t0)))


def listens(bpm: float) -> dict:
    """It cocks its head and does not move, then it has it. It lasts as long as the first four beats do."""
    s = 60.0 / bpm
    return dict(name="listens", begin=0.5, keys=[
        {"t": 0.0},
        {"t": 0.5, "up": -5, "lean": 9, "neck": -8, "look": [16, 2], "tilt": 22, "tell": "what is that?"},
        {"t": 3.0 * s, "tell": "and does not move at all"},
        {"t": 3.0 * s + 0.4, "up": 5, "lean": 0, "neck": 0, "look": [0, 0], "tilt": 0, "tell": "draws itself up: it has it"}])


def bows(bpm: float) -> dict:
    s = 60.0 / bpm
    return dict(name="bows", begin=0.45, end=0.8, keys=[
        {"t": 0.0, "up": 2, "lean": 0},
        {"t": 0.8 * s, "up": 6, "lean": -4, "look": [0, 3], "tell": "draws itself up"},
        {"t": 2.2 * s, "up": -20, "lean": 21, "ahead": -3, "neck": -10, "look": [0, -48], "tell": "down, and its eyes with it"},
        {"t": 3.2 * s, "tell": "stays"},
        {"t": 4.0 * s, "look": [0, -6], "neck": 6, "tell": "the eyes come up first"},
        {"t": 5.4 * s, "up": 0, "lean": 0, "ahead": 0, "neck": 0, "look": [0, 0]}])


class Act:
    def __init__(self, beats, person=(1.15, 0.6, 0.45), late: dict | None = None):
        self.beats, self.person, self.late = beats, np.asarray(person, dtype=float), dict(UP, **(late or {}))
        self.poses = self.push = self.to = None
        self.part, self.t, self.sound, self.home = "ease", 0.0, "", None
        self.log: list[tuple] = []  # (beat, what)

    # ---- what it is joined to

    def join(self, to) -> None:
        """The one order on the body: the player of poses in the place of standing at ease, the push over it, nothing else."""
        self.to, wired = to, hasattr(to, "walker")
        self.on = to.walker if wired else to  # what has ``rest``
        self.before = self.on.rest
        if wired:
            self.poses = Poses(self.on.home, self.on.scale, self.on.dt, to.shape)
            self.shape = to.shape
        else:
            self.poses = Poses.on(to, head_waits=int(to.env.lag[0]))
            self.shape = self.poses.shape
        self.poses.speed = min(self.poses.speed, HEAD)
        self.push = Push(self.shape, self.poses.dt)
        self.push.feels.over[2] = ENOUGH
        self.on.rest = self.push.over(self.poses)

    def leave(self) -> None:
        self.on.rest = self.before
        self.before.reset()

    # ---- the piece

    def done(self, t: float) -> bool:
        return self.part == "over" and not self.poses.phase and not self.push.now.busy

    def where(self) -> tuple[float, float, float]:
        """Where it is and which way it faces, by its own reckoning."""
        if hasattr(self.to, "walker"):
            f = self.to.feel
            return float(f.xy[0]), float(f.xy[1]), float(f.heading)
        s = self.to.state()
        return float(s.pos[0]), float(s.pos[1]), float(s.yaw)

    def you(self) -> tuple[float, float]:
        """Where your eyes are from its trunk: rad to its left, rad up."""
        x, y, h = self.where()
        if self.home is None:
            self.home = (x, y, h)
        x0, y0, h0 = self.home
        c, s = math.cos(h0), math.sin(h0)
        dx, dy = x0 + c * self.person[0] - s * self.person[1] - x, y0 + s * self.person[0] + c * self.person[1] - y
        return (math.atan2(dy, dx) - h + math.pi) % (2 * math.pi) - math.pi, math.atan2(self.person[2] - 0.34, math.hypot(dx, dy))

    def _gaze(self, az: float, el: float) -> np.ndarray:
        """Neck pitch, head pitch, head yaw, roll that look there from a level trunk (quark/body.py gaze_command)."""
        A, E, G = self.shape["gaze_az"], self.shape["gaze_el"], self.shape["gaze"]
        fi, fj = np.interp(az, A, np.arange(len(A))), np.interp(el, E, np.arange(len(E)))
        i, j = min(int(fi), len(A) - 2), min(int(fj), len(E) - 2)
        a, b = fi - i, fj - j
        return np.r_[(1 - a) * (1 - b) * G[i, j] + a * (1 - b) * G[i + 1, j] + (1 - a) * b * G[i, j + 1] + a * b * G[i + 1, j + 1], 0.0]

    def _play(self, piece, **kw) -> None:
        az, el = self.you()
        self.poses.play(piece, you=(math.degrees(az), math.degrees(el)), mirror=az < 0, **kw)
        self.log.append((round(self.beats.beat(self.t), 2), piece.name if hasattr(piece, "at") else piece["name"]))

    def step(self, t: float) -> np.ndarray:
        """The seven numbers to ask of the body in this step."""
        self.t = t
        b, p, push = self.beats.beat(t), self.poses, self.push
        az, el = self.you()
        walking = not hasattr(self.to, "walker") or self.to.state == "walk"
        self._turns(b, walking and not push.alone())
        head = self._gaze(min(max(az, -1.4), 1.4), el)
        if self.part == "ease" or (self.part == "listen" and p.phase == "wait"):  # nobody has its eyes yet: it looks at nothing in particular
            head = self._gaze(min(max(az - 0.5, -1.2), 1.2), -0.15)
        out = push.ask(p.command(np.r_[np.zeros(3), head]), walking)
        self.sound = push.now.sound
        if push.now.felt is not None:
            self.log.append((round(b, 2), f"pushed from {math.degrees(push.now.felt.frm):.0f}"))
        return out

    def _turns(self, b: float, free: bool) -> None:
        """What comes next. ``b``: the beat now; ``free``: the legs may be had."""
        p, lead = self.poses, self.late["bob"] * self.beats.bpm / 60.0
        if self.part == "ease" and b >= -0.45:
            self.part = "listen"
            self._play(listens(self.beats.bpm))
        elif self.part == "listen" and b >= FORM["groove"][0] - 0.6 - lead:
            self.part = "groove"
            self._play(Groove(self, FORM["groove"][0] - 1.0, FORM["groove"][0] + 3.0))
        elif self.part == "groove" and b >= FORM["bow"][0] - 0.2 - lead:
            self.part = "bow"
            self._play(bows(self.beats.bpm))
        elif self.part == "groove" and free and not p.phase:  # pushed, and on its feet again
            self._play(Groove(self, b, b + 1.0))
        elif self.part == "bow" and free and not p.phase:
            self.part = "over" if p.why == "done" or b > BEATS else "bow"


class ToYourSong(Act):
    """The same to a song in the room, that nobody has told it anything about. It listens until its ears have the beat (8 s at least), dances for 8 s from memory, freezes on a beat and listens again for 2.5 s, dances on.
    When the song is over, or it has lost it, it notices in the next pause, and bows. What it does not find within ``PATIENCE`` it does not dance to: ``why`` says so (then let it play its own tune, and say so).
    NOT FOR VISITORS YET (work/gen21/show/act/songs.py, simulated rooms, its own servos 3 dB louder than the music): bobs on a beat of the song 0.99 with its own tune out of a loudspeaker, 0.83 with 20 songs made for the
    trial, 0.56 with 19 real recordings (chance 0.2), and when it is wrong it does not know.

    act = ToYourSong(Heard(Beat(16000), began=t)); act.join(duck); every step: act.hear(samples of the last 20 ms); duck.ask(act.step(t)); duck.tick()"""

    FIRST, DANCE, PAUSE, PATIENCE = 8.0, 8.0, 2.5, 15.0  # s

    def __init__(self, beats: Heard, **kw):
        super().__init__(beats, **kw)
        self.since, self.why, self.took = None, "", []

    def hear(self, samples) -> None:
        self.beats.hear(samples, float(self.moving))

    @property
    def moving(self) -> bool:
        """Its own servos are to be heard."""
        still = self.part in ("ease", "listen", "freeze") and self.t - (self.since or -1e9) > 0.7
        return self.part != "over" and (not still or self.push.now.busy)

    def _to(self, part: str, piece=None, **kw) -> None:
        self.part, self.since = part, self.t
        if piece is not None:
            self._play(piece, **kw)

    def _takes(self) -> bool:
        ok = self.beats.take()
        if ok:
            self.took.append((round(self.t, 2), round(float(self.beats.bpm), 2), round(float(self.beats.ears.sure), 2)))
        return ok

    def _turns(self, b: float, free: bool) -> None:
        p, for_ = self.poses, self.t - (self.since or self.t)
        if self.part == "ease":
            self._to("listen", dict(name="listens", begin=0.5, keys=[{"t": 0.0}, {"t": 0.5, "up": -5, "lean": 9, "neck": -8, "look": [16, 2], "tilt": 22}]), stay=True)
        elif self.part == "listen":
            if self.t - self.beats.began >= self.FIRST and self._takes():
                b = self.beats.beat(self.t)
                self._to("groove", Groove(self, b, b + 3.0))
            elif for_ > self.PATIENCE:
                self.why = "it has not found the beat"
                self.part = "bow"
                p.stop()
        elif self.part == "groove":
            if for_ >= self.DANCE and (b + self.late["bob"] * self.beats.bpm / 60.0) % 1.0 < 0.1:  # on a beat: it freezes
                self._to("freeze", dict(name="freezes", begin=0.35, keys=[{"t": 0.0}, {"t": 0.3, "up": -8, "lean": 8, "neck": -8, "look": [8, 0], "tilt": 14 if round(b) % 2 else -14}]), stay=True)
            elif free and not p.phase:
                self._play(Groove(self, b, b + 1.0))
        elif self.part == "freeze" and for_ >= self.PAUSE and not self.push.now.busy:
            if self.beats.ears.stopped or not self._takes():
                self.why = "the music has stopped" if self.beats.ears.stopped else "it has lost the beat"
                self._to("bow", bows(100.0))
            else:
                b = self.beats.beat(self.t)
                self._to("groove", Groove(self, b, b + 1.0))
        elif self.part == "bow" and free and not p.phase:
            self.part = "over"


def asks(bpm: float, seconds: float = 6.0) -> dict:
    """What bobbing and wagging at this tempo asks of the servos, without physics: the fastest and most sudden leg joint and head joint, the furthest knee."""
    from robot.shape import Shape

    from .pose import LEGS, Stance, _easy

    shape = Shape()
    a = Act(Score(bpm, 0.0))
    p = a.poses = Poses(shape.home, 0.6, 0.02, shape)
    p.speed = min(p.speed, HEAD)
    a.shape, a.home = shape, (0.0, 0.0, 0.0)
    a.you = lambda: (math.atan2(a.person[1], a.person[0]), 0.1)
    s: Stance = p.stance
    s.solve(_easy(s.plant(shape.home)), 6)
    flat = shape.home.copy()
    flat[LEGS] = s.q
    p.home_pose, p.free, p.fade, p.give, p.done, p.rest_of, p.zero, p.gone = s.plant(flat), 0.0, 1.0, 0.0, False, np.zeros(10), np.zeros(2), []
    p.home_head, p.heads, p.head = np.zeros(4), [np.zeros(4)], np.zeros(4)
    a._play(Groove(a, 0.0, 2.0))
    p._start(p.level(p.home_pose), p.home_head)
    Q, off = [], []
    for k in range(int(seconds / 0.02)):
        a.t = 0.02 * k
        full = p._step()
        p.command(np.zeros(7))
        Q.append(np.r_[full[LEGS], p.head])
        off.append(max(s.off[1], s.off[0]))
    v = np.gradient(np.array(Q), 0.02, axis=0)
    c = np.gradient(v, 0.02, axis=0)
    q = np.degrees(np.array(Q)[:, [3, 8]])
    return dict(legs=float(np.abs(v[:, :10]).max()), sudden=float(np.abs(c[:, :10]).max()), head=float(np.abs(v[:, 10:]).max()), knees=(float(q.min()), float(q.max())), soles=float(max(off)))


def main() -> None:
    """python -m quark.show.act: what the bobbing asks of the servos (a leg's go 4.9 rad/s at 12 V without a load, the head is held to 2.5)."""
    for bpm in (64, 85, 107, 125, 130, 140):
        k = asks(bpm)
        print(f"{bpm} a minute: legs to {k['legs']:.1f} rad/s and {k['sudden']:.0f} rad/s2, head to {k['head']:.1f} rad/s, knees {k['knees'][0]:.0f} to {k['knees'][1]:.0f} degrees, soles off by {k['soles']:.1f} mm or degrees at most")


if __name__ == "__main__":
    main()
