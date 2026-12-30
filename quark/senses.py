"""What Quark can know about the world: a vision module and a hearing module.

Both stand in for what would run on the robot (a detector and tracker on the head camera; a
microphone array with speech recognition) and are deliberately imperfect in the ways those are:

vision   only what is inside the head camera's field of view and range; distances are estimates;
         detections are sometimes missed; people are "someone child-sized", not names. In a house:
         furniture within three metres, toys on the floor only from within 1.5 m, small things lying
         about (a shoe) from within two; in dim light all of it from proportionally less far.
cliff    in a house, a downward distance sensor: whether the floor drops away within 0.35 m along
         the way it is going (the stairs going down).
hearing  the direction of a voice is known at once and from any side; the words arrive when the
         speaker has finished, and words are lost with distance and while the duck's own motors
         are busy (walking, or swinging its head).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from .world import World

FOV = math.radians(110.0)  # horizontal field of view of the head camera
VFOV = math.radians(75.0)
SEE_PERSON, SEE_FACE, SEE_BALL = 9.0, 5.0, 5.0  # metres
HEAD_HEIGHT_DEFAULT = 0.39
SOUNDS_LIKE_IT = {"quark", "quack", "clark", "cork", "kwark", "quirk", "quarks", "work"}  # what a recogniser writes for its name, at the beginning or the end of a line
STOP_WITH = {"stop", "it", "that", "now", "please", "there", "quark", "duck", "ducky", "right", "at", "once"}
# How often its small listener catches the word: in quiet; with its own gears going (5 dB below the voice); over a television (10 dB below); s from the end of the word to knowing it; and how
# many times an hour a television's other words are taken for it. Measured (work/gen20/errands_tools/stop, test2.py): a network of 0.4 million numbers, trained on Google Speech Commands v2
# (CC BY 4.0) and 17 hours of radio plays; 364 recordings of speakers it had never heard, 4.2 hours of other television; the word counts only when it is 4 dB louder than what went before.
# Over a television: 0.73, as the whole of the duck's own program caught it with other recordings (builder, 2026-12-22: 73% at 10 dB, 60% at 5 dB); the network by itself had 0.87 at 10 dB
STOPS = dict(quiet=0.93, motors=0.89, tv=0.73, late=0.25, false=0.2)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclasses.dataclass
class Seen:
    id: str  # tracker id: stable while the thing stays in view (and here, across views)
    kind: str  # "person" or "ball" or "obstacle"
    size: str  # for people: "small" (child-sized) or "tall"; else ""
    bearing: float  # rad, relative to the body's heading (left positive)
    elevation: float  # rad, of the face (people) or centre, from the head
    distance: float  # m, estimated
    facing_me: bool
    moving: bool
    speaking: bool = False  # their mouth is moving (seen from close enough to tell)
    solid: bool = True  # an obstacle that is in the way (False: a place, like the dock's spot)
    radius: float = 0.0  # m: how big it is across, halved (round obstacles and toys; 0: not known)
    face: bool = True  # their face is in the picture, and near enough to tell which way it looks (close to a grown-up on their feet it sees legs)
    sd: float = 0.0  # m: how far out the distance may be (0: not said; the real eyes say it, robot/mind/eyes.py)
    captured: float | None = None  # time of the camera frame, before recognition delay
    cropped: bool = False  # a person fills the picture vertically and runs off a side
    near_edge: bool = False  # possible close body at a picture edge, motion only
    fills: bool = False  # full-height person with an uncertain close range, for pivot braking


@dataclasses.dataclass
class Heard:
    t: float  # when the words became available (the end of the utterance)
    t0: float  # when the utterance started
    text: str  # as recognised (lost words are "...")
    clarity: float  # fraction of words that came through
    bearing: float  # where it came from, relative to the body
    speaker: str | None  # id of the seen thing in that direction, if any
    named: bool  # the duck's name was in it
    # The live listener supplies this separately from the visual attribution.
    # Empty means unrecognised. Text-only simulations supply no voice channel.
    voice_owner: str | None = None


@dataclasses.dataclass
class Percept:
    t: float
    seen: list[Seen]
    heard: list[Heard]  # utterances that finished since the last percept
    voice_bearing: float | None  # direction of a voice right now (None: quiet)
    voice_id: str | None
    self_speaking: bool
    speed: float  # own planar speed
    bumped: bool
    fell: bool
    edge_ahead: float | None = None  # m: what a cliff sensor reports: the floor drops away this far in front (None: no drop near)
    edge_behind: float | None = None  # the same from a second sensor facing backwards, for when it steps back
    stop: str = ""  # its own small listener for one word has heard "stop": "sure" (its name with it, or nobody strange has been talking), "maybe" (a television is on). Generation 20
    voice_placed: bool = True  # False: somebody speaks, and it does not know from where (``voice_bearing`` is then only where it looks already). The real duck's microphones give no direction
    sounds: tuple = ()  # sounds that are not speech, heard since the last percept (a doorbell): the world's events of type "sound"
    glimpses: tuple = ()  # people glimpsed but not in seen, only for braking
    occlusions: tuple = ()  # (bearing relative to body, capture time) for braking only
    perimeter: tuple = ()  # additional uncertain edge bearings, never for identification
    camera_view: tuple | None = None  # last processed exposure (time, lens yaw relative to trunk)
    close_bodies: tuple = ()  # full-height detections for turn braking only
    partial_bearings: tuple = ()  # (bearing, capture time) only, no identity or trusted range


def _stops(text: str) -> tuple[list, list, list]:
    """The words; which of them are a "stop" that ends what is said or stands alone; which have its name with them."""
    raw = text.split()
    words = [w.strip(",.!?;:").lower() for w in raw]
    return (words, [k for k, w in enumerate(words) if w == "stop" and (k == len(words) - 1 or raw[k][-1] in ",.!?;" or set(words[k + 1:]) <= STOP_WITH)],
            [k for k, w in enumerate(words) if w == "stop" and set(words[max(k - 1, 0) : k + 2]) & {"quark", "duck", "ducky"}])


def says_stop(text: str) -> bool:
    """A line that is a stop and hardly anything else ("Stop!", "Quark, stop it now", not "Go to the door and stop there")."""
    words, at, named = _stops(text)
    if "freeze" in words and set(words) <= {"freeze", "and", "now", "quark", "duck", "ducky", "..."}:
        return True  # (statues: the body has to stand before a brain has thought about it)
    return bool(at or named) and set(words) <= STOP_WITH | {"no", "oh", "hey", "okay", "ok", "..."}


class Senses:
    def __init__(self, seed: int = 0, miss: float = 0.04, distance_noise: float = 0.12, bearing_noise: float = 0.03,
                 doa_noise: float = 0.15):
        # settings: what the eyes and ears are. These stay as they are set from one scene to the next.
        self.miss, self.distance_noise, self.bearing_noise, self.doa_noise = miss, distance_noise, bearing_noise, doa_noise
        self.place_range: dict[str, float] = {}  # how far off a pond, bench, tree or lamp is noticed (default 3 m: only as an obstacle)
        self.fov, self.vfov = FOV, VFOV  # the camera's field of view (set from the real camera's datasheet in real_parts mode)
        self.no_direction = False  # True: the microphones say that someone spoke and what, not where from (the real board)
        self.camera_off = (1.0, 0.0)  # a badly calibrated camera: every distance to something loose times this, every bearing plus this (rad)
        self.onset_s = 0.0  # s: how long a voice has to have been going before it is noticed as one (voice activity detection; 0.15 on the real parts)
        self.ears = False  # True: it mishears as a real recogniser does (quark/ears.py)
        self.stops: dict | None = None  # the small listener on board for the one word "stop" (STOPS): None, it has none
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        """Start a new scene: forget what was seen and heard, keep the settings (field of view, microphones, ranges).
        (Until 2026-12-19 a scene began by building the senses afresh, which silently put the settings back to their
        defaults: the real camera's view and the directionless microphones never reached an examination.)"""
        self.rng = np.random.default_rng(seed)
        self._done: set[int] = set()  # utterances already delivered
        self._motion: dict[int, list[float]] = {}  # per utterance in progress: [time moving, time total]
        self._events = 0
        self._last_seen: dict[str, float] = {}
        self._seen_now: list = []
        self._turn_guess = None  # which way it is turning to look for a voice it cannot place (kept until that voice stops)
        self._stop_done: set[int] = set()
        self._ear_rng = np.random.default_rng(seed + 95_001)
        self.stop_t0 = self.stop_sure = None
        self._stop_rng, self._strange_t = np.random.default_rng(seed + 90_001), -1e9  # (its own dice); when somebody it does not know last talked for a while: a television, mostly
        self._voice: dict[int, tuple] = {}  # per utterance in progress: (direction in the world, whose, was the speaker seen speaking)

    def _doa(self, bearing: float) -> float:
        """Where a voice seems to come from. The real microphone board gives no direction at all (both of its channels
        carry the same processed signal), so with ``no_direction`` the best guess is: whoever it can see who is close
        and facing it; and if it can see nobody, behind it."""
        if not self.no_direction:
            return bearing + self.rng.normal(0, self.doa_noise)
        talking = [p for p in self._seen_now if p.kind == "person" and p.speaking]
        if talking:  # it can see who is speaking
            return min(talking, key=lambda p: p.distance).bearing
        # nobody it can see is speaking: the voice is from out of view, so it turns to look (which way round is a guess)
        if self._turn_guess is None:
            self._turn_guess = 2.6 if self.rng.random() < 0.5 else -2.6
        return self._turn_guess

    def _in_view(self, rel: np.ndarray, z: float, head_pos, head_dir) -> tuple[bool, float, float]:
        """Is a point at horizontal offset ``rel`` and height z inside the camera's view? Returns (yes, az, el) from the head."""
        az_head = math.atan2(head_dir[1], head_dir[0])
        el_head = math.asin(float(np.clip(head_dir[2], -1, 1)))
        dist = float(np.hypot(*rel))
        az = math.atan2(rel[1], rel[0])
        el = math.atan2(z - head_pos[2], max(dist, 1e-6))
        ok = abs(wrap(az - az_head)) < self.fov / 2 and abs(el - el_head) < self.vfov / 2
        return ok, az, el

    def perceive(self, world: World, body, head_speed: float = 0.0, walking: bool = False) -> Percept:
        """``body`` is a BodyState. ``walking`` (the legs are being asked to step) and ``head_speed`` (the
        head servos' commanded speed, rad/s) say how noisy the duck's own motors are."""
        rng, t = self.rng, world.t
        pos, yaw = body.pos[:2], body.yaw
        lit = float(getattr(world, "light", 1.0))  # in dim light everything is made out from proportionally less far
        house = getattr(world, "house", None)
        seen: list[Seen] = []
        for p in world.people:
            if p.gone or getattr(p, "unseen", False):
                continue
            rel = p.pos - body.head_pos[:2]
            dist = float(np.hypot(*rel))
            ok, az, el = self._in_view(rel, p.height, body.head_pos, body.head_dir)
            ok_body, _, _ = self._in_view(rel, p.height * 0.5, body.head_pos, body.head_dir)
            if getattr(p, "see", None) is not None and dist > p.see:  # they are hiding
                continue
            if dist > SEE_PERSON * lit or not (ok or ok_body) or rng.random() < self.miss:
                continue
            facing = p.looking_at_duck and dist < SEE_FACE * lit and ok
            seen.append(Seen(p.id, "person", "small" if p.height < 1.35 else "tall", wrap(az - yaw) + rng.normal(0, self.bearing_noise),
                             el, dist * (1 + rng.normal(0, self.distance_noise)), facing, p.moving,
                             speaking=bool(t < p.speaking_until and dist < 4.0 * lit and ok), face=bool(ok and dist < SEE_FACE * lit)))
        if world.ball is not None:
            b = world.ball
            rel = b.pos - body.head_pos[:2]
            dist = float(np.hypot(*rel))
            ok, az, el = self._in_view(rel, b.height, body.head_pos, body.head_dir)
            if dist < SEE_BALL * lit and ok and rng.random() > self.miss:
                seen.append(Seen("ball", "ball", "", wrap(az - yaw) + rng.normal(0, self.bearing_noise), el,
                                 dist * (1 + rng.normal(0, self.distance_noise)), False, float(np.hypot(*b.vel)) > 0.1))
        for k, o in enumerate(world.obstacles):
            if o.box:  # a rectangle (house furniture, walls): what is seen of it is its nearest point, or its middle
                rel = o.nearest(body.head_pos[:2]) - body.head_pos[:2]
                dist = float(np.hypot(*rel))
                ok, az, el = self._in_view(rel, 0.15, body.head_pos, body.head_dir)
                if not ok:
                    ok, _, _ = self._in_view(o.pos - body.head_pos[:2], 0.3, body.head_pos, body.head_dir)
                if dist < self.place_range.get(o.kind, 3.0) * lit and ok:
                    seen.append(Seen(f"{o.kind}{k}", "obstacle", o.kind, wrap(az - yaw), el, dist, False, False, solid=o.solid))
                continue
            rel = o.pos - body.head_pos[:2]
            dist = float(np.hypot(*rel)) - o.radius
            ok, az, el = self._in_view(rel, 0.3, body.head_pos, body.head_dir)
            if dist < self.place_range.get(o.kind, 3.0) * lit and ok:
                seen.append(Seen(f"{o.kind}{k}", "obstacle", o.kind, wrap(az - yaw), el, max(dist, 0.0), False, False, solid=o.solid, radius=float(o.radius)))
        if house is not None:  # toys on the floor: small, so only from close, and now and then overlooked
            from .house import TOY_SEE

            for k, toy in enumerate(house.toys):
                rel = toy.pos - body.head_pos[:2]
                dist = float(np.hypot(*rel))
                if dist > TOY_SEE * lit:
                    continue
                ok, az, el = self._in_view(rel, toy.lift + toy.height / 2, body.head_pos, body.head_dir)
                if ok and rng.random() > 2.5 * self.miss:
                    seen.append(Seen(f"toy{k}", "toy", toy.kind, wrap(az - yaw) + rng.normal(0, self.bearing_noise), el,
                                     dist * (1 + rng.normal(0, 0.5 * self.distance_noise)), False, False, solid=True, radius=toy.radius))
        for th in getattr(world, "things", ()):  # small things lying about (a shoe): from close by
            rel = th.pos - body.head_pos[:2]
            dist = float(np.hypot(*rel))
            ok, az, el = self._in_view(rel, 0.04, body.head_pos, body.head_dir)
            if dist < th.see * lit and ok and rng.random() > self.miss:
                seen.append(Seen(th.id, "thing", th.what, wrap(az - yaw) + rng.normal(0, self.bearing_noise), el,
                                 dist * (1 + rng.normal(0, self.distance_noise)), False, False, solid=False))
        for s in seen:
            self._last_seen[s.id] = t
            if self.camera_off != (1.0, 0.0) and s.kind != "obstacle":
                s.distance, s.bearing = s.distance * self.camera_off[0], wrap(s.bearing + self.camera_off[1])
        self._seen_now = seen
        if not any(u.speaker != "quark" and u.t0 <= t < u.t1 for u in world.utterances):
            self._turn_guess = None

        # hearing
        moving = walking or head_speed > 1.5
        heard: list[Heard] = []
        voice_bearing, voice_id, self_speaking, loudest = None, None, False, 1e9
        for i, u in enumerate(world.utterances):
            if u.speaker == "quark":
                self_speaking = self_speaking or (u.t0 <= t < u.t1)
                continue
            if i in self._done:
                continue
            rel = u.pos - pos
            dist = float(np.hypot(*rel))
            if u.t0 + self.onset_s <= t < u.t1:
                m = self._motion.setdefault(i, [0.0, 0.0])
                m[0] += 1.0 if moving else 0.0
                m[1] += 1.0
                if dist < 12.0:
                    # where it comes from is worked out while it is being said (afterwards nobody's mouth is moving) and kept;
                    # a speaker seen speaking beats an earlier guess
                    b = self._doa(wrap(math.atan2(rel[1], rel[0]) - yaw))
                    sure = (not self.no_direction) or any(x.kind == "person" and x.speaking for x in seen)
                    if sure or i not in self._voice or not self._voice[i][2]:
                        self._voice[i] = (wrap(b + yaw), self._whose(seen, b), sure)
                    if dist < loudest:
                        loudest = dist
                        voice_bearing, voice_id = b, self._voice[i][1] if self._voice[i][2] else self._whose(seen, b)
            elif t >= u.t1:
                self._done.add(i)
                if dist > 12.0:
                    continue
                m = self._motion.pop(i, [0.0, 1.0])
                busy = m[0] / max(m[1], 1.0)
                # chance of losing each word: a floor, distance beyond 2.5 m, own motor noise, talking over them
                p_loss = float(np.clip(0.02 + 0.10 * max(0.0, dist - 2.5) + 0.45 * busy, 0.0, 0.95))
                words = u.text.split()
                kept = [w if rng.random() > p_loss else "..." for w in words]
                text = " ".join(kept)
                while "... ..." in text:
                    text = text.replace("... ...", "...")
                clarity = sum(w != "..." for w in kept) / max(len(kept), 1)
                if self.ears:  # from generation 20 on: words taken for other words, and nothing to show which (quark/ears.py)
                    from .ears import hear

                    who = next((p for p in world.people if p.id == u.speaker), None)
                    others = [float(np.hypot(*(x.pos - pos))) for x in world.utterances if x is not u and x.speaker != "quark" and min(x.t1, u.t1) - max(x.t0, u.t0) > 0.3 * (u.t1 - u.t0)]
                    text, clarity = hear(u.text, self._ear_rng, who is not None and who.kind == "child", dist, busy, min(others) if others else None)
                    kept = text.split()
                v = self._voice.pop(i, None)
                if v is not None:  # placed while it was being said
                    bearing, whose = wrap(v[0] - yaw), v[1] or self._whose(seen, wrap(v[0] - yaw))
                else:
                    bearing = self._doa(wrap(math.atan2(rel[1], rel[0]) - yaw))
                    whose = self._whose(seen, bearing)
                named = any(w.strip(",.!?").lower() == "quark" for w in kept) or (self.ears and any(w.strip(",.!?").lower() in SOUNDS_LIKE_IT for w in kept[:2] + kept[-1:]))
                heard.append(Heard(t, u.t0, text, clarity, bearing, whose, named))
        stop = self._stop(world, pos, t, moving, self_speaking) if self.stops is not None else ""
        new_events = world.events[self._events:]
        self._events = len(world.events)
        edge = edge_back = None
        if house is not None:  # the cliff sensors (whether the robot has them is the decider's ``cliff`` setting)
            from .house import CLIFF_REACH

            edge, edge_back = house.edge_ahead(pos, yaw, CLIFF_REACH), house.edge_ahead(pos, yaw + math.pi, CLIFF_REACH)
        return Percept(t=t, stop=stop, seen=seen, heard=heard, voice_bearing=voice_bearing, voice_id=voice_id, self_speaking=self_speaking,
                       speed=body_speed(body), bumped=any(e["type"] == "bump" for e in new_events), fell=body.fell, edge_ahead=edge, edge_behind=edge_back,
                       sounds=tuple(e for e in new_events if e["type"] == "sound"))

    def _stop(self, world, pos, t: float, moving: bool, speaking: bool) -> str:
        """Does the word reach it now? A keyword spotter hears the sound of it as it is said, whoever says it, and knows nothing of what is meant: it takes a "stop" that
        ends what is said or stands alone, or that has its name with it. How often it does: STOPS, from an experiment."""
        from .family import NAMES

        for i, u in enumerate(world.utterances):
            if u.speaker == "quark" or i in self._stop_done:
                continue
            if u.speaker not in NAMES and t - u.t0 > 1.5 and t < u.t1 + 1.0:
                self._strange_t = t  # (a second and a half of a voice that is nobody's it knows)
            words, at, named = _stops(u.text)
            if not at and not named:
                continue
            k = (named or at)[0]
            when = u.t0 + (k + 1) / len(words) * max(u.t1 - u.t0 - 0.25, 0.3) + self.stops["late"]
            if t < when:
                continue
            self._stop_done.add(i)
            far = float(np.hypot(*(u.pos - pos)))
            if t > when + 0.5 or far > 7.0:
                continue
            strange = t - self._strange_t < 30.0
            p = self.stops["quiet"] - 0.03 * max(far - 2.5, 0.0) - (self.stops["quiet"] - self.stops["motors"]) * moving - (self.stops["quiet"] - self.stops["tv"]) * (strange and u.speaker in NAMES) - 0.15 * speaking
            if self._stop_rng.random() < p:
                self.stop_t0, sure = u.t0, bool(named) or not strange  # (which line it was)
                self.stop_sure = u.t0 if sure else None
                return "sure" if sure else "maybe"
        return ""

    @staticmethod
    def _whose(seen: list[Seen], bearing: float) -> str | None:
        people = [s for s in seen if s.kind == "person" and abs(wrap(s.bearing - bearing)) < 0.45]
        return min(people, key=lambda s: abs(wrap(s.bearing - bearing))).id if people else None


def body_speed(body) -> float:
    return float(np.hypot(*body.vel))
