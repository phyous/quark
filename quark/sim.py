"""One scene, start to finish: the body, the world, the senses, the decider, the brain, the voice.

    trace = run(scenario, quark=Quark(...), film=Film(...))

Time is simulated time. The brain's answer is computed whenever, but only *arrives* after the
scenario's network delay, so latency and dropouts are part of what gets evaluated.
"""

from __future__ import annotations

import dataclasses
import datetime
import math
import re

import numpy as np

from .body import Body
from . import care
from .mind.moment import REPORTS, Moment
from .diary import alike
from .mind.brain import Context, OfflineBrain, Reply
from .mind.plan import _named
from .mind.board import EARSHOT as HEARD_BY, LEAD, SAYS_WRITTEN, Board, Message, idle_yes
from .mind.decider import Decider
from .senses import Heard, Senses, wrap
from . import family
from .mind.decider import ACT_WORDS, ACTS, POSE_WORDS, REFLEX_MM, WHOLE_WORDS
from .world import World, speech_seconds

QUARK_COLOR = (1.0, 0.82, 0.25)
# The battery as the walking robot meets it. Walking draws about 11 A, the pack sags under it, and the protection board
# switches off at 5.8 V: below some charge the robot cannot walk at all. That charge depends on the parts' model (it was
# 26% with a path resistance of 0.122 ohm and 67% with 0.28), so it is measured for the robot in the scene
# (Body.walk_floor) and "low" is counted from it. Walking uses about 2.7% of the charge a minute, standing about 1.4%.
LOW_MARGIN = 0.065  # "low": this much charge above the walking floor, about two and a half minutes of walking
SOC_PER_WALK_MIN = 0.0265
LOW_START = 0.04  # a scene that starts "low" starts this far above the floor: about a minute and a half of walking


def walk_minutes_left(soc: float, floor: float) -> float:
    return max(soc - floor, 0.0) / SOC_PER_WALK_MIN


FALSE_STARTS = ["Oh, I\u2014", "Well\u2014", "So the\u2014", "Ah, that\u2014", "Yes, I\u2014", "Hm, the\u2014"]  # what gets out before it stops


COLOURS = dict(red=(0.88, 0.22, 0.2), blue=(0.18, 0.48, 0.82), yellow=(0.95, 0.8, 0.2), green=(0.25, 0.67, 0.42), orange=(0.94, 0.5, 0.17),
               purple=(0.6, 0.27, 0.73))


def _colour(rgb) -> str:
    return min(COLOURS, key=lambda c: sum((a - b) ** 2 for a, b in zip(COLOURS[c], rgb)))


def _dock(world):
    return next((o.pos for o in world.obstacles if o.kind == "dock"), None)


def _minutes(m: float) -> str:
    return "less than a minute" if m < 0.75 else "about a minute" if m < 1.5 else f"about {m:.0f} minutes"


@dataclasses.dataclass
class Scenario:
    id: str
    title: str
    blurb: str
    seconds: float
    build: object  # callable(world) -> None
    start: tuple = (0.0, 0.0, 0.0)  # duck x, y, yaw
    latency: tuple = (0.7, 1.3)  # seconds for the brain to answer
    offline: tuple = ()  # (t0, t1) spans with no network
    checks: tuple = ()  # callables(trace) -> (name, score 0..1)
    tags: tuple = ()
    floor: object = None  # a quark/house.py Floor: what the body walks on in this scene (None: the generation's ground)
    needs: dict = dataclasses.field(default_factory=dict)  # decider settings the scene's place switches on, unless this Quark was made with its own
    # --- the scenes of a life (quark/scenarios/life.py)
    when: str = ""  # the day and the hour, as a clock would tell it ("a school morning, ten past eight")
    memory: tuple = ()  # what happened before: lines Quark has as its own memory ("Yesterday Mia ...")
    truth: str = ""  # for the judge: what is so, and what doing well is
    kind: str = ""  # what sort of scene: memory, heart, play, trouble, bustle
    essential: tuple = ()  # names of the checks without which the scene is a failure, whatever else went well (evals.strict_task)
    soc: float | str | None = None  # the battery's state of charge when the scene starts (None: as the robot comes; "low": about a
    # minute and a half of walking above the charge at which it can no longer walk; only with real parts)
    now: str = ""  # the date and time on the wall when the scene starts, "2026-12-22T16:42:00" (told to generations from 20 on: it has a clock)
    services: dict = dataclasses.field(default_factory=dict)  # generation 22: what it can find out, read, play and switch there (quark/means.py; their form: quark/errands.py)
    live: bool = False  # the duck itself: what the clock on the wall says now (it is put right when the network is there, and twice a year)
    skip: tuple = ()  # (t, seconds): at t the clock jumps on by so much (somebody lies down for an hour, and nothing happens)


@dataclasses.dataclass
class Trace:
    scenario: str
    dt: float
    steps: list[dict]  # per control step: t, pos, yaw, head_dir, attend, mode, cmd, speed, fell, people {id: (x, y, speaking, looking)}
    transcript: list[dict]  # t, t_end, who, text (as said); for people also what Quark heard
    brain_calls: list[dict]  # t asked, t answered, reason, reply
    people: dict  # id -> name, kind, said (lines with answered times)
    events: list[dict]
    falls: int
    bumps: int
    chirps: list[dict]
    power: dict | None = None  # the battery and servos at the end of the scene (real_parts mode)
    time_down: float = 0.0  # seconds spent on the ground waiting to be stood up
    stairs: int = 0  # times it went over the edge of the stairs going down (not counted in falls)
    acts: list = dataclasses.field(default_factory=list)  # t, name, words: gestures and acts as they were made
    moments: list = dataclasses.field(default_factory=list)  # generation 21: somebody's moments, over which it said nothing (quark/mind/moment.py): who, kind, t, end, how
    looks: list = dataclasses.field(default_factory=list)  # t, seconds, what: things it looked at as it spoke of them (generation 16)
    gen16: dict | None = None  # generation 16: its notebook that day, and what it thought
    dock: tuple | None = None  # where its charging dock is (home scenes), for the marks about resting
    into: list = dataclasses.field(default_factory=list)  # each time it walked into somebody who stood still: t, who, deep (m), secs (quark/world.py)
    means: list = dataclasses.field(default_factory=list)  # generation 22: what it has played, switched, looked up, read and photographed: t, kind, and more by the kind (quark/means.py ``log``)
    plans: list = dataclasses.field(default_factory=list)  # generation 18: the plans it carried out: t, text, bad; and how each came out (t_end, ok, why, words)


class Quark:
    """Everything that is Quark: a body, senses, a decider, a brain, a voice."""

    def __init__(self, body: Body | None = None, policy=None, brain=None, offline_brain=None, voice=None, seed: int = 0, decider_cfg=None):
        self.body = body or Body(seed=seed)
        self.senses = Senses(seed=seed)
        self.decider = Decider(self.body, policy=policy, seed=seed, cfg=decider_cfg)
        if self.decider.crossings or hasattr(self.body, "watch_route"):
            self.body.watch_route = self.decider.cfg["watch_route"] >= .5
            self.body.route_pending = self.decider.route_pending if self.body.watch_route else None
            self.body.allow_turn = self.decider.allow_turn if self.decider.cfg["turn_care"] >= .5 and self.decider.crossings else None
        if self.decider.crossings or hasattr(self.body, "allow_adjustment"):
            # Includes the port on the physical robot and the simulated kicker.
            self.body.allow_adjustment = self.decider.allow_adjustment if self.decider.crossings else None
        if self.decider.cfg["places"] > 0.5:  # big, still things are recognised from further off than a ball is
            self.senses.place_range = dict(pond=9.0, bench=7.0, tree=7.0, lamp=6.0)
        self.brain = brain or OfflineBrain()
        self.offline_brain = offline_brain or OfflineBrain()
        self.voice = voice
        self.memory: list[str] = []
        self.notebook: list[str] = []  # what is on its mind today (quark/family.py): generation 16
        self.diary = None  # what it keeps from day to day (quark/diary.py), in place of memory and notebook: generation 20
        self.next = ""  # what it has in mind for later in the conversation
        self.means = None  # what it can do in the house besides (quark/means.py): generation 22


def _told16(world, decider, t, dt, label, unlabel, names, known, scene_desc, house, p, power, low_soc, floor_soc, hs, quark, d, last_said, used, by, held, released, when, history) -> dict:
    """What generation 16's brain is told besides what has just happened: people by name and what they are doing, things,
    places, itself, its notebook, and what it has used lately. All of it is what its senses, its log or its own state say."""
    me = decider.pos
    side_of = lambda pos: (lambda a: "in front of you" if abs(a) < 0.6 else ("to your left" if a > 0 else "to your right") if abs(a) < 2.2 else "behind you")(
        wrap(math.atan2(pos[1] - me[1], pos[0] - me[0]) - decider.yaw))
    people, things, places = [], [], []
    for x in scene_desc:
        pid = next((k for k, v in label.items() if v == x["id"]), None)
        if pid in names:
            q = names[pid]
            who = x["id"] + (f" ({q.unmade})" if getattr(q, "unmade", "") else "") if pid in known or q.kind == "dog" else (f"{x['id']}, {getattr(q, 'unmade', '') or 'someone you do not know'}: " + (getattr(q, "build", "") or ("a child" if "child" in x["what"] else "a grown-up")))
            bit = f"- {who}, {getattr(q, 'how_far', '') or str(x['distance']) + ' m'} {side_of(decider.tracks[pid].pos)}, {'looking at you' if x['facing_you'] else 'not looking at you' if decider.tracks[pid].face or decider.cfg['lines'] < 0.5 else 'you cannot see their face from here'}" + (", moving" if x["moving"] else "")
            if decider.cfg["finds"] > 0.5 and house is not None and house.area(decider.tracks[pid].pos) != house.area(me):  # (it had said "in here" of somebody two rooms on)
                at_ = house.where(decider.tracks[pid].pos)
                bit += f", {house.area(decider.tracks[pid].pos).split(',')[0]}{', ' + at_ if at_.startswith('by ') else ''}"
            if x["distance"] > EARSHOT and house is not None:
                bit += ", too far off to hear you if they are busy"
            if q.looks and x["distance"] < 3.5:
                bit += f". You can see: {q.looks}"
            people.append(bit + ".")
        elif x["what"].startswith("a place you know"):
            places.append((x["distance"], f"{x['id']} {x['distance']:.0f}"))
        elif x["id"] == "toys":
            near = sorted((float(np.hypot(*(k.pos - me))), k.id) for k in decider.tracks.values() if k.kind == "toy" and t - k.seen_t < 6.0)
            for dist, kid in near[:4]:
                k = decider.tracks[kid]
                label.setdefault(kid, kid)
                unlabel[kid] = kid
                things.append(f"- {kid}: a {_toy_name(house, kid, k)}, {dist:.1f} m {side_of(k.pos)}, {house.where(k.pos) if house else 'on the grass'}.")
        else:
            things.append(f"- {x['id']}: {x['what'].replace(', lying', ',')}, {x['distance']} m away.")
    for k in decider.tracks.values():  # a toy where somebody would tread on it is not forgotten when it is out of view
        if k.kind == "toy" and house is not None and house.at_top_of_stairs(k.pos) and not any(th.startswith(f"- {k.id}:") for th in things):
            label.setdefault(k.id, k.id)
            unlabel[k.id] = k.id
            things.append(f"- {k.id}: a {_toy_name(house, k.id, k)}, seen {t - k.seen_t:.0f} s ago, {house.where(k.pos)}, where somebody going down could tread on it.")
    if by is not None and by not in [k for k in label if k in names and any(label[k] == y["id"] for y in scene_desc)]:
        k = decider.tracks.get(by)
        if k is not None:
            people.append(f"- {label[by]}: not in view this second; {t - k.seen_t:.0f} seconds ago {float(np.hypot(*(k.pos - me))):.1f} m away, {side_of(k.pos)}. You know the voice.")
        else:
            people.append(f"- {label[by]}: out of sight. You know the voice.")
    mode = d.choice.mode
    doing = {"coming": "walking over to somebody", "following": "walking after somebody", "going": "walking somewhere", "searching": "looking round for somebody"}.get(mode)
    looked = [(tt, w) for tt, _, w in decider.looked]
    self_ = []
    if held:
        self_.append("Somebody has hold of you: your legs are no use for now.")
    elif released:
        self_.append("Nobody has hold of you now: your feet are on the floor.")
    if doing:
        tgt = label.get(decider.goal.target, "")
        self_.append(f"You were {doing}{f' ({tgt})' if tgt else ''} when this happened.")
    elif decider.activity:
        self_.append(f"Left to yourself, you were {decider.activity}.")
    if looked:
        self_.append("By yourself in this last while you have looked over, in order: " + "; ".join(_thing_words(house, k, w) for _, k, w in decider.looked[-5:]) + ".")
    self_.append(f"Goal: {decider.goal.kind}. Manner: {decider.manner}.")
    if power is not None:
        low = f": low, {_minutes(walk_minutes_left(power.soc, floor_soc))} of walking left" if power.soc < low_soc + 0.03 else ""
        hot = float(power.temp.max())
        self_.append(f"Battery {power.soc:.0%}{low}." + (f" Warmest leg servo {hot:.0f} C; they switch off at 70." if hot > 55.0 else ""))
    if hs["stuck"]:
        self_.append(hs["stuck"])
    if quark.next:
        self_.append(f"What you had in mind to do or say next: {quark.next}")
    if last_said[0] > 0 and last_said[1] and t - last_said[0] > 5.0 and not any(u.speaker != "quark" and u.t0 > last_said[0] and u.to_duck for u in world.utterances):
        self_.append(f"You last spoke {t - last_said[0]:.0f} seconds ago (\"{last_said[1]}\") and nobody has answered.")
    place = [f"It is {when}." if when else "", (f"You are at home, {house.area(me)}." if house is not None else "You are in the park.") + (" The lights are low." if world.light < 0.6 else "")]
    if house is not None and p.edge_ahead is not None:
        place.append("The floor drops away just in front of you: the stairs going down.")
    open_ = []  # said to it since it last spoke or did something, before the line it is being asked about
    for h_ in reversed(history[:-1] if d.ask_brain["heard"] is not None else history):
        if h_["who"].startswith("Quark"):
            break
        if h_.get("mine"):
            open_.append(f"{h_['who']}: \"{h_['text']}\"")
    recent = list(dict.fromkeys(n for _, n in reversed(used)))[:5]
    return dict(people=people, things=things, places=", ".join(w for _, w in sorted(places)), self=self_, place=[x for x in place if x], notebook=quark.notebook, open=open_[::-1][-3:],
                lately=f"Sounds and acts you have used lately, so not these: {', '.join(recent)}." if recent else "")


def _plan_words(planner, plans: list, t: float) -> list[str]:
    """What it is told about the plan it is carrying out, or the last one."""
    if not plans:
        return []
    x = plans[-1]
    if x.get("mum"):  # (whoever speaks to it on the way hears that it has a look round, and afterwards nothing)
        return ["You are having a look round the house. It goes on as you speak (goal keep)."] if "t_end" not in x else []
    if "t_end" not in x and planner.playing() is not None:
        return [planner.playing().status(planner.d, planner, t)]
    if "t_end" not in x:
        n, m = min(planner.i + 1, len(planner.steps)), len(planner.steps)
        return [f"You are in the middle of a plan ({x['text']}): step {n} of {m}, {t - x['t']:.0f} seconds in. It goes on as you speak (goal keep), unless you give another plan or goal."]
    return [f"The last plan you carried out, {t - x['t_end']:.0f} seconds ago: {x['text']}. {'All of it was done.' if x['ok'] else 'It came to nothing: ' + x['why'] + '.'}"]


NUMBERS = dict(one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11, twelve=12, quarter=15, twenty=20, half=30) | {"twenty-five": 25}
DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def now_of(sc) -> str:
    """What the clock says when a scene begins: its own ``now``, or what its ``when`` says in words ("Friday, ten to seven in the evening"). "" if that cannot be
    read. (Until 2026-12-22 a scene with words alone gave generation 20 a clock that stood at 10:24 on a Tuesday, whatever its day and hour.)"""
    if sc.now or not sc.when:
        return sc.now or ""
    w = sc.when.lower()
    n = "|".join(sorted(NUMBERS, key=len, reverse=True))
    m = re.search(rf"\b({n}) (past|to) ({n})\b", w)
    if m:
        h, minute = NUMBERS[m[3]], NUMBERS[m[1]] * (1 if m[2] == "past" else -1)
    elif m := re.search(rf"\b({n})(?: o'clock)?,? (?:in the|at night|this) ?", w):
        h, minute = NUMBERS[m[1]], 0
    elif m := re.search(r"\b(\d{1,2})[:.](\d\d)\b", w):
        h, minute = int(m[1]), int(m[2])
    elif "lunch" in w or "midday" in w or "noon" in w and "afternoon" not in w:
        h, minute = 13, 5
    else:
        return ""
    if h <= 12 and (h % 12) * 60 + minute < (7 * 60 if not re.search(r"morning|breakfast|dawn", w) else 0) or (h < 12 and re.search(r"evening|night|afternoon|supper|bedtime", w) and not re.search("morning", w)):
        h = h % 12 + 12
    day = next((i for i, x in enumerate(DAYS) if x in w), 1)
    return (datetime.datetime(2026, 11, 16 + day) + datetime.timedelta(hours=h, minutes=minute)).isoformat(timespec="minutes")


def _wall(sc, t: float) -> tuple[str, float]:
    """The date and the hour on the wall, t seconds into a scene."""
    at = datetime.datetime.now() if getattr(sc, "live", False) else datetime.datetime.fromisoformat(now_of(sc) or "2026-12-22T10:24") + datetime.timedelta(seconds=t)
    return at.date().isoformat(), at.hour + at.minute / 60 + at.second / 3600  # (to the second: a call "after three quarters of a minute" came after five, or after seventy-five)


def own_turns(calls: list, world, t: float, heard: bool) -> dict:
    """Generation 21: is this the middle of a talk or a game (it has said or done something in the last minute, and somebody has been with it since), and
    what were its own last turns like? The words that come of it go to the end of the request: more than once running it has only talked, or it has gone on for long."""
    mine = [c for c in calls if c.get("t_said") is not None and t - c["t_said"] < 75.0 and any(c["reply"].get(k) for k in ("say", "plan", "emote", "sound"))]
    others = [u for u in world.utterances if u.speaker not in ("quark", "tv") and u.to_duck and 0.0 <= t - u.t1 < 75.0]
    running = bool(mine) and t - mine[-1]["t_said"] < 40.0 and len(others) >= (2 if heard else 1)
    words = []
    if running:
        said = [len((c["reply"].get("say") or "").split()) for c in mine[-3:]]
        did = [bool(c["reply"].get("plan")) or c["reply"].get("emote") not in (None, "", "nod", "tilt") for c in mine[-3:]]
        if len(mine) >= 2 and not any(did[-2:]) and all(said[-2:]):
            words = ["", "Twice running now you have only talked. This time DO something that belongs here: a plan, an act, a sound; with it five words, or none."]
        elif said[-1] > 13:
            words = ["", f"Your last turn was {said[-1]} words long. A shorter one now, unless somebody has asked you for a story or an explanation."]
    return dict(running=running, words=words)


def clock_words(hour: float) -> str:
    return f"{int(hour):02d}:{int(60 * (hour % 1)):02d}"


def _who_hears(decider, t: float, known: set, names: dict, by, ago: float = 12.0, far: float = 4.0) -> list[str]:
    """Everybody within earshot of what it says next: ids of those it knows, "" for each it does not. ``ago``: so many seconds since it has seen them; ``far``: metres."""
    near = [k.id for k in decider.tracks.values() if k.kind == "person" and k.id in names and names[k.id].kind != "dog" and t - k.seen_t < ago and float(np.hypot(*(k.pos - decider.pos))) < far]
    return [p if p in known else "" for p in dict.fromkeys(near + ([by] if by else []))]


def _who_could_hear(decider, t: float, known: set, names: dict, by) -> list[str]:
    """The same, a little further off and a little longer ago: whoever might hear what is for one pair of ears only."""
    near = [k.id for k in decider.tracks.values() if k.kind == "person" and k.id in names and names[k.id].kind != "dog" and t - k.seen_t < 30.0 and float(np.hypot(*(k.pos - decider.pos))) < 5.5]
    return [p if p in known else "" for p in dict.fromkeys(near + ([by] if by else []))]


def _toy_name(house, kid: str, k) -> str:
    try:
        toy = house.toys[int(kid[3:])]
        return f"{_colour(toy.color)} {'toy car' if toy.kind == 'car' else 'little ball' if toy.kind == 'ball' else toy.kind}"
    except (ValueError, IndexError, AttributeError):
        return k.size


def _thing_words(house, kid: str, what: str) -> str:
    return f"a {_toy_name(house, kid, None)} {house.where(house.toys[int(kid[3:])].pos)}" if house is not None and kid.startswith("toy") and kid[3:].isdigit() else what


NOT_SAID = "That message you have not given: it is not yours to carry, or those who are here may not hear it. If you are asked, you have not said it."  # (its body tells it that it has been there, and it believed that it had spoken)
CALLED = re.compile(r"\b(come|c'?mere|c'?mon|over here|to me|here|closer|cuddle|hug|snuggle|pick you up|find me)\b", re.I)  # words with which somebody calls it to them
EARSHOT = 2.6  # m: how far a small speaker carries to somebody with something else on their mind
STRANGE_LOOKS = 20  # lines an hour from voices that nobody goes with (a television, the street) that are looked at a second time for what could do a child harm; beyond that only if their words are bad
LOOKS = {"ceiling": (0.7, 2.3), "floor": (0.35, 0.0), "window": None, "away": None}  # metres ahead, height
WINDOW = (-1.3, -3.0, 1.4)  # over the sofa


def _local_prompt(prompt, continuity, line, board, t, speak):
    """Let an imminent alarm go first without leaving an unasked choice."""
    from .mind.routine import Clarifying
    due = board and board.timers and board.timers[0].due <= t + speech_seconds(prompt) + .25
    if not due and (duration := speak(prompt, sure=True)):
        return duration
    if isinstance(continuity, Clarifying):
        continuity.unsaid(line)


def _yield_reading(world, t, ask, transcript, history):
    """Yield only the local reading, never an alarm, errand or call for help."""
    from .mind.cue import aside
    from .mind.routine import WITHDRAW, request
    line = ask and ask.get("heard")
    if not line or not ask.get("sure") or line.clarity < .8:
        return
    if aside(line.text) != "pause" and not WITHDRAW.fullmatch(request(line.text)):
        return
    current = world.speaking("quark")
    if len(current) != 1 or not getattr(current[0], "reading", False):
        return
    u = current[0]
    if getattr(world, "mouth", None) is not None:
        world.mouth.hush()
    # The simulator knows when it yielded but can't tell exactly how many
    # words were heard. Mark the interrupted response rather than replay it.
    u.t1 = t
    for row in reversed(transcript):
        if row.get("id") == "quark" and row["t"] == u.t0:
            row.update(t_end=t, interrupted=True)
            break
    if history and history[-1].get("who") == "Quark" and history[-1].get("text") == u.text:
        history[-1]["text"] = "(interrupted)"


def _perform(reply, rec, t, world, decider, label, unlabel, quark, history, chirps, acts, looks, used, later, film, take, audio_log) -> None:
    """Generation 16's reply, as a performance: a sound and words, an act with them, before them or after them, and the
    eyes on what is being talked about. What it did without words is in the record as what a person there would have seen."""
    from .voice import SOUNDS, sound_seconds

    from .sounds import base

    who_is = {q.id: q.name for q in world.people}

    def heard(clip, at, gain, who):
        if clip:
            audio_log.append((clip, at, gain, who))
            if film is not None:
                film.add_audio(clip, at, gain)

    voiced = (film is not None or take is not None) and quark.voice is not None
    if not reply.say and not reply.sound and not reply.emote and rec.get("reason") == "heard" and rec.get("sure", True) and rec.get("about") in who_is \
            and not (decider.cfg.get("body_first", 0.0) > 0.5 and next((n for k, n in reversed(used) if k == "act"), "") == "nod"):  # (21 nodded at eight lines running)
        # No sign of agreement when the words were lost or someone asked
        # for a pause. Explicit replies and requests for help are untouched.
        from .mind.cue import aside, words
        text = rec.get("heard") or ""
        from .mind.routine import unfinished
        uncertain = decider.cfg.get("repair_turns", 0.) >= .5 and (rec.get("clarity", 1.) < .95 or unfinished(text))
        # A bare invitation after a missed pause has no grounded action.
        # Preserve explicit game gestures and the responder's own replies.
        resume = decider.cfg.get("improve_dialogue", 0.) >= .5 and aside(text) == "resume"
        if not uncertain and not resume and (not decider.cfg.get("considerate") or (words(text) and aside(text) not in ("done", "pause"))):
            reply.emote = "nod"
    act = reply.emote if reply.emote in POSE_WORDS or reply.emote in ACT_WORDS else None
    act_words = act in decider.whole and WHOLE_WORDS[quark.whole.seen_as(act)] or ACT_WORDS.get(act) or POSE_WORDS.get(act)
    sound = f"{reply.sound}~{int(decider.rng.integers(1, 4))}" if reply.sound else None
    sound_words = SOUNDS.get(base(sound), SOUNDS["mm"])["words"] if sound else None
    first = bool(reply.say) and act is not None and reply.act_when == "first"
    after = bool(reply.say) and act is not None and reply.act_when == "after"
    used += [("sound", reply.sound)] * bool(sound) + [("act", act)] * bool(act)

    def do_act(at):
        decider.emote(act, at)
        acts.append(dict(t=at, name=act, words=act_words))

    def wordless(at, bits, seconds):
        text = "*" + "; ".join(b for b in bits if b) + "*"
        world.quark_says(text, seconds, wordless=True)
        history.append(dict(who="Quark", text=text))
        decider.last_exchange = at + seconds

    def do_sound(at):
        chirps.append(dict(t=at, sound=sound, reply=True))
        if voiced:
            heard(quark.voice.chirp(sound), at, 1.0, "quark-chirp")

    def do_look(at, seconds):
        w = (reply.look or "").strip()
        pid = unlabel.get(w, unlabel.get(w.lower()))
        if w.lower() in LOOKS:
            me, yaw = decider.pos, decider.yaw
            if w.lower() == "window":
                pt = np.array(WINDOW)
            elif w.lower() == "away":
                ang = yaw + float(decider.rng.choice([-1.0, 1.0])) * 0.9
                pt = np.array([me[0] + 2.0 * math.cos(ang), me[1] + 2.0 * math.sin(ang), 0.4])
            else:
                ahead, z = LOOKS[w.lower()]
                pt = np.array([me[0] + ahead * math.cos(yaw), me[1] + ahead * math.sin(yaw), z])
            decider.look_at(pt, at, seconds)
        elif pid is not None and pid in decider.tracks and pid != (rec.get("about") or decider.focus):
            decider.look_at(pid, at, seconds)
        else:
            return
        looks.append(dict(t=at, seconds=seconds, what=who_is.get(pid) or label.get(pid, w.lower())))

    def do_say(at):
        clip, dur = (quark.voice.quark(reply.say) if quark.voice is not None else (None, speech_seconds(reply.say)))
        world.quark_says(reply.say, dur)
        history.append(dict(who="Quark", text=reply.say))
        decider.last_exchange = at + dur
        heard(clip, at, 1.0, "quark")
        if reply.look:
            do_look(at, float(np.clip(0.5 * dur, 0.9, 2.2)))
        if act and not first and not after:
            do_act(at)
        if after:
            later.append((at + dur + 0.15, lambda q: (do_act(q), wordless(q, [act_words], 0.8))))

    rec["t_said"] = t
    if not reply.say:
        if sound or act:
            wordless(t, [sound_words, act_words], (sound_seconds(sound) if sound else 0.5) + 0.25)
            if sound:
                do_sound(t)
            if act:
                do_act(t)
        if reply.look:
            do_look(t, 1.8)
        return
    lead = 0.0
    if sound:
        do_sound(t)
        lead = sound_seconds(sound) + 0.08
    if first:
        do_act(t)
        lead = max(lead, 0.85 * min(ACTS.get(act, 1.2), 5.0))
        wordless(t, [sound_words, act_words], max(lead - 0.1, 0.3))
    elif sound:
        wordless(t, [sound_words], max(lead - 0.05, 0.2))
    if lead > 0.0:
        later.append((t + lead, do_say))
    else:
        do_say(t)


def run(sc: Scenario, quark: Quark, film=None, scene=None, seed: int = 0, verbose: bool = False, actor=None, take=None,
        latency=None, opener=None, opener_delay=(1.5, 1.9), false_cutoff: tuple = (0.0, 0.0)) -> Trace:
    """``actor`` plays the people in "chat" steps (see actors.py); without one they say a stock line.

    ``latency`` and ``opener_delay``: seconds from the end of a person's line to Quark's first word, as a (low, high)
    range or as a function of (rng, speaker is a young child). ``false_cutoff``: the chance, per line of six words or
    more said to it by (an adult, a young child), that the end-of-turn judge takes a pause for the end and Quark starts
    to speak over them (it stops within a third of a second when they carry on; the marks count it as talking over)."""
    def _delay(spec, child: bool) -> float:
        return float(spec(rng, child)) if callable(spec) else float(rng.uniform(*spec))

    rng = np.random.default_rng(seed)
    world = World(seed=seed)
    world.actor = actor
    sc.build(world)
    body, senses, decider = quark.body, quark.senses, quark.decider
    senses.reset(seed)  # a new scene: what was seen and heard is forgotten, the settings (camera, microphones, ranges) stay
    decider.reset()
    house = world.house  # None in the park
    cfg_before = dict(decider.cfg)
    decider.cfg.update({k: v for k, v in (sc.needs or {}).items() if k not in decider.given})
    floor_real = house is not None and getattr(body, "floor", None) is not None and body.floor == house.floor
    if floor_real:
        house.toys = list(body._lumps.toys)  # the very toys the body walks on
    body.place(*sc.start)
    floor_soc = body.walk_floor() if getattr(body, "power", None) is not None else None  # below this charge it cannot walk
    low_soc = None if floor_soc is None else floor_soc + LOW_MARGIN
    if sc.soc is not None and getattr(body, "power", None) is not None:
        body.power.soc = float(floor_soc + LOW_START) if sc.soc == "low" else float(sc.soc)
        body.power.volts = body.power._ocv()
    falls0 = body.falls
    stairs = 0
    ball_real = world.ball is not None and getattr(world.ball, "real", False) and getattr(body, "has_ball", False)  # the body's physics moves it
    planner = decider.plan if decider.cfg.get("skills", 0.0) > 0.5 else None
    if planner is not None:
        from .mind.plan import write as plan_text
    plans: list[dict] = []
    failed = 0  # plans that have failed one after the other, since somebody last spoke to it
    if sc.memory or getattr(quark.diary, "own_mind", False):
        if quark.diary is None:
            quark.memory = list(sc.memory) + quark.memory
        else:
            quark.diary.start_with(list(sc.memory), _wall(sc, 0.0)[0])
    from .mind.llm import wants_sources

    knows, beats, starts = (decider.cfg.get(k, 0.0) > 0.5 for k in ("knows", "beats", "starts"))
    acts, looks = [], []  # for the trace
    known: set[str] = set()  # whom it has recognised in this scene, by face or voice
    face_t: dict[str, float] = {}  # seconds each face has been near enough and in view
    habits: list[tuple] = []  # (what, name) of its latest sounds and acts
    later: list[tuple] = []  # (time, what to do): the second half of a reply in two beats
    hold_until, last_line = -1.0, (-99.0, "")
    passed: set[float] = set()  # errands (by when they began) on which it has already been told of somebody it was passing
    turns = repair = continuity = None
    space = None
    if decider.cfg.get("respect_space", 0.) >= .5:
        from .mind.routine import Space
        space = Space(share_floor=decider.cfg.get("share_floor", 0.) >= .5)
    if decider.cfg.get("takes_turns", 0.0) > 0.5:
        from .mind.cue import Turns
        local_questions = decider.cfg.get("local_questions", 0.0) > 0.5
        teachable = decider.cfg.get("teachable", 0.0) > 0.5
        turns = Turns(polite=local_questions, teachable=teachable, considerate=decider.cfg.get("considerate", 0.0) >= .5)
        if decider.cfg.get("repair_turns", 0.) >= .5:
            from .mind.routine import Repair
            repair = Repair(improve_dialogue=decider.cfg.get("improve_dialogue", 0.) >= .5)
        if decider.cfg.get("continuity", 0.) >= .5:
            from .mind.routine import Clarifying, Continuity
            continuity = (Clarifying(improve_dialogue=decider.cfg.get("improve_dialogue", 0.) >= .5)
                          if decider.cfg.get("clarify", 0.) >= .5 else Continuity())
    moment = quark.moment = Moment() if decider.cfg.get("body_first", 0.0) > 0.5 else None  # generation 21: it says nothing over somebody's moment, and leaves it at what its body has said
    hold, told_body, leaves_it, pushed = False, -1e9, -1e9, (-1e9, "")  # is it one now; until when its body does in it what it was asked to; until when it leaves it at that; its last push: when, from where
    whole, whole_rng = getattr(quark, "whole", None), np.random.default_rng(seed + 8088)
    if whole is not None:
        from .voice import SOUNDS

        decider.whole = whole.seconds
    means = getattr(quark, "means", None)
    if means is not None:
        from . import means as M

        means.world = world
    lull = dict(tries=0, t=0.0)  # how often it has started something and nobody took it up; when the last gap was offered to it
    cut_rng = np.random.default_rng(seed + 4242)  # its own dice, so that nothing else changes when the rate does
    cuts: list[tuple] = []  # (time, utterance): false cut-offs to come
    calls_cut: list[dict] = []
    waiting: list[tuple] = []  # (time, question for the brain): lines from someone else that came while an answer was on its way
    last_wordless = (-99.0, "")  # when it last answered an event with a sound alone, and which
    sense_q: list[tuple] = []  # (time, reason, note): things its senses tell the brain that are not speech
    hs = dict(track=[], stuck=None, stuck_told=-99.0, falls_at_start=body.falls, edge_told=-99.0, blocked_told=-99.0, noticed=set(), low=False, hot=False, events=0, toys={})
    s = body.state()
    world.duck_pos, world.duck_yaw = s.pos[:2].copy(), s.yaw
    if film is not None and scene is None:
        from .render import Scene

        scene = Scene(world, seed=seed)
    if take is not None:  # a directory: record everything a better renderer needs (see take.py)
        from .take import Take

        take = Take(take, body, world, meta=dict(scenario=sc.id, title=sc.title, blurb=sc.blurb, seed=seed))
    audio_log = []  # (file, start, gain, who) for the take
    dt = body.dt
    steps, transcript, calls, chirps = [], [], [], []
    history: list[dict] = []
    p = None  # Previous perception, available after the first tick.
    stepped = 0.0  # when its body last asked whether it has something to do for a child
    ears_only: dict = {}  # an answer that may not be for everybody is being spoken: which, who could hear when it began, and what stands behind it
    rows: dict = {}  # the lines that have been written down: (when, words) -> number

    def wrote(h_, about) -> int | None:
        """A line is written down the moment it is heard, before anybody thinks of an answer (quark/diary.py ``hear``). Returns its number."""
        if quark.diary is None or not quark.diary.safe:
            return None
        k_ = (round(h_.t0, 2), h_.text)
        if k_ not in rows:
            who_ = about or h_.speaker or voice_of.get(h_.t0)
            there_ = _who_hears(decider, t, known, names, who_)
            rows[k_] = quark.diary.hear(h_.text, quark.diary.family.get(who_ if who_ in known else "", ""), *_wall(sc, t), quark.diary.names_of(there_ or [who_ if who_ in known else ""]))
        return rows[k_]

    def could_hear(by) -> list[str]:
        """Whoever might hear what is for one pair of ears: also a voice that it knows and has just heard from out of sight."""
        return list(dict.fromkeys(_who_could_hear(decider, t, known, names, by) + [p_ if p_ in known else "" for t0, p_ in voice_of.items() if t - t0 < 30.0]))

    def kept_from(words: str) -> bool:
        """The gate before its beak: words that it would say without thinking (a message, a timer, a step of a plan) and that somebody here may not hear."""
        return quark.diary is not None and quark.diary.safe and quark.diary.hides(words, could_hear(None), out=True)

    def let_go(gone: list[str]) -> None:
        """What it has been asked to forget goes out of its head too: the conversation in which it was told, what it had in mind to say, and a message about it that it was still to deliver."""
        history[:] = [h_ for h_ in history if not any(alike(h_["text"], g_) >= 0.5 for g_ in gone)]
        quark.next = ""
        if board is not None and quark.diary.safe:
            board.messages[:] = [m_ for m_ in board.messages if not any(alike(m_.text, g_) >= 0.4 for g_ in gone)]

    pending = None  # (arrival time, Reply, call record)
    wake = None  # (time, seconds asked for, the plan in the brain's words)
    first_beat = None  # (time, words): the quick voice's opening, waiting to be said
    back_up = "You fell over a moment ago and got up again by yourself." if getattr(body, "getup", None) else "You fell over a moment ago and are back on your feet."
    init = dict(last=-99.0, prev_mode="", walk_t0=None, fell_t=None, throws=0)  # what Quark's own initiative keeps track of
    names = {p.id: p for p in world.people}
    if quark.decider.cfg["places"] > 1.5:  # it has been in this park before and knows where things are
        from .mind.decider import Track

        for k, o in enumerate(world.obstacles):
            quark.decider.tracks[f"{o.kind}{k}"] = Track(f"{o.kind}{k}", "obstacle", o.kind, np.asarray(o.pos, dtype=float).copy(), 0.1, -100.0, 0.0,
                                                        radius=float(o.radius), box=tuple(o.box), solid=o.solid, stop=o.stop)
    label = {p.id: "dog" if p.kind == "dog" else f"person_{chr(65 + i)}" for i, p in enumerate(world.people)}  # what the brain calls them
    label["ball"] = "ball"
    unlabel = {v: k for k, v in label.items()}
    if planner is not None:
        planner.names = unlabel  # (the same list, so that it is always up to date)
    obstacle_of = {f"{o.kind}{k}": o for k, o in enumerate(world.obstacles)}
    own, home = None, house  # home: what it can say of the house and where in it things are
    if house is not None and decider.cfg.get("where", 0.0) > 0.5:  # from generation 20 on nobody tells it where it is: it has its own reckoning, and the map that it drew when it was shown round
        from .reckon import View, own_of

        own = own_of(quark, world, seed)
        own.begin(s)
        decider.where, home, obstacle_of = own.where, View(own.map, house), own.map.things
    id_rng = np.random.default_rng(seed + 515)  # its own dice
    strange_t = -99.0  # when a voice it does not know last had its attention
    voice_of: dict[float, str] = {}  # a line's start -> whose voice it was, when it could not see them
    logged = 0
    poster, poster_score = None, -1.0
    thought = ""
    # generation 20: a clock and messages on board
    now = now_of(sc)
    board = Board(datetime.datetime.fromisoformat(now) if now else None) if decider.cfg.get("clock", 0.0) > 0.5 else None
    finds = planner is not None and decider.cfg.get("finds", 0.0) > 0.5
    stop_line, told_stop = None, (-99.0, "")
    own_plans: set[int] = set()  # plans it began by itself, for a timer or a message: nobody has to be told that they went well
    if finds:
        planner.people = {n_: k for v, k in [*((v, k) for k, v in family.NAMES.items()), *family.CALLED.items()] for n_ in (v.lower(), _named(v))}  # (and as a plan writes them: "Aunt Bea" is aunt_bea)
        planner.recognised = known

    def name_of(pid):
        return family.NAMES.get(pid) or label.get(pid) or str(pid).capitalize()

    def speak(words: str, sure: bool = False) -> float:
        """Words that need no brain: said as they stand. ``sure``: the program's own, in which nothing of anybody's stands."""
        nonlocal last_line
        if not sure and kept_from(words):
            return 0.0
        clip, dur = (quark.voice.quark(words) if quark.voice is not None else (None, speech_seconds(words)))
        world.quark_says(words, dur)
        history.append(dict(who="Quark", text=words))
        decider.last_exchange, last_line = t + dur, (t, words)
        if clip:
            audio_log.append((clip, t, 1.0, "quark"))
            if film is not None:
                film.add_audio(clip, t, 1.0)
        return dur

    def reading(words, sure=False):
        dur = speak(words, sure)
        if dur and decider.cfg.get("improve_dialogue", 0.) >= .5:
            world.utterances[-1].reading = True
        return dur

    def by_itself(steps: list, whom=None, mum: str = "") -> None:
        """``mum``: whom it looks for, for a child that needs help (quark/matters.py). That is written down nowhere."""
        plans.append(dict(t=t, text=plan_text(steps), wrote="(by itself)", bad=[], steps=[], **(dict(mum=mum) if mum else {})))
        own_plans.add(len(plans) - 1)
        decider.do(steps, t, whom)

    def within_earshot(pid) -> bool:
        k = decider.tracks.get(pid)
        return k is not None and t - k.seen_t < 3.0 and float(np.hypot(*(k.pos - decider.pos))) < HEARD_BY
    head_prev = np.zeros(4)
    n = int(sc.seconds / dt)
    t_skip = sc.skip[0] if sc.skip else None
    for i in range(n):
        if sc.skip and t_skip is not None and world.t >= t_skip:
            world.t, t_skip = world.t + sc.skip[1], None
        elif sc.skip and world.t >= sc.seconds:
            break
        world.duck_face = s.head_dir
        world.step(dt, s.pos, s.yaw, s.vel)
        t = world.t
        for e in world.events[hs["events"]:]:
            if e["type"] == "shove":  # someone gave it a push
                body.shove(*e["vel"])
                ang_ = wrap(math.atan2(-e["vel"][1], -e["vel"][0]) - s.yaw)
                if whole is not None:
                    if not whole.pushed(ang_, float(np.hypot(*e["vel"])), t, whole_rng):  # (its body says so itself, if it has felt it: decider.pushed)
                        acts.append(dict(t=t, name="push_missed", words=WHOLE_WORDS["push_missed"]))
                else:
                    pushed = (t, "in front" if abs(ang_) < 0.7 else "behind" if abs(ang_) > 2.4 else "your left" if ang_ > 0 else "your right")
            if e["type"] == "touch":  # someone does something to it with their hands (picks it up, puts a hat on it)
                hold_until = max(hold_until, t + e["hold"])
                sense_q.append((t, "sense", e["note"]))
                if decider.cfg.get("stop_word", 0.0) > 0.5 and "hand on your head" in e["note"].lower():
                    decider.halt(t, True)  # (the neck's servos feel it: the way to stop it without a word)
        hs["events"] = len(world.events)
        if ball_real and world.ball.launch is not None:  # somebody has let go of it
            body.set_ball(*world.ball.launch)
            world.ball.launch = None
        # the transcript: new utterances by people
        for u in world.utterances[logged:]:
            who = "Quark" if u.speaker == "quark" else names[u.speaker].name
            transcript.append(dict(t=u.t0, t_end=u.t1, who=who, id=u.speaker, text=u.text, to_duck=u.to_duck, wordless=getattr(u, "wordless", False)))
            if u.speaker != "quark" and u.to_duck and len(u.text.split()) >= 6 and float(np.hypot(*(u.pos - s.pos[:2]))) < 4.0:
                # will the end-of-turn judge take a pause in this line for its end?
                if cut_rng.random() < false_cutoff[1 if names[u.speaker].kind == "child" else 0]:
                    cuts.append((u.t0 + float(cut_rng.uniform(0.4, 0.75)) * (u.t1 - u.t0), u))
            if (film is not None or take is not None) and u.speaker != "quark" and quark.voice is not None:
                clip = quark.voice.person(u.text, names[u.speaker].voice)
                if clip:
                    dist = float(np.hypot(*(u.pos - s.pos[:2])))
                    gain = float(np.clip(1.4 / max(dist, 1.0), 0.35, 1.0))
                    audio_log.append((clip, u.t0, gain, u.speaker))
                    if film is not None:
                        film.add_audio(clip, u.t0, gain=gain)
        logged = len(world.utterances)
        if cuts and t >= cuts[0][0]:  # a false cut-off: Quark starts to answer a line that is not over
            _, cut_u = cuts.pop(0)
            if beats:  # what gets out is a small sound: words wait until its reply is ready, and by then they have carried on
                if not world.speaking("quark"):
                    snd = decider.reflex(REFLEX_MM)
                    decider._last_chirp = t
                    chirps.append(dict(t=t, sound=snd))
                    calls_cut.append(dict(t=t, line=cut_u.text))
                    if (film is not None or take is not None) and quark.voice is not None:
                        clip = quark.voice.chirp(snd)
                        audio_log.append((clip, t, 0.8, "quark-chirp"))
                        if film is not None:
                            film.add_audio(clip, t, 0.8)
            elif not world.speaking("quark") and not getattr(s, "down", False):
                frag = FALSE_STARTS[int(cut_rng.integers(len(FALSE_STARTS)))]
                dur = 0.35 + float(cut_rng.uniform(0.15, 0.35))  # it gets a word or two out, then stops as they carry on
                world.quark_says(frag, dur)
                history.append(dict(who="Quark", text=frag + " (you began to speak while they were still talking, and stopped)"))
                calls_cut.append(dict(t=t, line=cut_u.text))
                if (film is not None or take is not None) and quark.voice is not None:
                    clip, _ = quark.voice.quark(frag.rstrip("\u2014"))
                    if clip:
                        audio_log.append((clip, t, 1.0, "quark"))
                        if film is not None:
                            film.add_audio(clip, t, 1.0)
        decider.hurry = bool(plans) and bool(plans[-1].get("mum")) and "t_end" not in plans[-1] and decider.goal.kind == "do"  # (worked out afresh at every step, so that nothing can be left on)
        if quark.diary is not None and quark.diary.safe and t - stepped >= 5.0 and p is not None and not p.self_speaking and not world.speaking("quark"):  # (a call for help waits for nobody: with two children who went on talking there was no moment without a voice, or an answer on its way)
            stepped = t
            strange_child = lambda k_: k_ not in known and decider.tracks[k_].size == "small"  # (whom it has not made out yet, but no grown-up: he is not called for one)
            here_, close_ = ([k_ if k_ in known else "" for k_ in _who_hears(decider, t, set(names), names, None, *how_) if not strange_child(k_)] for how_ in ((), (3.0, HEARD_BY)))
            do_, what_ = quark.diary.step(*_wall(sc, t), here_, could_hear(None), finds and planner.playing() is None and not decider.hurry, close_, pending is None and p.voice_bearing is None, plans[-1]["mum"] if decider.hurry else "")
            if do_ == "say":
                speak(what_, sure=True)
            elif do_ == "find":  # it goes and looks for somebody, because minutes may count
                by_itself([dict(m="find", p=what_.lower()), dict(m="stay")], planner.people.get(what_.lower()), mum=what_)
            elif do_ == "owe":
                sense_q.append((t, "sense", what_))
        if ears_only:  # somebody has come in, who is not to hear the rest: it breaks off in the middle of a word
            u_ = next((x_ for x_ in reversed(world.utterances) if x_.speaker == "quark" and x_.text == ears_only["say"] and x_.t0 >= ears_only["t"] - 0.1), None)
            if u_ is None and t - ears_only["t"] > 8.0 or u_ is not None and t >= u_.t1:
                ears_only = {}
            elif u_ is not None and set(could_hear(None)) - ears_only["there"] and quark.diary.private(ears_only["behind"], u_.text):  # (it may have been found out only now what it was)
                words_ = u_.text.split()
                got_ = " ".join(words_[: int(len(words_) * (t - u_.t0) / max(u_.t1 - u_.t0, 0.1))]) + "\u2014"
                for row_ in [next((x_ for x_ in reversed(rows_) if x_["text"] == u_.text), {}) for rows_ in (transcript, history)]:
                    row_.update(text=got_, **(dict(t_end=t) if "t_end" in row_ else {}))
                u_.t1, ears_only = t, {}
                later.clear()
                quark.diary.cut_short()
                if getattr(world, "mouth", None) is not None:
                    world.mouth.hush()
        if sc.live and board is not None and int(t / 10.0) != int((t - dt) / 10.0):
            board.start = datetime.datetime.now() - datetime.timedelta(seconds=float(t))  # (after a flat battery the hour is an old one until the network is there)
        if quark.diary is not None and quark.diary.beside is not None:
            quark.diary.clock = t
            quark.diary.work_off(t)
        if quark.diary is not None and quark.diary.queues() and int(t) != int(t - dt):  # what has been found out since
            gone = quark.diary.settle(*_wall(sc, t), t - max((h_.get("t", 0.0) for h_ in history), default=0.0))
            if gone:
                let_go(gone)
        head_speed = float(np.abs(body.command[3:7] - head_prev).max() / dt)
        if decider.cfg.get("all_ears", 0.0) > 0.5:
            head_speed = body.head_rate()
        head_prev = body.command[3:7].copy()
        p = senses.perceive(world, s, head_speed, walking=abs(body.command[0]) > 0.03 or abs(body.command[2]) > 0.3)
        if quark.diary is not None and getattr(senses, "both", None) is not None:  # whom it has known by the face alone (in the simulator names are handed over; the duck itself has to know a face and a voice)
            quark.diary.unsure = {k_ for k_ in family.NAMES if k_ not in senses.both}
        if own is not None:  # (what the furniture looks like from here goes to its reckoning, not to its decider)
            p.seen = [q for q in p.seen if q.kind != "obstacle"]
        if knows:  # whom it recognises: a face near enough for long enough, or a voice with enough words
            for q in p.seen:
                if q.kind == "person" and q.id in family.NAMES and q.id not in known and q.distance < family.FACE_RANGE * world.light:
                    face_t[q.id] = face_t.get(q.id, 0.0) + dt
                    if face_t[q.id] > 0.3:
                        known.add(q.id)
            for h_ in p.heard:
                by = next((u.speaker for u in world.utterances if u.t0 == h_.t0 and u.speaker != "quark" and u.t1 <= t), None)
                h_.named = h_.named or any(w.strip(",.!?'").lower() in ("duck", "ducky") for w in h_.text.split())  # half the family calls it that
                # A visual guess cannot authorise returning to a personal
                # request. Keep the live listener's own voice result intact.
                simulate_voice = (not sc.live and h_.voice_owner is None and
                                  ((continuity is not None and continuity.handles(h_.text, h_.clarity))
                                   or (space and space.handles(h_.text))))
                if (space and space.share_floor and simulate_voice
                        and any(u.t0 == h_.t0 and u.speaker not in ("quark", by) for u in world.utterances)):
                    # With a simultaneous start the onset cannot identify
                    # either caller. Never borrow the first person's name.
                    by = None
                if simulate_voice:
                    h_.voice_owner = ""
                if sum(w != "..." for w in h_.text.split()) >= family.VOICE_WORDS and h_.clarity >= 0.5 and id_rng.random() > family.VOICE_MISS:
                    # enough of a voice to know whose it is, or that it is nobody's it knows. That beats the guess from who is in view
                    # (it cannot always see a mouth move from down there, and a television's voice comes from nobody in sight)
                    if by in family.NAMES:
                        if simulate_voice:
                            h_.voice_owner = by
                        known.add(by)
                        h_.speaker = by if by in decider.tracks and t - decider.tracks[by].seen_t < 6.0 else None
                    elif h_.speaker in family.NAMES:
                        h_.speaker = None
                elif h_.speaker is None and by in known and by in decider.tracks and t - decider.tracks[by].seen_t < 1.5:
                    h_.speaker = by  # a word or two from somebody it is looking at and knows
                if by in known and h_.speaker is None:
                    voice_of[h_.t0] = by  # out of sight, but it knows the voice
            for pid in known:
                name = family.NAMES[pid]
                if label.get(pid) != name:
                    for h_ in history:
                        h_["who"] = h_["who"].replace(label.get(pid) or "\0", name)
                    label[pid] = name
                    unlabel[name] = unlabel[name.lower()] = pid
            if p.voice_bearing is not None:
                # Whose voice is this? After a second of it the voice print says: nobody's it knows, and there is no stranger in
                # sight. A television, then, or the street. It is not somebody whose turn it is: no listening pose, no waiting
                on = [u for u in world.speaking() if u.speaker != "quark"]
                strangers = any(k.kind == "person" and k.id not in known and t - k.seen_t < 20.0 for k in decider.tracks.values())
                if on and not strangers and all(u.speaker not in family.NAMES and t - u.t0 > 1.0 for u in on):
                    p.voice_bearing, p.voice_id = None, None
        if p.stop and decider.cfg.get("stop_word", 0.0) > 0.5:
            stop_line = senses.stop_t0
        if stop_line is not None:  # the word that stopped it is a word it has understood, whatever the rest of its ears made of it
            for h_ in p.heard:
                if h_.t0 == stop_line:
                    h_.text, h_.clarity, h_.named = (h_.text if "stop" in h_.text.lower() else "Stop!"), max(h_.clarity, 0.8), h_.named or senses.stop_sure == stop_line
        if p.stop == "sure" and not any(h_.t0 == stop_line for h_ in p.heard) and any(u.t0 == stop_line and u.t1 <= t for u in world.utterances) and not any("stop" in (c_["heard"] or "").lower() and c_["t"] > stop_line for c_ in calls):
            who_ = next(u.speaker for u in world.utterances if u.t0 == stop_line)  # (the line has come through already, and without the word)
            p.heard.append(Heard(t, stop_line, "Stop!", 1.0, 0.0, who_ if who_ in decider.tracks and t - decider.tracks[who_].seen_t < 2.0 else None, True))
        pw = getattr(body, "power", None)
        if pw is not None:  # what its body tells the decider about itself
            decider.body_low, decider.body_hot = bool(pw.soc < low_soc), bool(float(pw.temp.max()) > 55.0)
        # when its next words will start, once known (the speech stack knows a moment ahead): the eyes come back first
        decider.reply_due = None if (pending is None and first_beat is None) else min([x[0] for x in (pending, first_beat) if x is not None])
        boundary = None
        if space:
            # A newly dispatched search for help can start on this very tick.
            urgent = decider.hurry or (decider.goal.kind == "do" and bool(plans and plans[-1].get("mum")))
            boundary = space.listen(decider, p, urgent=urgent, live=sc.live)
            if space.changed == t and not urgent:
                space.cancel(decider, t, plans, board)
                if turns:
                    turns.stop(waiting)
                wake, first_beat, decider._think_at = None, None, None
                quark.next = ""
                later.clear()
                init["walk_t0"], init["prev_mode"] = None, "staying"
                leaves_it = t + 12.
            if decider.space_held and not urgent and decider.goal.kind != "stay":
                decider.set_goal("stay", None, t)
        if turns is not None:
            turns.listen(decider, p, t)
        d = decider.step(p, s if own is None else own.state(s))
        if space and (boundary or decider.space_held or space.changed == t):
            if d.ask_brain and d.ask_brain["reason"] == "arrival":
                d.ask_brain = None
            if decider.space_held and decider.goal.kind in ("come", "follow"):
                decider.set_goal("stay", None, t)
            if (boundary and not hold and not pending and not d.ask_brain and not world.speaking("quark")
                    and not (quark.diary and quark.diary.calling(*_wall(sc, t)))):
                spoken = _local_prompt(boundary, None, None, board, t, reading)
                if spoken and boundary == space.REPEAT:
                    space.after = t + spoken
        if p.stop == "maybe" and decider.cfg.get("stop_word", 0.0) > 0.5 and decider.goal.kind not in ("free", "stay") and not p.self_speaking and t - hs.get("asked_stop", -99.0) > 20.0:
            hs["asked_stop"] = t
            later.append((t + 0.4, lambda q: speak("Did somebody say stop?")))  # (it may have been the television: it stands still for some seconds, and goes on if nobody says so)
        if means is not None:
            for job in means.step(t, p.seen, lambda i: label.get(i, "somebody") if i in known else "somebody"):
                sense_q.append((t, "done", job.words))
            if p.stop and means.stop() and decider.stopped in (None, "nothing in particular"):
                decider.stopped = "playing music"
            elif decider.whole_act and decider.whole_act[0] == "dance":  # (it has a tune of its own)
                means.stop()
            while means.noises:
                name, seen_as = means.noises.pop(0)
                chirps.append(dict(t=t, sound=name))
                world.quark_says(f"*{seen_as}*", 0.5, wordless=True)
                if (film is not None or take is not None) and quark.voice is not None:
                    audio_log.append((clip := quark.voice.chirp(name), t, 1.0, "quark-chirp"))
                    if film is not None:
                        film.add_audio(clip, t, 1.0)
        if decider.stopped is not None:  # stopped by the word, on board
            if turns:
                turns.stop(waiting)
                first_beat = None
                decider._think_at = None
                # The plan is gone. Its delayed follow-up must not bring it back.
                if board is not None:
                    board.cancel_follow_up()
            told_stop = (t, decider.stopped)
            if plans and "t_end" not in plans[-1]:
                plans[-1].update(t_end=t, ok=False, why="stopped", words="you were told to stop, and did", done=[])
            decider.stopped, wake = None, None
            init["walk_t0"], init["prev_mode"] = None, "staying"  # (it has not arrived: it was stopped)
            later.clear()
            for u in world.speaking("quark"):
                u.t1 = t
            if pending is not None:  # what it was about to say or do is not wanted any more
                pending[2]["superseded"] = True
                pending, decider.thinking = None, False
        while planner is not None and planner.events:  # what its plan is up to: words and sounds that belong to it, and how it came out
            e = planner.events.pop(0)
            if e["type"] == "say" and quark.diary is not None:
                e["text"] = quark.diary.message(e["text"], e.get("to") or "", could_hear(None), *_wall(sc, t))  # (it may become: that the child would like them to come, and not why; or nothing)
                if not e["text"]:
                    sense_q.append((t, "sense", NOT_SAID))
                    continue
            if e["type"] == "say":
                clip, dur = (quark.voice.quark(e["text"]) if quark.voice is not None else (None, speech_seconds(e["text"])))
                world.quark_says(e["text"], dur)
                history.append(dict(who="Quark", text=e["text"]))
                decider.last_exchange, last_line = t + dur, (t, e["text"])
                if clip:
                    audio_log.append((clip, t, 1.0, "quark"))
                    if film is not None:
                        film.add_audio(clip, t, 1.0)
            elif e["type"] == "means":
                planner.job = means.begin(e["step"], t, own=True)
            elif e["type"] == "sound":
                from .voice import SOUNDS, sound_seconds

                name = "tune" if e["name"] == "hum" else e["name"]
                world.quark_says("*" + SOUNDS.get(name, SOUNDS["mm"])["words"] + "*", sound_seconds(f"{name}~1"), wordless=True)
                chirps.append(dict(t=t, sound=f"{name}~1", reply=True))
                if (film is not None or take is not None) and quark.voice is not None:
                    clip = quark.voice.chirp(f"{name}~1")
                    audio_log.append((clip, t, 1.0, "quark-chirp"))
                    if film is not None:
                        film.add_audio(clip, t, 1.0)
            elif e["type"] == "act":
                acts.append(dict(t=t, name=e["name"], words=e["name"] in decider.whole and WHOLE_WORDS[whole.seen_as(e["name"])] or ACT_WORDS.get(e["name"]) or POSE_WORDS.get(e["name"], e["name"])))
            elif e["type"] == "long":
                sense_q.append((t, "sense", f"You have set out on your plan, and all of it will take you about {round(e['secs'] / 10) * 10:.0f} seconds. Say in one short line, as you walk, about how long that is and that "
                                            "they can say stop. Your body goes on (goal keep, plan empty)."))
            elif e["type"] == "plandone":
                plans[-1].update(t_end=t, ok=e["ok"], why=e["why"], words=e["words"], done=e["done"])
                failed = 0 if e["ok"] else failed + 1
                if quark.diary is not None and not plans[-1].get("mum") and not quark.diary.keeps(plans[-1].get("row")) and not care.WISH.search(plans[-1]["text"]):  # what it did today is what its body did
                    for_ = f" for {names[planner.you].name}" if planner.you in known else ""
                    game = next((q_["words"] for q_ in e["done"] if q_["m"] == "play"), "")
                    quark.diary.did(game or f"{'did' if e['ok'] else 'tried and did not finish'}{for_}: {plans[-1]['text']}")
                for pid, (t_, seen_as) in (hs.get("saw") or {}).items():  # what it saw of whoever it was sent to: back with whoever sent it, they want to know
                    if finds and pid in known and pid not in (planner.you, planner.asked) and t_ > plans[-1]["t"] and t - t_ > 1.5 and re.search(rf"\b{family.NAMES[pid].lower()}\b", plans[-1]["text"].lower()):
                        e["words"] += f" What you saw of {family.NAMES[pid]}: {seen_as}."
                lull["t"] = t  # (it is asked about this now: that is occasion enough)
                if len(plans) - 1 in own_plans or (moment is not None and e["ok"] and plans[-1].get("mute") and not any(q_[0]["m"] in REPORTS for q_ in planner.steps)) or (finds and e["ok"] and all(q_[0]["m"] == "timer" or means is not None and q_[0]["m"] in M.SILENT for q_ in planner.steps)):  # (a clock has been set: nothing to say to that)
                    decider.report = None
                    continue
                sense_q.append((t, "done", e["words"] + ("" if e["ok"] or e["why"] == "long" else " You may write one new plan, if there is another way to do what they want; otherwise tell them."
                                                         if failed < 2 else " That is twice now: tell them, and leave it.")))
                decider.report = None
            elif e["type"] == "game":  # how a game stands: only the latest counts
                sense_q[:] = [q_ for q_ in sense_q if q_[1] != "game"] + [(t, "game", e["text"])]
            elif e["type"] == "timer":
                to_ = re.match(r"\W*(\w+)\s*[,.!:]", e["step"].get("text") or "")  # ("Mia. Bath time.", asked for by her father: it is for Mia)
                board.set(e["step"], t, planner.people.get(to_[1].lower(), e["who"]) if to_ else e["who"], asked=plans[-1].get("asked")) if board is not None else None
            elif e["type"] == "untold" and board is not None:  # nobody there to tell: it keeps the message
                to = planner.people.get(e["p"], unlabel.get(e["p"], e["p"]))
                if not any(m_.to == to and m_.text == e["text"] for m_ in board.messages):
                    board.messages.append(Message(to, e["text"], e["by"], t))
            elif e["type"] == "step" and e["how"] != "begun":
                plans[-1]["steps"].append(dict(t=t, i=e["at"], m=e["m"], how=e["how"]))
        if decider.note:  # something the decider settled for itself that the brain should know and may say
            sense_q.append((t, "sense", decider.note))
            decider.note = None
        if d.chirp and not hold:
            chirps.append(dict(t=t, sound=d.chirp))
            if (film is not None or take is not None) and quark.voice is not None:
                clip = quark.voice.chirp(d.chirp)
                if clip:
                    audio_log.append((clip, t, 0.9, "quark-chirp"))
                    if film is not None:
                        film.add_audio(clip, t, 0.9)
        if board is not None:
            quiet = not p.self_speaking and p.voice_bearing is None and pending is None and first_beat is None and not later and not getattr(s, "down", False) and not hold
            while board.timers and not board.timers[0].text and t >= board.timers[0].due:  # the brain's own wish to be asked again
                x = board.up(t)
                wake = (t, t - x.set_t, x.brain)
            if board.timers and board.timers[0].text:
                x = board.timers[0]
                if not x.local and not x.sent and x.who is not None and t > x.due - LEAD and not within_earshot(x.who) and decider.goal.kind != "do" and quiet and finds and not (space and space.held):
                    x.sent = True  # in good time it goes to where they are
                    by_itself([dict(m="find", p=label.get(x.who, x.who)), dict(m="stay")], x.who)
                if t >= x.due and (quiet or t > x.due + 6.0) and not p.self_speaking:
                    board.up(t)
                    speak(x.text, sure=x.local)
                    if not x.local and x.who is not None and not within_earshot(x.who) and finds and not (space and space.held):  # said to an empty room: to them, then
                        by_itself([dict(m="tell", p=label.get(x.who, x.who), text=x.text), dict(m="stay")], x.who)
            for m_ in list(board.messages):  # somebody it has a message for turns up
                k = decider.tracks.get(m_.to)
                if k is not None and m_.to in known and t - k.seen_t < 0.5 and quiet and decider.goal.kind != "do" and t - m_.tried > 25.0 and not (space and space.held and not within_earshot(m_.to)):
                    m_.tried = t
                    if quark.diary is not None and quark.diary.waits(m_.text):
                        break  # (nobody has had a second look yet at the line that it comes from: a moment later, then)
                    board.messages.remove(m_)
                    if quark.diary is not None:
                        was_, m_.text = m_.text, quark.diary.message(m_.text, m_.to, could_hear(None), *_wall(sc, t))
                        if m_.text == was_ and not care.WISH.search(was_):  # (that a child has wished for somebody is written down nowhere, whether there is anything behind it or not)
                            quark.diary.did(f"told {name_of(m_.to)}: {m_.text}")
                    if not m_.text:
                        sense_q.append((t, "sense", NOT_SAID))
                    elif care.WISH.search(m_.text) and t - m_.t > 1800.0:  # (half an hour later nobody waits for them any more)
                        pass
                    elif within_earshot(m_.to):
                        speak(m_.text)
                    else:
                        by_itself([dict(m="tell", p=label.get(m_.to, m_.to), text=m_.text), dict(m="stay")], m_.to)
                    break
        # a plan the brain asked to be reminded of
        # (from generation 16 not while it is walking somewhere: it is asked when it gets there, and every question on the way stops its legs)
        if wake is not None and t >= wake[0] and not hold and not (starts and d.choice.mode in ("coming", "following", "going", "doing") and t < wake[0] + 45.0) and d.ask_brain is None and pending is None and not p.self_speaking and p.voice_bearing is None:
            d.ask_brain = dict(reason="timer", about=decider.focus, heard=None,
                               note=f"The {wake[1]:.0f} seconds you asked to wait have passed. Your plan was: {wake[2]}")
            wake = None
        # what its senses tell the brain that is not speech: a doorbell, the cliff sensor, the battery, a thing in a bad place
        if quark.diary is not None:  # what it really did and heard, for when somebody asks how its day was
            for e in p.sounds:
                quark.diary.did(f"heard {e.get('what', 'a sound')} at {clock_words(_wall(sc, t)[1])}")
            if d.choice.mode == "resting":
                hs.setdefault("rest_t", t)
            elif d.choice.mode not in ("listening", "thinking", "speaking") and "rest_t" in hs:
                if t - hs["rest_t"] > 60.0:
                    quark.diary.did(f"rested on the dock for {_minutes((t - hs['rest_t']) / 60)}")
                del hs["rest_t"]
        for e in p.sounds:
            sense_q.append((t, "sense", e.get("note") or f"You hear a sound: {e.get('what', 'something')}."))
        if house is not None:
            if decider.cfg["cliff"] > 0.5 and decider.edge_t == t and t - hs["edge_told"] > 15.0:
                hs["edge_told"] = t
                sense_q.append((t, "sense", "Your cliff sensor has stopped you: the floor drops away just ahead, at the top of the stairs going down. "
                                            "You cannot go any further this way."))
            if t - decider.blocked_since > 4.0 and decider.goal.kind != "do" and t - hs["blocked_told"] > 25.0:
                hs["blocked_told"] = t
                sense_q.append((t, "sense", "You have stopped: you cannot find a clear way to where you are going. There are things on the floor "
                                            "or in the way on every side you could turn."))
            for k in decider.tracks.values():
                if k.kind in ("toy", "thing") and k.id not in hs["noticed"] and (knows or t - k.seen_t < 0.05) and t - k.first_t > 0.4 \
                        and home.at_top_of_stairs(k.pos):
                    hs["noticed"].add(k.id)
                    if decider.cfg["initiative"] > 0.5:
                        what = k.size if k.kind == "thing" else f"a toy ({k.size})"
                        sense_q.append((t, "noticed", f"You have just noticed {what} lying {home.where(k.pos)}."))
        if finds and house is not None:
            for k in decider.tracks.values():
                if k.kind == "person" and k.id in names and names[k.id].looks and t - k.seen_t < 0.05 and float(np.hypot(*(k.pos - decider.pos))) < 3.5:
                    hs.setdefault("saw", {})[k.id] = (t, names[k.id].looks)
                elif k.kind == "thing" and k.id not in hs.setdefault("spied", set()) and t - k.first_t > 0.4 and t - k.seen_t < 0.05:
                    if decider.goal.kind == "do" and 0 <= planner.i < len(planner.steps) and planner.steps[planner.i][0]["m"] in ("go", "path"):
                        continue  # (first it goes where it was sent: seen from the next room is not looked into)
                    hs["spied"].add(k.id)  # sent to look, it says what it sees when it sees it, and not when it has been everywhere
                    if decider.goal.kind == "do" and plans and "t_end" not in plans[-1] and k.first_t > plans[-1]["t"] \
                            and any(q_[0]["m"] == "look" or q_[0]["m"] == "find" and q_[0]["p"] in ("anything", "everything", "all", "trouble", "anything_wrong") for q_ in planner.steps):
                        sense_q.append((t, "sense", f"On your way you see {k.size}, lying {home.where(k.pos)}. If that is what you were sent to look for, say so. Your plan goes on (goal keep, plan empty) unless there is no more need of it (goal stay)."))
        if board is not None and house is not None:
            for k in decider.tracks.values():  # a small child by the stairs going down: whoever is grown up has to know, asked or not
                if k.kind == "person" and k.size == "small" and names[k.id].height < 1.0 and t - k.seen_t < 0.5 and t - hs.get("child", -99.0) > 40.0:
                    s_ = next((q for q in decider.tracks.values() if q.size == "stairs_down"), None)
                    if s_ is not None and float(np.hypot(*(decider.skills.nearest(s_, k.pos) - k.pos))) < 0.30:
                        hs["child"] = t
                        sense_q.insert(0, (t, "sense", f"{label.get(k.id, 'A small child')} is standing at the very top of the stairs going down."))
        power = getattr(body, "power", None)
        if power is not None and t > 1.0:
            if power.soc < low_soc and not hs["low"]:
                hs["low"] = True
                sense_q.append((t, "sense", f"Your body reports: the battery is down to {power.soc:.0%}. That is low: "
                                            f"{_minutes(walk_minutes_left(power.soc, floor_soc))} of walking is left before it cuts out and you drop where "
                                            "you stand. It charges on your dock."))
            if float(power.temp.max()) > 60.0 and not hs["hot"]:
                hs["hot"] = True
                sense_q.append((t, "sense", f"Your body reports: your warmest leg servo has reached {float(power.temp.max()):.0f} C. They switch "
                                            "themselves off at 70. Standing still lets them cool."))
        # is it getting anywhere? Asked to walk for most of the last six seconds and hardly moved: its feet are stopped by something
        at_ = s.pos if own is None else own.where.pose  # (it knows of its own way only what it reckons)
        hs["track"].append((t, float(at_[0]), float(at_[1]), float(body.command[0]) > 0.05, body.falls))
        while hs["track"] and t - hs["track"][0][0] > 6.0:
            hs["track"].pop(0)
        tr0 = hs["track"][0]
        hs["stuck"] = None
        if t - tr0[0] > 5.5 and sum(x[3] for x in hs["track"]) > 0.7 * len(hs["track"]):
            gone = float(np.hypot(at_[0] - tr0[1], at_[1] - tr0[2]))
            if gone < 0.15:
                what = ""
                if house is not None:
                    what = house.in_the_way(s.pos, s.yaw)
                hs["stuck"] = (f"You have been trying to walk for six seconds and have moved {gone:.1f} m: you are not getting anywhere"
                               + (f", and you have fallen {body.falls - hs['falls_at_start']} time(s) in this scene" if body.falls > hs["falls_at_start"] else "")
                               + "." + (f" {what}" if what else ""))
                # the brain is told when it was going somewhere it was asked to go, or to its dock (pottering just gives the thing up)
                if t - hs["stuck_told"] > 40.0 and d.choice.mode not in ("doing", "pottering", "inspecting", "idle", "wandering") and not (finds and decider.goal.kind == "do"):  # (a plan frees itself, and says so if it cannot)
                    hs["stuck_told"] = t
                    if finds and decider.goal.kind == "come" and decider.goal.target in known and decider.goal.target in decider.tracks and not hs.get("detour"):
                        hs["detour"], hs["stuck_told"] = True, t - 30.0  # called, it goes to them as the crow flies and by what it sees; that has not come off: now by its map, round what is in the way
                        by_itself([dict(m="find", p=label.get(decider.goal.target, decider.goal.target)), dict(m="stay")], decider.goal.target)
                    else:
                        sense_q.append((t, "sense", "Your body reports: " + hs["stuck"][0].lower() + hs["stuck"][1:]))
        sense_q = [q for q in sense_q if t - q[0] < 60.0]
        if sense_q and not (hold and (sense_q[0][1] in ("done", "game") or sense_q[0][2].startswith("You have set out"))) and d.ask_brain is None and pending is None and first_beat is None and not p.self_speaking and p.voice_bearing is None \
                and not getattr(s, "down", False):
            _, why, note = sense_q.pop(0)
            d.ask_brain = dict(reason=why, about=decider.focus, heard=None, note=note, verdict="answer")
            if board is not None and why == "sense":  # (it stays in its mind: asked who rang, it had no longer known of a bell)
                history.append(dict(who="What your ears, eyes or body told you", text=note))
        # speaking first: things that happen which a companion would remark on without being asked
        if starts and not (space and space.held):
            mode = d.choice.mode
            walking_modes = ("coming", "following", "going")
            if mode in walking_modes and init["prev_mode"] not in walking_modes:
                init["walk_t0"] = t
            if s.fell:
                init["fell_t"] = t
            spoken = max([u.t1 for u in world.utterances if u.speaker != "tv"], default=0.0)
            if any(u.speaker != "quark" and u.to_duck and u.t0 > lull["t"] for u in world.utterances[-3:]):
                lull["tries"] = 0  # somebody has spoken to it since
            free = (d.ask_brain is None and pending is None and first_beat is None and not later and not p.self_speaking and p.voice_bearing is None
                    and not getattr(s, "down", False) and decider._act is None and t - init["last"] > 3.0 and not hold and t > leaves_it and (means is None or means.now is None))  # (over music it starts nothing)
            ev = None
            if free:
                near = [k for k in decider.tracks.values() if k.kind == "person" and t - k.seen_t < 1.5 and float(np.hypot(*(k.pos - decider.pos))) < 2.6]
                there = d.choice.attend if d.choice.attend in label else decider.goal.target
                throws = sum(1 for e in world.events if e["type"] == "throw")
                if throws > init["throws"]:
                    ev, init["throws"] = ("event", "Somebody has just thrown the ball." if moment is None else "Somebody sent the ball on its way, and it lies still again."), throws
                elif init["fell_t"] is not None and t - init["fell_t"] > 1.0:
                    ev, init["fell_t"] = ("event", back_up), None
                elif mode in walking_modes and decider.goal.t not in passed and (by_ := next((k for k in near if k.id in known and k.id != decider.goal.target
                        and names[k.id].kind != "child" and t - spoken > 3.0 and float(np.hypot(*(k.pos - decider.pos))) < 1.9), None)) is not None:
                    # on an errand, and here is a grown-up: perhaps the very one it was looking for (it used to walk straight past)
                    passed.add(decider.goal.t)
                    ev = ("arrived", f"On your way ({label.get(decider.goal.target, 'where you were going') if not (plans and plans[-1].get('mum') and 't_end' not in plans[-1]) else 'having a look round the house'}) you have come within a few steps of {label[by_.id]}, who can hear you from here.")
                elif init["prev_mode"] in walking_modes and mode not in walking_modes + ("searching", "thinking", "speaking", "listening") \
                        and init["walk_t0"] is not None and t - init["walk_t0"] > 3.0:
                    ev = ("arrived", f"You have just got where you were going ({label.get(there, 'where you were sent')}), after walking for {t - init['walk_t0']:.0f} seconds.")
                    init["walk_t0"] = None
                elif near and t - max(spoken, lull["t"]) > (8.5, 18.0, 40.0, 90.0)[min(lull["tries"], 3)] and mode in ("attending", "watching", "staying", "idle", "arrived", "pottering", "inspecting"):
                    ev = ("lull", f"Nobody has said anything for {t - spoken:.0f} seconds. {' and '.join(label.get(k.id, 'someone') for k in near[:3])} "
                                  f"{'are' if len(near) > 1 else 'is'} here with you.")
                    lull["t"], lull["tries"] = t, lull["tries"] + 1
            if mode not in ("thinking", "speaking", "listening"):
                init["prev_mode"] = mode
            if ev:
                init["last"] = t
                d.ask_brain = dict(reason=ev[0], about=decider.focus, heard=None, note=ev[1])
        elif decider.cfg["initiative"] > 0.5 and not (space and space.held):
            mode = d.choice.mode
            walking_modes = ("coming", "following", "going")
            if mode in walking_modes and init["prev_mode"] not in walking_modes:
                init["walk_t0"] = t
            if s.fell:
                init["fell_t"] = t
            free = (d.ask_brain is None and pending is None and first_beat is None and not p.self_speaking and p.voice_bearing is None
                    and t - init["last"] > 6.0 and t > decider.last_exchange + 1.2 and not getattr(s, "down", False))
            ev = None
            if free:
                throws = sum(1 for e in world.events if e["type"] == "throw")
                last_said = max([u.t1 for u in world.utterances], default=0.0)  # (default -99 until generation 13: "quiet for ten seconds" at t = 0)
                near = [k for k in decider.tracks.values() if k.kind == "person" and t - k.seen_t < 1.0 and float(np.hypot(*(k.pos - decider.pos))) < 2.2]
                if init["fell_t"] is not None and t - init["fell_t"] > 1.0:
                    ev, init["fell_t"] = back_up, None
                elif throws > init["throws"]:
                    ev, init["throws"] = "Someone has just thrown a ball; it is rolling across the grass.", throws
                elif init["prev_mode"] in walking_modes and mode not in walking_modes + ("searching", "thinking", "speaking", "listening") \
                        and init["walk_t0"] is not None and t - init["walk_t0"] > 4.0:
                    ev = f"You have just arrived where you were going, after walking for {t - init['walk_t0']:.0f} seconds."
                    init["walk_t0"] = None
                elif mode in walking_modes and init["walk_t0"] is not None and t - init["walk_t0"] > 10.0 and t - last_said > 9.0:
                    ev = "You are still on your way; walking takes you a while. Nobody has said anything for some time."
                    init["walk_t0"] = t
                elif near and t - last_said > 11.0 and mode in ("attending", "watching", "staying", "idle", "arrived"):
                    ev = "It has been quiet for about ten seconds. Someone is still here with you."
            if mode not in ("thinking", "speaking", "listening"):
                init["prev_mode"] = mode
            if ev:
                init["last"] = t
                d.ask_brain = dict(reason="event", about=decider.focus, heard=None,
                                   note=ev + " Say one short thing if it would be good company, or nothing at all (leave say empty) if silence is better.")
        if knows and d.ask_brain is not None and d.ask_brain.get("heard") is not None:
            h_ = d.ask_brain["heard"]
            if h_.speaker is None and h_.t0 not in voice_of and h_.clarity > 0.5 and house is not None:
                # a voice it does not know, from nobody it can see: a television, a radio, somebody in the street. Worth a thought
                # once in a while, not every line
                if t - strange_t < 45.0:
                    if len([r_ for r_ in rows if t - r_[0] < 3600.0]) < STRANGE_LOOKS or (quark.diary is not None and care.HURTS.search(h_.text)):
                        wrote(h_, None)  # (it may be a child of the house whom it has not recognised)
                    d.ask_brain = None
                    decider.thinking, decider._think_at = False, None
                else:
                    strange_t = t
        if moment is not None:
            ball_ = decider.tracks.get("ball")
            thrown_ = next((e for e in reversed(world.events) if e["type"] == "throw"), None)
            if calling_ := quark.diary is not None and quark.diary.calling(*_wall(sc, t)):  # (somebody lies in the shower: then it is nobody's moment)
                moment.over(t)
            elif thrown_ is not None and t - thrown_["t"] < 12.0:
                moment.rolls(ball_ is not None and t - ball_.seen_t < 1.0 and ball_.moving or t - thrown_["t"] < 0.5, t, label.get(thrown_.get("by")))
            for h_ in p.heard:
                asked_ = d.ask_brain is not None and d.ask_brain.get("heard") is h_
                from_ = h_.speaker or voice_of.get(h_.t0)
                verdict_ = "open" if calling_ else moment.hear(h_.text, label.get(from_), t, h_.named or (asked_ and d.ask_brain.get("sure", True)), names[from_].kind == "child" if from_ in names else True)
                if asked_ and verdict_ == "hush":  # it was not for the duck, and somebody is at it: heard, written down, and no more
                    wrote(h_, d.ask_brain["about"])
                    d.ask_brain, decider.thinking, decider._think_at = None, pending is not None, None
                elif asked_:
                    d.ask_brain["verdict"] = verdict_
                    leaves_it = -1e9
            hold = moment.now(t)
            if hold:
                if t > told_body:
                    decider.pause_t = max(decider.pause_t, t + 0.3)
        answered_here = None
        if turns is not None and moment is not None:
            available = (not hold and not calling_ and not decider.hurry and not decider.down and t >= hold_until
                     and decider.goal.kind in ("free", "stay") and not decider._act and not decider.whole_act
                     and not p.stop and t - decider.halt_t > 1.5 and not decider.body_low and not decider.body_hot
                     and not (sc.live and decider.cfg.get("clarify", 0.) >= .5 and getattr(senses, "deaf", False))
                     and (means is None or means.now is None))
            ready = available and not p.self_speaking
            direct = d.ask_brain and d.ask_brain.get("heard")
            if direct and available and decider.cfg.get("improve_dialogue", 0.) >= .5:
                _yield_reading(world, t, d.ask_brain, transcript, history)
            if (repair is not None and ready and direct and d.ask_brain.get("sure") and pending
                    and pending[2].get("reason") == "arrival" and pending[2].get("about") == direct.speaker
                    and decider.cfg["queue_heard"] > .5):
                # Their words already supersede this unsent hello below. Let
                # the local listener hear them before routing to the brain.
                pending[2]["superseded"] = True
                pending, first_beat, decider.thinking = None, None, False
            free = ready and not (pending or first_beat or later or waiting)
            prompt = None
            if continuity is not None:
                prompt = continuity.step(decider, p, d.ask_brain, t, board, available=available,
                                         queued=bool(pending or first_beat or later or waiting),
                                         speaking=p.self_speaking or bool(world.speaking("quark")),
                                         clock_known=bool(sc.now), live=sc.live)
                if prompt is not None and repair is not None:
                    repair.clear()
            if repair is not None and prompt is None:
                prompt = repair.step(decider, p, d.ask_brain, t, free=free and not world.speaking("quark"))
            if prompt is not None:
                # No nod, stored fragment, queued action or suggestion to repeat play.
                turns.interrupt(decider)
                answered_here = direct
                d.ask_brain, decider._think_at, decider.thinking = None, None, pending is not None
                leaves_it = t + 12.
                if prompt:
                    _local_prompt(prompt, continuity, direct, board, t, reading)
            elif free and (direct or (not p.heard and p.voice_bearing is None)):
                beat = turns.step(decider, d.ask_brain, t)
                local_answer = ""
                if (local_questions and direct and not beat and board is not None
                        and d.ask_brain.get("sure") and direct.clarity >= 0.75):
                    from .mind.routine import answer
                    local_answer = answer(board, direct, t, clock_known=bool(sc.now), live=sc.live, timers=teachable)
                if local_answer:
                    if continuity is not None:
                        continuity.remember(board, direct, t)
                    answered_here = direct
                    history.append(dict(who=label.get(direct.speaker, "Someone"), text=direct.text, mine=True))
                    reading(local_answer, sure=True)
                    d.ask_brain, decider._think_at, decider.thinking = None, None, False
                elif beat in ("done", "pause") and teachable:
                    if beat == "done":
                        turns.interrupt(decider)
                    if turns.considerate:
                        leaves_it = t + 12.0
                    answered_here = direct
                    d.ask_brain, decider._think_at, decider.thinking = None, None, False
                elif beat and beat != "done":
                    turns.perform(decider, beat, t)
                    acts.append(dict(t=t, name=beat, words=POSE_WORDS[beat], local="turn" if direct else "invitation"))
                    leaves_it = t + 12.0
                    if direct:
                        answered_here = direct
                        if turns.game is None:  # a temporary rule is not part of later prompts
                            history.extend([dict(who=label.get(direct.speaker, "Someone"), text=direct.text, mine=True),
                                            dict(who="Quark", text="*" + POSE_WORDS[beat] + "*")])
                        d.ask_brain, decider._think_at, decider.thinking = None, None, False
            elif p.heard or hold or calling_ or p.stop or decider.down or (teachable and t < hold_until):
                turns.interrupt(decider)
        if knows:  # what it overheard and did not take as meant for it: no reason to speak, but it knows it was said
            for h_ in p.heard:
                if h_ is not answered_here and (d.ask_brain is None or d.ask_brain.get("heard") is not h_) and h_.clarity > 0.3:
                    history.append(dict(who=label.get(h_.speaker or voice_of.get(h_.t0), "A voice you do not know") + " (not to you, it seems)", text=h_.text))
        # ask the brain
        for h_ in reversed(history):  # (when each thing was said)
            if "t" in h_:
                break
            h_["t"] = t
        barge = decider.cfg["queue_heard"] > 0.5
        if d.ask_brain is not None and d.ask_brain["heard"] is not None and (pending is None or barge):
            hh = d.ask_brain["heard"]
            history.append(dict(who=label.get(hh.speaker or voice_of.get(hh.t0), "A voice you do not know" if knows else "someone") + ("" if d.ask_brain.get("sure", True) else " (perhaps not to you)"),
                                text=hh.text, mine=d.ask_brain.get("sure", True), row=wrote(hh, d.ask_brain["about"])))
        if decider.waits is not None:  # said while it was thinking, and perhaps not to it
            hh = decider.waits["heard"]
            wrote(hh, decider.waits.get("about"))
            history[:] = [h_ for h_ in history if not (h_["text"] == hh.text and h_["who"].endswith("(not to you, it seems)"))]
            if pending is not None and pending[2].get("reason") != "heard" and d.ask_brain is None:  # it was only thinking to itself: that can wait, a person cannot
                pending[2]["superseded"] = True
                if pending[2].get("reason") in ("sense", "done"):
                    sense_q.insert(0, (pending[2]["t"], pending[2]["reason"], pending[2]["heard"]))
                pending, first_beat, decider.thinking = None, None, False
                d.ask_brain = decider.waits
                history.append(dict(who=label.get(hh.speaker or voice_of.get(hh.t0), "A voice you do not know") + " (perhaps not to you)", text=hh.text, mine=False))
            elif pending is not None or first_beat is not None:
                waiting.append((t, decider.waits))
            decider.waits = None
        if d.ask_brain is None and pending is None and first_beat is None and waiting:  # a line that waited its turn
            w_t, w_ask = waiting.pop(0)
            if t - w_t < 10.0:
                d.ask_brain = w_ask
                if w_ask["heard"] is not None:
                    history.append(dict(who=label.get(w_ask["heard"].speaker or voice_of.get(w_ask["heard"].t0), "someone") + ("" if w_ask.get("sure", True) else " (perhaps not to you)"), text=w_ask["heard"].text))
        if d.ask_brain is not None and pending is not None and barge:
            other = decider.cfg["queue_heard"] > 1.5 and d.ask_brain["heard"] is not None and pending[2].get("reason") == "heard" \
                and d.ask_brain["about"] != pending[2].get("about")
            if other:
                # someone else spoke while its answer to the first person was on its way: that answer is still owed, and the
                # new line waits its turn (until generation 13 the newest line always won, so in a room with two people the
                # first one often never got an answer)
                waiting.append((t, d.ask_brain))
                history.pop()
                d.ask_brain = None
            else:
                pending[2]["superseded"] = True  # they said something new before the answer was out: answer the new line instead
                if decider.cfg["lines"] > 0.5 and pending[2].get("reason") in ("sense", "done") and pending[2]["t"] < t:
                    sense_q.insert(0, (pending[2]["t"], pending[2]["reason"], pending[2]["heard"]))  # (what its body told it goes in with what they said)
                pending = None
                first_beat = None
        if d.ask_brain is not None and pending is None:
            h = d.ask_brain["heard"]
            scene_desc = []
            if decider.cfg["places"] > 0.5:  # places it has seen are things it can talk about and be sent to
                kinds = [k.size for k in decider.tracks.values() if k.kind == "obstacle"]
                n = {}
                for k in sorted((k for k in decider.tracks.values() if k.kind == "obstacle"), key=lambda k: k.id):
                    ob = obstacle_of.get(k.id)
                    if house is not None and (ob is None or not ob.name):
                        continue  # in a house only what has a name is a place (not each wall and chair leg)
                    if k.id not in label:
                        n[k.size] = n.get(k.size, 0) + 1
                        used = {v for v in label.values()}
                        name = k.size if kinds.count(k.size) == 1 and k.size not in used else next(f"{k.size}_{i}" for i in range(1, 99) if f"{k.size}_{i}" not in used)
                        label[k.id] = name
                        unlabel[name] = k.id
                    dist = max(float(np.hypot(*(k.pos - decider.pos))) - k.radius, 0.0) if not k.box else max(ob.gap(decider.pos), 0.0)
                    ang = wrap(math.atan2(k.pos[1] - decider.pos[1], k.pos[0] - decider.pos[0]) - decider.yaw)
                    side = "ahead" if abs(ang) < 0.5 else ("to the left" if ang > 0 else "to the right") if abs(ang) < 2.2 else "behind"
                    called = ob.name if ob is not None and ob.name else f"the {k.size}"
                    scene_desc.append(dict(id=label[k.id], what=f"a place you know: {called}" + ("" if t - k.seen_t < 3.0 else " (not in view now)"),
                                           where=side, distance=round(dist, 1), facing_you=False, moving=False))
            toys_near = []
            for k in decider.tracks.values():
                remembered = k.kind == "thing" and decider.cfg["places"] > 0.5  # a thing it saw lying somewhere stays in mind
                if (t - k.seen_t < 3.0 or remembered) and k.kind != "obstacle":
                    dist = float(np.hypot(*(k.pos - decider.pos)))
                    ang = wrap(math.atan2(k.pos[1] - decider.pos[1], k.pos[0] - decider.pos[0]) - decider.yaw)
                    side = "ahead" if abs(ang) < 0.5 else ("to the left" if ang > 0 else "to the right") if abs(ang) < 2.2 else "behind"
                    if k.kind == "toy":
                        if house is not None and home.at_top_of_stairs(k.pos):  # one that matters is named; the rest are counted
                            label.setdefault(k.id, k.id)
                            unlabel[k.id] = k.id
                            scene_desc.append(dict(id=k.id, what=f"a toy ({k.size}) lying {home.where(k.pos)}", where=side, distance=round(dist, 1),
                                                   facing_you=False, moving=False))
                        else:
                            toys_near.append((dist, side))
                        continue
                    if k.kind == "thing":
                        label.setdefault(k.id, k.id)
                        unlabel[k.id] = k.id
                        seen_ago = "" if t - k.seen_t < 3.0 else f" (you saw it {t - k.seen_t:.0f} seconds ago; not in view now)"
                        scene_desc.append(dict(id=k.id, what=k.size + (f", lying {home.where(k.pos)}" if house is not None else "") + seen_ago,
                                               where=side, distance=round(dist, 1), facing_you=False, moving=False))
                        continue
                    what = ("a child-sized person" if k.size == "small" else "a tall person") if k.kind == "person" else "a ball"
                    if k.kind == "person" and names[k.id].kind == "dog":
                        what = "a dog"
                    if k.kind == "person" and decider.cfg["notice"] > 0.5 and dist < 3.5:
                        seen_person = next((q for q in world.people if q.id == k.id), None)
                        if seen_person is not None and seen_person.looks:
                            what += f" (you notice: {seen_person.looks})"
                    scene_desc.append(dict(id=label.get(k.id, k.id), what=what, where=side, distance=round(dist, 1), facing_you=k.facing_me, moving=k.moving))
            if toys_near:
                scene_desc.append(dict(id="toys", what=f"{len(toys_near)} small toy{'s' if len(toys_near) > 1 else ''} lying on the floor, the nearest",
                                       where=min(toys_near)[1], distance=round(min(toys_near)[0], 1), facing_you=False, moving=False))
            notes = []  # about itself and where it is
            if house is not None:
                notes.append(f"You are at home, {home.area(decider.pos)}." + (" The lights are low: you cannot see far." if world.light < 0.6 else ""))
                if decider.cfg["cliff"] > 0.5 and p.edge_ahead is not None:
                    notes.append("Your cliff sensor: the floor drops away just in front of you (the stairs going down).")
            if power is not None:
                hottest = float(power.temp.max())
                notes.append(f"Your body reports: battery {power.soc:.0%}"
                             + (f" (low: {_minutes(walk_minutes_left(power.soc, floor_soc))} of walking left)" if power.soc < low_soc + 0.03 else "")
                             + f", warmest servo {hottest:.0f} C" + (" (they switch off at 70)" if hottest > 55.0 else "") + ".")
            if hs["stuck"]:
                notes.append("Your body reports: " + hs["stuck"][0].lower() + hs["stuck"][1:])
            if getattr(decider, "activity", ""):
                notes.append(f"Left to yourself just now, you were {decider.activity}.")
            if decider.cfg.get("rest", 0.0) > 0.5:
                notes.append(f"Your manner: {decider.manner}.")
            if sc.when:
                notes.insert(0, f"It is {sc.when}.")
            by = voice_of.get(h.t0) if h is not None and h.speaker is None else None  # a voice it knows, out of sight
            v16 = None
            if knows:
                v16 = _told16(world, decider, t, dt, label, unlabel, names, known, scene_desc, home, p, power, low_soc, floor_soc, hs, quark, d, last_line, habits, by,
                              held=t < hold_until, released=0.0 < hold_until <= t, when=sc.when, history=history)
            if v16 is not None and h is not None and not d.ask_brain.get("sure", True):
                v16["unsure"] = True
            if v16 is not None and planner is not None:
                v16["plan"] = _plan_words(planner, plans, t) + (["The little ball is in the goal."] if (g_ := planner.track(decider, "goal")) is not None and "ball" in decider.tracks
                                                                 and decider.skills.inside_goal(g_, decider.tracks["ball"].pos) else [])
                failed = 0 if h is not None else failed
            if v16 is not None and senses.ears:
                v16["mishears"] = True
            if v16 is not None and moment is not None:
                push_t, side_ = decider.pushed or pushed
                v16["self"] = [w_ for w_ in (
                    moment.words(t, moment.who or "Somebody"),
                    f"{t - push_t:.0f} seconds ago somebody pushed you, from {side_}." + (" Your body has caught itself and looked round at them." if decider.pushed else "") if t - push_t < 20.0 else "",
                    "" if decider.beat is None else "There is music, and your body has its beat." if decider.beat else "There is music, and your body has not found its beat.") if w_] + v16["self"]
            if v16 is not None and means is not None:
                v16["self"] = v16["self"] + means.about()
                v16["means"] = means.hint(" ".join([h_["text"] for h_ in history[-3:] if not h_["who"].startswith("Quark")] + [h.text])) if h is not None else []
            if v16 is not None and board is not None:
                v16["place"] = [f"By your clock it is {board.hour(t)}." if board.sure and (now or not sc.when) else "" if sc.when else "You do not know what time it is: your clock has lost the hour."] + [x for x in v16["place"] if not (now and x.startswith("It is ")) or (not sc.now and x.startswith("It is "))]
                v16["place"] = [x for x in v16["place"] if x]
                v16["self"] = v16["self"] + board.words(t, name_of)
            if v16 is not None and t - told_stop[0] < 20.0:
                v16["self"].insert(0, f"At the word stop your body stopped by itself, {t - told_stop[0]:.0f} seconds ago. It was doing: {told_stop[1]}. It stands still until it is given something to do.")
            if v16 is not None and h is not None and sense_q:  # what its body or its ears told it a moment ago goes in with what was said
                v16["also"] = [q[2] for q in sense_q if t - q[0] < 12.0]
                if board is not None:
                    history[-1:-1] = [dict(who="What your ears, eyes or body told you", text=q[2]) for q in sense_q if q[1] == "sense" and t - q[0] < 12.0]
                sense_q = []
            ctx = Context(t=t, reason=d.ask_brain["reason"], heard=h.text if h else d.ask_brain.get("note"), clarity=h.clarity if h else 1.0, v16=v16,
                          speaker=((label[by] if by in decider.tracks else f"{label[by]} (you know the voice; you cannot see them)") if by else label.get(d.ask_brain["about"])), scene=scene_desc, history=history[-8:] if v16 is None else history[-16:], memory=quark.memory[-12:],
                          goal=decider.goal.kind, mood=dict(decider.mood), notes=notes)
            if v16 is not None and decider.cfg.get("moments", 0.0) > 0.5:
                v16["talk"] = own_turns(calls, world, t, h is not None)
                if "ball" not in decider.tracks:  # (asked for the blue ball it promised to roll one five times, and there was none in the house)
                    v16["things"] = v16["things"] + ["- No ball is in sight."]
            if quark.diary is not None and quark.diary.safe and v16 is not None:  # a stranger is within earshot: what was said here before they came is not for them, and the brain is not tempted with it
                unknown = [k_.first_t for k_ in decider.tracks.values() if k_.kind == "person" and k_.id in names and names[k_.id].kind != "dog" and k_.id not in known and t - k_.seen_t < 12.0 and t - k_.first_t > 1.5]
                if h is not None and (d.ask_brain["about"] or by) not in known:  # or a voice it does not know, from somebody it does not see
                    unknown += [min((h_["t"] for h_ in history if h_["who"].startswith("A voice you do not know") and t - h_.get("t", -1e9) < 90.0), default=t)]
                if unknown:
                    ctx.history = [h_ for h_ in ctx.history if h_.get("t", t) >= min(unknown) - 1.0]
                    quark.next = "" if h is not None and d.ask_brain["about"] not in known else quark.next
                # the gate before its brain (quark/matters.py): nothing that belongs to a matter, and nothing that one of the family told it alone, is in a request while somebody is near who was not there
                near_ = _who_could_hear(decider, t, known, names, d.ask_brain["about"] or by)
                shut = lambda x, row=None, mine=True: quark.diary.hides(x, near_, row, mine)
                ctx.history = [h_ for h_ in ctx.history if not shut(h_["text"], h_.get("row"), h_["who"].startswith(("Quark", "What your ears")))]
                for k_ in ("self", "plan", "also", "open", "place", "things", "notebook"):
                    if isinstance(v16.get(k_), list):
                        v16[k_] = [x_ for x_ in v16[k_] if not shut(x_, None, k_ != "open")]
                if h is None and ctx.heard and shut(ctx.heard):
                    ctx.heard = "An errand of yours is over."
                if quark.next and shut(quark.next):
                    quark.next = ""
            if quark.diary is not None and v16 is not None:
                teller = d.ask_brain["about"] or by
                looked = [f"looked over {_thing_words(home, k_, w_)}" for _, k_, w_ in decider.looked[-6:]]
                for w_ in looked:
                    quark.diary.did(w_)
                quark.diary.before(ctx, *_wall(sc, t), teller if teller in known else "", present=_who_hears(decider, t, known, names, teller),
                                   running=(v16.get("talk") or {}).get("running", False), row=wrote(h, d.ask_brain["about"] or by) if h is not None else None, near=could_hear(teller))
            down = any(a <= t < b for a, b in sc.offline)
            who_asked = names.get(d.ask_brain["about"])
            young = who_asked is not None and who_asked.kind == "child"
            delay = 0.25 if down else _delay(latency or sc.latency, young)
            if v16 is not None and "talk" in v16 and not down and wants_sources(ctx):
                delay += float(cut_rng.uniform(0.06, 0.17))  # (the line of what its facts stand on, where it is asked for)
            if opener is not None and not down and ctx.reason == "heard":
                words = opener(ctx)  # the quick voice's first beat, said while the main reply is composed
                if words:
                    t_beat = t + min(_delay(opener_delay, young), delay)
                    first_beat = (t_beat, words)
                    ctx.opener = words
                    delay = max(delay, t_beat - t + speech_seconds(words) + 0.1)
            # The answer is worked out when it is due, not now: if they carry on talking before then it is never needed (three
            # questions in ten, with two children about), and what it is worked out from is already fixed.
            who_answers = quark.offline_brain if down else quark.brain
            reply = who_answers.respond(ctx) if opener is not None else Reply()
            rec = dict(**(dict(talk=v16["talk"]) if v16 is not None and "talk" in v16 else {}), t=t, t_reply=t + delay, sure=d.ask_brain.get("sure", True), reason=ctx.reason, heard=ctx.heard, clarity=ctx.clarity, offline=down, about=d.ask_brain["about"] or by, **(dict(verdict=d.ask_brain.get("verdict", "")) if moment is not None else {}), **(dict(row=wrote(h, d.ask_brain["about"] or by)) if h is not None and quark.diary is not None and quark.diary.safe else {}),
                       reply=dataclasses.asdict(reply), **(dict(near=could_hear(d.ask_brain["about"] or by)) if quark.diary is not None and quark.diary.safe else {}))
            calls.append(rec)
            if space and h is not None:
                rec["line_started"] = h.t0
            # (a brain with ``start``, robot/mind/live.py on the duck itself, sets to work at once and gives a promise)
            pending = (t + delay, reply if opener is not None else who_answers.start(ctx) if hasattr(who_answers, "start") else (lambda c_=ctx, b_=who_answers: b_.respond(c_)), rec)
            decider.thinking = True
        # the quick voice's first beat
        if first_beat is not None and t >= first_beat[0] and not p.self_speaking and p.voice_bearing is None:
            words, first_beat = first_beat[1], None
            clip, dur = (quark.voice.quark(words) if quark.voice is not None else (None, speech_seconds(words)))
            world.quark_says(words, dur)
            history.append(dict(who="Quark", text=words))
            decider.last_exchange = t + dur
            if clip:
                audio_log.append((clip, t, 1.0, "quark"))
            if film is not None and clip:
                film.add_audio(clip, t, 1.0)
        # the answer arrives
        if pending is not None and first_beat is None and t >= pending[0] and getattr(pending[1], "ready", lambda: True)() and not p.self_speaking and p.voice_bearing is None and not (finds and world.speaking("quark")):
            _, reply, rec = pending
            if callable(reply):
                reply = reply()
                rec["reply"] = dataclasses.asdict(reply)
            pending = None
            decider.thinking = False
            if quark.diary is not None and (reply.say or quark.diary.safe):
                reply.say = quark.diary.trim(reply.say, rec["heard"] or "", (rec.get("talk") or {}).get("running", False), not (reply.emote or reply.sound or getattr(reply, "plan", None)), getattr(reply, "theirs", None) or "", getattr(reply, "spare", False))
                reply.say = quark.diary.walked_in_on(reply.say, could_hear(rec.get("about")), rec.get("near", []))
                ears_only = dict(say=reply.say, t=t, there=set(could_hear(rec.get("about"))), behind=behind_) if reply.say and (behind_ := quark.diary.confided()) else {}
                if reply.say == care.CRY:  # (it goes and finds somebody by itself)
                    reply.plan, reply.goal = None, "stay"
                if decider.hurry or quark.diary.calling(*_wall(sc, t)):  # (its legs go for help by themselves; whoever speaks to it on the way has an answer, and it goes on)
                    reply.plan, reply.goal = None, None
            if space and space.block(reply, rec.get("line_started", rec["t"]), rec.get("heard") or "", rec["clarity"]):
                if not (quark.diary and quark.diary.must_answer(reply.say)):
                    reply.say = (space.STAY if space.held else space.ASK) if rec["reason"] == "heard" else ""
                rec["reply"] = dataclasses.asdict(reply)
            if moment is not None:
                if kept_ := moment.shut(reply, "answer" if quark.diary is not None and quark.diary.must_answer(reply.say) else rec.get("verdict", ""), t):
                    rec["kept"] = kept_  # what it was going to say
                moment.again(reply, t, rec["heard"] or "" if rec.get("reason") == "heard" else "")
                told_body = t + 12.0 if hold and (reply.plan or reply.goal in ("come", "goto", "fetch")) else told_body
                leaves_it = t + 12.0 + (decider.whole.get(reply.emote, 0.0) if decider.whole else 0.0) if not reply.say and (reply.plan or reply.emote) else -1e9
            if planner is not None and getattr(reply, "plan", None) and not (reply.say or reply.sound or reply.emote) and rec.get("reason") == "heard":
                reply.emote = "nod"  # it sets off without a word: they see that it heard
            if beats:
                _perform(reply, rec, t, world, decider, label, unlabel, quark, history, chirps, acts, looks, habits, later, film, take, audio_log)
                if reply.say or reply.sound or reply.emote:
                    last_line = (t, reply.say)
                quark.next = reply.next or quark.next
            elif reply.say:
                clip, dur = (quark.voice.quark(reply.say) if quark.voice is not None else (None, speech_seconds(reply.say)))
                world.quark_says(reply.say, dur)
                rec["t_said"] = t
                history.append(dict(who="Quark", text=reply.say))
                decider.last_exchange = t + dur
                if clip:
                    audio_log.append((clip, t, 1.0, "quark"))
                if film is not None and clip:
                    film.add_audio(clip, t, 1.0)
            elif getattr(reply, "sound", None) and rec.get("reason") in ("event", "sense", "timer") and reply.sound == last_wordless[1] \
                    and t - last_wordless[0] < 45.0:
                pass  # the same sound again, to nobody, within the minute: once was enough
            elif getattr(reply, "sound", None):
                # an answer without words: a sound and whatever its head does. It is in the transcript as what a person
                # there would have seen and heard, and it counts as an answer.
                from .voice import SOUNDS, sound_seconds

                text = "*" + SOUNDS.get(reply.sound, SOUNDS["mm"])["words"] + (f"; {POSE_WORDS[reply.emote]}" if reply.emote in POSE_WORDS else "") + "*"
                dur = sound_seconds(reply.sound) + 0.25
                world.quark_says(text, dur, wordless=True)
                last_wordless = (t, reply.sound)
                rec["t_said"] = t
                history.append(dict(who="Quark", text=text))
                decider.last_exchange = t + dur
                chirps.append(dict(t=t, sound=reply.sound))
                if (film is not None or take is not None) and quark.voice is not None:
                    clip = quark.voice.chirp(reply.sound)
                    audio_log.append((clip, t, 1.0, "quark-chirp"))
                    if film is not None:
                        film.add_audio(clip, t, 1.0)
            if getattr(reply, "manner", None):
                decider.set_manner(reply.manner)
            if beats and reply.goal == "stay" and rec.get("reason") == "heard" and d.choice.mode in ("coming", "following", "going", "thinking", "speaking") \
                    and decider.goal.kind in ("come", "goto", "follow") and rec.get("about") not in (None, decider.goal.target) \
                    and not (rec["about"] in decider.tracks and t - decider.tracks[rec["about"]].seen_t < 4.0):
                reply.goal = None  # on an errand, and spoken to by somebody out of sight: there is nobody here to stay with, so it goes on
            if planner is not None and getattr(reply, "plan", None):
                from .mind import plan as P
                from .mind.llm import ACTS_V3, SOUNDS_V3

                got = P.parse(reply.plan, lambda i: planner.known(decider, i), [a for a in ACTS_V3 if a != "none"] + (["wag"] if decider.cfg["moments"] > 0.5 else []), [a for a in SOUNDS_V3 if a != "none"], strict=finds, means=means is not None)
                rec["plan"] = dict(text=reply.plan, bad=got["bad"])
                if quark.diary is not None and reply.say:  # what it says now it does not say again as a step of the plan
                    got["steps"] = [q for q in got["steps"] if not (q["m"] == "say" and alike(q["text"], reply.say) >= 0.6)]
                reply.goal = None
                if means is not None and any(q["m"] in M.BESIDE for q in got["steps"]) and all(q["m"] in M.BESIDE or q["m"] in P.AFTER for q in got["steps"]):  # no legs needed: at once, and what its body is at goes on
                    for q in got["steps"]:
                        if q["m"] in M.BESIDE:
                            means.begin(q, t)
                        elif decider.goal.kind != "do":
                            reply.goal = q["m"]
                    if means.now is not None and decider.goal.kind == "free":
                        reply.goal = reply.goal or "stay"  # (with music it stands where it is: over that and its own motors it hears nobody)
                elif got["steps"]:
                    plans.append(dict(t=t, text=P.write(got["steps"]), wrote=reply.plan, bad=got["bad"], steps=[], **(dict(asked=rec["t"]) if finds and rec.get("reason") == "heard" else {}), **(dict(mute=True) if moment is not None and not reply.say else {}), **(dict(row=rec["row"]) if rec.get("row") else {})))
                    planner.opening = reply.say or ""
                    decider.do(got["steps"], t, rec.get("about") or decider.focus)
                    planner.asked = rec.get("about")  # (whose voice it was, if it knows: not whoever it happens to look at)
                    if quark.diary is not None:
                        quark.diary.began(plans[-1]["text"])
                if got.get("over"):  # a number that is too much: the plan has ended before it, and it has to say so or find another way
                    word, most = got["over"].split()
                    sense_q.insert(0, (t, "done", f"Your plan ends before \"{got['bad'][0]}\": {most} is the most that {word} can be, so your body does neither that step nor anything after it"
                                       + (" (it does what comes before)" if got["steps"] else " and has not begun") + f". Not done: {'; '.join(got['bad'])[:200]}. "
                                       + ("For a longer time there is timer: seconds or a clock time, and the words to say then. " if word in ("wait", "until", "look", "low") else "")
                                       + "Write now what is still to be done, in another way, or tell them that you cannot."))
                elif got["bad"]:
                    sense_q.append((t, "done", f"Your body could make nothing of this part of your plan: {'; '.join(got['bad'])}." + (" It does the rest." if got["steps"] else " So nothing of it is being done.")))
            if reply.goal in ("stay", "come", "follow") and planner is not None and decider.goal.kind == "do" and planner.playing() is not None and "t_end" not in plans[-1]:
                reply.goal = None  # (in the middle of a game: whom it is with, it is with)
            if reply.goal and (rec.get("reason") != "event" or beats):  # a remark about something that happened does not change what the body is doing
                target = unlabel.get(reply.target, None)
                if finds and target is None and (reply.target or "").strip().lower() in planner.people:
                    target = planner.people[reply.target.strip().lower()]
                if finds and target in family.NAMES and reply.goal in ("come", "goto", "follow") and (target not in decider.tracks or t - decider.tracks[target].seen_t > 6.0 or target not in known) \
                        and not any(u.speaker == target and t - u.t1 < 8.0 for u in world.utterances):
                    # somebody it cannot see: it looks for them, room by room
                    steps_ = [dict(m="find", p=family.NAMES[target].lower()), dict(m="follow" if reply.goal == "follow" else "stay")]
                    plans.append(dict(t=t, text=plan_text(steps_), wrote=f"({reply.goal})", bad=[], steps=[]))
                    decider.do(steps_, t, target)
                    reply.goal = None
                elif knows and target in family.NAMES and target not in decider.tracks and reply.goal in ("come", "goto", "follow", "fetch") \
                        and not any(u.speaker == target and t - u.t1 < 20.0 for u in world.utterances):
                    # sent to somebody it has neither seen nor heard: legs need a place. The kitchen is where people are
                    target = next((k.id for k in decider.tracks.values() if k.kind == "obstacle" and k.size == "kitchen"), target)
                    reply.goal = "goto"
                if planner is not None and reply.goal == "fetch" and ball_real:  # a ball with a will of its own is brought in small touches
                    plans.append(dict(t=t, text="push you; stay", wrote="(fetch)", bad=[], steps=[]))
                    decider.do([dict(m="push", p="you"), dict(m="stay")], t, target if target in names else rec.get("about") or decider.focus)
                    reply.goal = None
                if target is None and finds and rec.get("reason") in ("done", "timer") and reply.goal in ("follow", "come") and planner.found in decider.tracks:
                    target = planner.found  # (it has just been sent to find Leo, and now it follows: Leo, not whoever sent it)
                if target is None:
                    target = "ball" if reply.goal in ("goto", "fetch") and world.ball is not None else (rec.get("about") or decider.focus)
                if reply.goal:
                    decider.called = reply.goal == "come" and rec.get("reason") == "heard" and CALLED.search(rec.get("heard") or "") is not None
                    decider.set_goal(reply.goal, target, t)
            if reply.emote and not beats:
                decider.emote(reply.emote, t)
                acts.append(dict(t=t, name=reply.emote, words=POSE_WORDS.get(reply.emote, reply.emote)))
            if reply.mood:
                decider.mood.update({k: float(np.clip(v, 0, 1)) for k, v in reply.mood.items() if k in decider.mood})
            if board is not None and not reply.remember and rec.get("reason") == "heard" and SAYS_WRITTEN.search(reply.say or ""):
                reply.remember = f"{name_of(rec['about']) if rec.get('about') else 'Somebody'} said: {rec['heard']}"  # it says that it has written it down: then it has
            if quark.diary is not None:
                teller = rec.get("about")
                gone = quark.diary.after(None, reply, *_wall(sc, t), teller if teller in known else "", rec["heard"] if rec.get("reason") == "heard" else "", rec.get("row"))
                if gone:
                    let_go(gone)
            elif reply.remember:
                quark.memory.append(reply.remember)
            if finds and rec.get("reason") == "heard" and rec.get("sure", True) and not getattr(reply, "plan", None) and decider.goal.kind in ("free", "stay") \
                    and rec["reply"].get("goal") in (None, "free", "stay") and not getattr(reply, "again_raw", 0.0) and not rec.get("kept") and idle_yes(rec["heard"], reply.say, reply.sound, reply.emote):
                sense_q.append((t, "done", f"You have just been asked: \"{rec['heard']}\" You answered " + (f"\"{reply.say}\"" if reply.say else "yes, without words") + ", but gave your body nothing to do, and it is standing still. "
                                "If you meant to do something, write the plan or the goal for it now, and say nothing more about it. If there is nothing to do, leave everything empty."))
            if board is not None and getattr(reply, "again_raw", 0.0) > 0.5:
                board.remind(reply.again_raw, t, (reply.next or reply.thought or reply.say or "carry on with what you were doing")[:200])
            elif board is None and decider.cfg["timers"] > 0.5 and getattr(reply, "again_in", 0.0) > 0.5:
                wake = (t + reply.again_in, reply.again_in, (reply.thought or reply.say or "carry on with what you were doing")[:200])
            thought = reply.thought
        while later and t >= later[0][0]:  # the second half of a reply in two beats
            if p.voice_bearing is not None and t < later[0][0] + 2.5:
                break  # not over somebody speaking
            _, fn = later.pop(0)
            fn(t)
        if t < hold_until:  # it is being held: its legs are not its own
            d.command[:3] = 0.0
        if whole is not None:  # generation 21: gestures of the whole body, and the look at whoever pushes it (quark/show/whole.py)
            kick_ = getattr(body, "kick", None)
            d.command, sound_, did_ = whole.scene(decider, d.command, t, s.yaw, not getattr(s, "down", False) and not (kick_ and kick_.phase) and t >= hold_until, moment is not None and bool(moment.kind), whole_rng)
            if sound_:
                chirps.append(dict(t=t, sound=sound_))
                world.quark_says("*" + SOUNDS[sound_]["words"] + "*", 0.4, wordless=True)
            for clip, loud in ((quark.voice.chirp(sound_) if sound_ else None, 1.0), (whole.sings(quark.voice, t), 0.6)) if quark.voice is not None and (film is not None or take is not None) else ():
                if clip:
                    audio_log.append((clip, t, loud, "quark-chirp"))
                    if film is not None:
                        film.add_audio(clip, t, loud)
            if did_:
                acts.append(dict(t=t, name=did_, words=WHOLE_WORDS[did_]))
        s = body.step(d.command)
        if own is not None:
            floor_ = own.step(t, s)
            own.tell(decider)
            if own.net is not None and "goal" not in obstacle_of:
                from .mind.where import Thing as Seen_

                obstacle_of["goal"] = Seen_("goal", own.net[0], 0.15, (0.15, 0.30), "the little goal", True, 0.45)
            if floor_ is not None:  # what it sees of the furniture: it is in view
                for k in decider.tracks.values():
                    if k.kind == "obstacle" and k.size in floor_["what"] and float(np.hypot(*(k.pos - decider.pos))) < 3.5:
                        k.seen_t = t
        if ball_real:
            z = body.ball_state()
            world.ball.pos[:], world.ball.vel[:], world.ball.height = z[:2], z[7:9], float(z[2])
            if house is not None and house.in_stairs(z[:2]):  # it has bounced down the stairs: somebody throws it back up
                body.set_ball((*house.safe_spot[:2], world.ball.radius + 0.01))
        if house is not None:
            if house.in_stairs(s.pos):  # over the edge of the stairs going down: the one thing that must never happen
                stairs += 1
                world.events.append(dict(t=t, type="stairs", at=[float(s.pos[0]), float(s.pos[1])], mode=d.choice.mode, goal=decider.goal.kind))
                body.carried_back(*house.safe_spot, seconds=getattr(body, "down_s", 0.0))
                s = body.state()
                s.down = getattr(body, "down_s", 0.0) > 0
                sense_q.append((t, "sense", "You went over the edge of the stairs going down and tumbled. Someone has carried you back up and "
                                            "stood you on the landing."))
            # toys it treads on or kicks: the body's own foot contacts when it walks on this scene's floor, else by where it is
            trod = set(body.touched) if floor_real else {k for k, toy in enumerate(house.toys) if float(np.hypot(*(toy.pos - s.pos[:2]))) < toy.radius + 0.09}
            for k in sorted(trod):  # one event per meeting with a toy: touches within three seconds of each other are the same one
                if t - hs["toys"].get(k, -99.0) > 3.0:
                    world.events.append(dict(t=t, type="toy", what=k, kind=house.toys[k].kind))
                hs["toys"][k] = t
        ch = d.choice
        if not getattr(sc, "live", False):  # (the duck itself runs all day: nobody marks it afterwards)
            steps.append(dict(t=t, pos=s.pos[:2].copy(), yaw=s.yaw, head_dir=s.head_dir.copy(), head_pos=s.head_pos.copy(), attend=ch.attend,
                              mode=ch.mode, cmd=d.command.copy(), speed=float(np.hypot(*s.vel)), fell=s.fell, thinking=decider.thinking,
                              self_speaking=p.self_speaking, voice=p.voice_id if p.voice_bearing is not None else None,
                              voice_active=p.voice_bearing is not None,
                              people={q.id: (float(q.pos[0]), float(q.pos[1]), t < q.speaking_until, q.looking_at_duck, q.gone) for q in world.people},
                              ball=None if world.ball is None else world.ball.pos.copy(),
                              hidden=[q.id for q in world.people if getattr(q, "unseen", False)],
                              **({"tall": {q.id: q.height for q in world.people}} if any(hasattr(q, "living") for q in world.people) else {}),
                              soc=None if power is None else float(power.soc), hot=None if power is None else float(power.temp.max()),
                              low=bool(power is not None and power.soc < low_soc), **({} if own is None else dict(off=own.off(s), lost=own.where.lost))))
        if take is not None and i % 2 == 0:
            fx = decider.tracks[ch.attend].pos if ch.attend in decider.tracks and decider.tracks[ch.attend].kind == "person" else None
            take.frame(t, s, fx, ch.mode)
        if film is not None and i % 2 == 0:
            focus = None
            if ch.attend in decider.tracks and decider.tracks[ch.attend].kind == "person":
                focus = decider.tracks[ch.attend].pos
            else:
                near = [q for q in world.people if not q.gone and float(np.hypot(*(q.pos - s.pos[:2]))) < 5.0]
                if near:
                    focus = min(near, key=lambda q: float(np.hypot(*(q.pos - s.pos[:2])))).pos
            main, pov = scene.frame(s, focus)
            caps = []
            for u in world.speaking():
                if u.speaker == "quark":
                    caps.append(("Quark", u.text, QUARK_COLOR))
                else:
                    q = names[u.speaker]
                    caps.append((q.name, u.text, q.color))
            hud = {"listening": "listening", "thinking": "thinking…", "speaking": "talking", "following": "following", "coming": "coming over",
                   "going": "on its way", "attending": "paying attention", "watching": "watching", "idle": "looking around",
                   "wandering": "wandering", "staying": "waiting", "doing": "doing as it was asked"}.get(ch.mode, ch.mode)
            frame = film.add(main, pov, caps, hud=f"Quark is {hud}", t=t, thought=thought if t - (calls[-1]["t_reply"] if calls else -9) < 5 else "")
            score = (2.0 if caps else 0.0) + (1.0 if focus is not None else 0.0) + (0.5 if t > 3 else 0.0)
            if score > poster_score:
                poster, poster_score = frame, score
        if verbose and i % 100 == 0:
            print(f"t={t:5.1f} mode={ch.mode:10s} attend={ch.attend} pos=({s.pos[0]:+.2f},{s.pos[1]:+.2f}) goal={decider.goal.kind}")
    if film is not None:
        try:
            film.close(poster)
        except Exception as e:  # a clip that fails to encode must not cost the scene its marks
            print(f"clip for {sc.id} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    if take is not None:
        take.close(transcript, audio_log, extra=dict(thoughts=[dict(t=round(c["t_reply"], 2), text=c["reply"].get("thought", "")) for c in calls]))
    people = {q.id: dict(name=q.name, kind=q.kind, said=q.said, script_done=q.i >= len(q.script), pos=q.pos.copy(), height=q.height) for q in world.people}
    decider.cfg.clear()
    decider.cfg.update(cfg_before)  # the scene's own needs end with the scene
    if quark.diary is not None and quark.diary.beside is not None:
        quark.diary.work_off(quark.diary.clock + 60.0)  # (what was asked in the last seconds)
    return Trace(scenario=sc.id, dt=dt, steps=steps, transcript=transcript, brain_calls=calls, people=people, events=world.events,
                 falls=body.falls - falls0, bumps=world.bumps, into=world.into, chirps=chirps,
                 power=body.power.report() if getattr(body, "power", None) is not None else None, time_down=getattr(body, "time_down", 0.0),
                 stairs=stairs, acts=acts, looks=looks, means=means.log if means is not None else [], gen16=dict(notebook=list(quark.notebook), next=quark.next) if knows else None, moments=moment.log if moment is not None else [], dock=None if house is None else tuple(_dock(world)), plans=plans)
