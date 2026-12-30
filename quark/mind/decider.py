"""The decider: Quark's middle layer, between the body and the brain.

Ten to fifty times a second it answers the questions the brain is too slow for and the body too
simple for: what to look at, whether to turn, walk, stop or back off, when something is worth
waking the brain for, and what to do with itself when nothing is happening.

It is split in two so that the first half can be replaced by a trained model:

    policy      percept + goal + own state  ->  Choice (what to attend to, how to move, how lively)
    controller  Choice                      ->  the seven numbers the body takes, smoothly

``RulePolicy`` is generation zero: hand-written rules. ``controller`` is fixed.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from .. import steer
from .crossing import Crossings
from ..senses import Percept, says_stop, wrap

HEAD_Z = 0.39
PERSONAL_SPACE = 0.55  # closer than this to a person is rude
TALK_DISTANCE = 0.95


@dataclasses.dataclass
class Goal:
    """What the brain last asked for. ``free`` means: do as you like."""

    kind: str = "free"  # free | stay | come | follow | goto | fetch | explore | rest | do (a plan: plan.py)
    target: str | None = None  # tracker id
    t: float = 0.0


@dataclasses.dataclass
class Track:
    id: str
    kind: str
    size: str
    pos: np.ndarray  # estimated world position (x, y)
    z: float  # height to look at
    seen_t: float
    first_t: float
    facing_me: bool = False
    moving: bool = False
    greeted: bool = False
    radius: float = 0.0  # for a place remembered from earlier visits: pos is its middle and this is its size
    box: tuple = ()  # a remembered place that is a rectangle: (half x, half y) about pos
    solid: bool = True  # an obstacle that is in the way (False: a place to go to, like the dock)
    stop: float | None = None  # how close to this place's edge to go when sent there (None: the place_distance setting)
    width: float = 0.0  # m: half the size of a thing seen but not known from before (a toy, a chair), for steering round it
    face: bool = True  # their face was in the picture when it last saw them: without it "not looking at me" is only "I cannot tell"


@dataclasses.dataclass
class Choice:
    attend: str | None = None  # track id to look at, or None with gaze_point set
    gaze_point: np.ndarray | None = None  # world point (x, y, z) to look at when not a track
    move: str = "stay"  # stay | face | approach | follow | backoff | wander | goto
    move_target: np.ndarray | None = None  # world point (x, y)
    stop_distance: float = TALK_DISTANCE
    speed: float = 1.0  # fraction of top walking speed
    tilt: float = 0.0  # head roll, rad (the "curious" tilt)
    liveliness: float = 0.5  # size of idle micro-motion
    mode: str = "idle"  # for logs and video overlays
    drive: tuple = ()  # with move "drive": the speed ahead, the turning rate and the speed to the left, worked out by whoever set it (skills.py)
    preview: int = 0  # keep sight of an unfinished planned pivot while the legs settle
    survey: bool = False  # the walking controller has the gaze, including during a yield


@dataclasses.dataclass
class Decision:
    command: np.ndarray
    choice: Choice
    ask_brain: dict | None = None  # {"reason": ..., "heard": Heard | None, "about": id | None}
    chirp: str | None = None  # an instant small sound to cover the brain's delay


# Everything about the decider that can be set or tuned. These values are generation zero's.
DEFAULTS = dict(
    voice_pause=0.0,  # experimental brake for reported speech, including direct drive policies
    tuck_on_stop=0.0,  # experimental head posture during braking
    edge_glance=0.0,  # experimental pause for an uncertain person at a picture edge
    share_floor=0.0,
    check_departure=0.0,  # look across a new walk before starting
    respect_space=0.0,  # a local request for distance can keep the feet still
    room_ahead=0.0,  # ease into forward steps and follow a possible crossing with the eyes
    watch_steps=0.0,  # compact walking scan and forward exposure watchdog
    improve_dialogue=0.0,  # yield and resume a local reply for the same speaker
    settle_turn=0.0,
    clarify=0.0,
    turn_care=0.0,
    continuity=0.0,
    watch_route=0.0,  # 1: compact forward carriage and braking for an anonymous visual obstruction
    repair_turns=0.0,  # 1: pause before asking for a fresh request when words are missing
    crossings=0.0,  # 1: forecast the path of somebody crossing the robot's next step
    considerate=0.0,
    checks_behind=0.0,  # 1: check a reverse step against recent people and mapped drops, including an automatic backup (generation 26)
    stop_priority=0.0,  # 1: stop cancels obstacle recovery, and a drop on either side of the walk brakes lateral steps (generation 25)
    comes_back=0.0,  # 1: "you" in a plan is whoever's voice it was, in view or not; it keeps in mind where they were, goes back there, and with them it does not have to be sure where on its map that is (quark/mind/plan.py; generation 23)
    sheets_by=0.0,  # 1: how sure it is of its place it reckons by how its sheets hang to one another, not by how far from the first of them the tour led (quark/mind/where.py ``Map.locate``; generation 23)
    feels_floor=0.0,  # 1: a robot that knows its floor by having walked on it goes beside that as well, more slowly and feeling its way, and learns it (quark/mind/trodden.py; generation 23)
    gives_way=0.0,  # 1: asked to walk and getting nowhere, it takes something to stand there: it stands, turns away and finds another way; and its ways keep further from things (quark/mind/against.py, skills.py ``way``; generation 22)
    whole_map=0.0,  # 1: on the map that it has drawn a thing is as long as it was seen to be (quark/mind/where.py ``whole``; generation 22)
    tells_met=0.0,  # the report of a plan says whom it has seen on the way (generation 22)
    addressee=0.0,  # 0: answer anything said nearby; 1: only when named, looked at, or already in conversation
    queue_heard=0.0,  # 1: a line heard while the brain is busy replaces the stale question (0: it is dropped); 2: only a new line
    # from the same person replaces it: someone else's line waits its turn, and the first person still gets their answer
    still_to_listen=0.0,  # 1: while someone is speaking, keep the legs still and move the head slowly (motors drown out words)
    search=0.0,  # 1: when asked to go to something it cannot see, turn and look for it
    saccade=0.0,  # 1: while listening, the eyes still jump quickly to a target that is far off, then slow down
    called_reflex=0.0,  # 1: called by name by someone out of view, turn towards the voice without waiting for the brain
    talk_distance=0.95, follow_distance=1.0, fetch_distance=0.12, personal_space=0.55,
    face_threshold=0.5,  # rad: how far off before the body turns to follow the head
    turn_gain=1.8, walk_gain=0.5, vmax=0.15, accel=0.4, turn_accel=4.0,
    steer_tau=0.0, steer_deadband=0.0,  # s, rad: smoothing of the heading error while walking to something, and the error it ignores
    walk_turn_gain=1.8,  # turn rate per radian of heading error while walking to something
    walk_look_level=0.0, walk_look_gap=0.4,  # 1: while still more than this far from where it will stop, look ahead and not up
    initiative=0.0,  # 1: it may speak first when something happens (it arrives, it falls, a ball is thrown, a long quiet)
    notice=0.0,  # 1: its eyes report what they notice about a person nearby (what they carry or wear), not just "a tall person"
    timers=0.0,  # 1: the brain may ask to be called again after some seconds, to carry a plan through
    tall_extra=0.0,  # m: how much further back it stands from a tall person than from a child
    places=0.0,  # 1: remembers the places it has seen (pond, bench, trees, lamp) and can be sent to them; 2: also knows this park from earlier visits
    all_ears=0.0,  # 1: a call from someone it cannot see is taken as meant for it; and it is deafened by how fast its head really moves, not by how fast it was asked to
    place_distance=0.9,  # m: how close to a place's edge it goes
    turn_max=1.0,  # rad/s: the fastest turn asked of the body (1.0 is the most its policy was trained to follow)
    gaze_tau=0.10, listen_gaze_tau=0.10,  # s: how quickly the gaze reaches its target (normally / while listening)
    search_rate=0.6, liveliness=0.5, listen_tilt=0.18,
    avoid=0.0,  # 1: steers round the furniture, toys and people between it and where it is going (0: walks straight at its target)
    avoid_clear=0.06,  # m: the air it leaves between itself and what it steers round, when there is room for it
    cliff=0.0,  # 1: it has a cliff sensor and stops when the floor drops away ahead of it (0: no such sensor on the robot)
    idle_min=1.5, idle_max=4.0, wander_prob=0.5, wander_radius=1.5, wander_speed=0.6,
    # --- generation 14: character carried by the body. All off by default.
    reflex=0.0,  # 1: the moment a voice starts, a small sound if it is being spoken to, and its head goes to the speaker; a thinking pose and hum while the brain works
    head_leads=0.0,  # 1: the head goes first; the legs wait look_first seconds, and the body only turns to face something once it has been beyond face_threshold for body_lag seconds
    look_first=0.5, body_lag=0.6,
    breath=0.0,  # 1: no drifting fidget in the head; a slow breathing nod instead (stillness with a pulse)
    true_nod=0.0,  # 1: down is down. Until 2026-12-22 every pose, act and nod was upside down: both pitch joints look up for a positive
    # angle, and the shapes below were written the other way round. A sad Quark lifted its face and a happy one hung its head, in every film
    child_stop=0.0,  # 1: it does not walk while a small child stands within half a metre in front of it or beside it
    child_care=0.0,  # 1: near a child-sized person it walks at half speed, stands a little further off, and moves its head slowly near any face
    child_extra=0.12,  # m further from a child than talk_distance
    # --- generation 16. All off by default.
    knows=0.0,  # 1: knows its family by face and voice (quark/family.py says what the real robot needs for it)
    beats=0.0,  # 1: the wider repertoire: acts with the whole body, a look at the thing it is talking about, reflex sounds that vary and are not
    # made every time, and no half-sentences: a pause mistaken for the end of a line lets out a small sound, not words
    hum=0.5,  # how often it hums while it thinks of an answer to somebody close by (1 until generation 15); beats only
    eyes_rest=0.0,  # 1: with several people about, never more than about eleven seconds on one face, talk or no talk
    starts=0.0,  # 1: it may start something in a lull (and backs off when nobody takes it up); it no longer remarks on its own walking
    # --- generation 18
    drive_accel=0.6, drive_turn_accel=6.0,  # m/s^2, rad/s^2: how quickly a skill's request may change (legs v7 and v8 were trained on requests that jump)
    skills=0.0,  # 1: it carries out plans: a few moves one after the other, written by the brain (quark/mind/plan.py)
    back_pace=0.0,  # m/s: how fast a plan's "back 0.5" walks. 0, as generation 18 was published: at the creep it lines up behind a ball with, 0.03, so slowly that "back 1.5" ran out of time
    sets_out=0.0,  # 1: a plan of more than a minute and a half is begun at once, and the brain is told how long it is, to say so on the way (0: it asks first)
    swing=0.0,  # 1: a kick is a real one (quark/kick.py; the body must have it); 2: pushing the ball into the goal uses one too, when it lies well for it; 3: wherever there is room for it
    by_sight=0.0,  # 1: playing the ball somewhere it looks at the place before it kicks, and says that the ball is there only when it has just seen both
    near_foot=0.0,  # 1: the kick is done with the foot the ball is nearer to (generation 19 told it the other one, and it went across first)
    look_back=0.0,  # 1: on an errand it looks back at whoever sent it now and then (_look_back: the playground's rule)
    stand_back=0.0,  # 1: with somebody, it stands where its neck reaches their face (face_gap): a metre and a half from a grown-up on their feet, nearer to whoever is small or sits; steps back at most 15 cm, over floor it has just walked on
    moments=0.0,  # 1: its brain is told whether this is the middle of a talk or a game, and what its own last turns were like (quark/sim.py own_turns; generation 21)
    face_talk=0.0,  # 1: whoever it speaks to sees its face, on an errand too: it looks at them for as long as it speaks, and if the neck does not reach, it stops for the sentence (_talk_to)
    calm=0.0,  # 1: a skill does not have it step sideways or backwards while it turns fast (23 of 30 falls on 132 patrols were that)
    steer=0.0,  # 1: turning goes by quark/steer.py, which counts the turn that its late legs still have to make (off: walk_turn_gain and turn_accel, as before)
    # --- generation 20. All off by default
    finds=0.0,  # 1: plans may say find, tell and timer (quark/mind/plan.py), a number that is too much ends a plan instead of being cut down, and somebody who is not in view is looked for
    arrives=0.0,  # 1: it notices that it has arrived somewhere whether or not anybody is there (until generation 19 it stood in an empty kitchen for ever, and nobody told it)
    clock=0.0,  # 1: a real clock on board: timers, alarms, the time of day (quark/mind/board.py)
    hush=0.0,  # rad/s: while somebody speaks its head goes no faster than this (its own gears drown out the words: a third of all lines lost some, mostly the first, to the quick look at the speaker). 0: as before
    peer=0.0,  # rad: how far to either side it looks as it walks, ahead, left, ahead, right, a second each (a duck looks where it goes; its camera sees 84 degrees). Only when nothing else wants its eyes. 0: straight ahead
    mishears=0.0,  # 1: its ears take words for other words, as measured on a good recogniser, and do not mark them (quark/ears.py). Of the ears and not of the mind, but it goes with the generation
    lines=0.0,  # 1: no line is dropped without a word: what somebody says while it is still thinking about somebody else waits its turn, and a voice of which it made out nothing is a voice all the same
    where=0.0,  # 1: it is not told the house nor its own place: it reckons where it is and has drawn its map itself (quark/mind/where.py)
    stop_word=0.0,  # 1: "stop" stops it on board, without the brain (quark/senses.py ``stops``)
    rest=0.0,  # 1: it can rest: to its dock and settle when the battery is low, a servo is warm, the brain says so, or the house has gone quiet
)

EMOTES = {  # name -> seconds; shapes are in Decider._emote_offset
    "nod": 1.0, "shake": 1.1, "tilt": 1.4, "wiggle": 1.2, "bow": 1.3, "wonder": 1.8, "droop": 2.0, "perk": 0.8,
}
# Held head poses: the head is the face (WALL-E's binoculars). Each is offsets for (neck pitch, head pitch, head yaw, head
# roll) in radians, laid over wherever it is looking (the gaze stays live underneath), blended in and out over BLEND
# seconds and held for the given time. Positive pitch means down here (the joints' own sign is the opposite: see true_nod).
POSES = {
    "curious": ((0.0, -0.05, 0.0, 0.30), 2.0),  # head cocked to one side
    "listening": ((0.0, 0.0, 0.0, 0.20), 2.4),  # a smaller cock of the head, held
    "happy": ((-0.22, -0.16, 0.0, 0.0), 1.6),  # head up and back
    "shy": ((0.10, 0.30, 0.42, -0.12), 2.6),  # down and turned a little away
    "sad": ((0.42, 0.26, 0.0, 0.0), 3.0),  # a slow droop
    "surprised": ((-0.30, -0.26, 0.0, 0.0), 1.0),  # a quick recoil, head back
    "thinking": ((-0.08, -0.20, 0.36, 0.16), 2.2),  # up and off to one side
    "sleepy": ((0.50, 0.30, 0.0, 0.12), 4.0),  # low and heavy
}
BLEND = 0.35
# Generation 16: more of the head, and the whole body. Name -> the most seconds it may take; shapes are in _act_offset and
# _control. The words are what a person in the room would see.
ACTS = {"double_take": 1.7, "peek": 2.4, "lean_in": 2.2, "look_round": 3.0, "sniff": 1.7, "chin_up": 2.2,
        "spin": 13.0, "turn_away": 8.0, "dance": 4.6, "statue": 8.0, "step_back": 1.8}
# Generation 21: gestures of the whole body, made in quark/show/. A plan and the brain ask for them by name ("act wag"); the small gesture beside it stands in until a body comes that can do
# more. Whoever brings one puts its name and seconds into ``decider.whole`` and carries out what ``decider.whole_act`` says: (name, when it was asked for).
WHOLE = {"wag": "wiggle", "bow": "bow", "dance": "dance"}
BODY_ACTS = ("spin", "turn_away", "dance", "statue", "step_back")  # the legs are the act's while it lasts
ACT_WORDS = dict(wag="wags its whole rump", double_take="looks away, then quickly back again", peek="ducks its head and peeks up from under", lean_in="stretches its neck forward to inspect closely",
                 look_round="looks slowly one way and then the other, as if checking for witnesses", sniff="dips its beak at it three times",
                 chin_up="lifts its beak high in the air", spin="turns one slow, stately circle on the spot",
                 turn_away="turns its back, waits, then looks round over its shoulder", dance="rocks from foot to foot, head bobbing, not in time with anything",
                 statue="freezes completely", step_back="takes two steps back")
# What somebody in the room sees of the gestures of generation 21's whole body (quark/show/whole.py: only when that body is there; else the small gesture in ``WHOLE`` stands in, and the words above are so)
WHOLE_WORDS = dict(wag="bends its knees, leans forward and wags its rump from side to side, its eyes on them", bow="draws itself up and bows from the hips, beak to the floor, then comes up and looks at them",
                   wag_small="bobs on its knees and rocks its head from side to side, its rump quite still",
                   dance="hums a little tune and bobs up and down to it, in time; after two beats its rump wags as well",
                   dance_small="hums a little tune and bobs up and down to it, in time, its head leaning from side to side", look_who="gives way a little at the push, and turns its head to whoever did it",
                   push_missed="gives way a little at the push and takes no notice of it")
REFLEX_OH, REFLEX_HUM, REFLEX_MM = ("oh", "oh2", "oh3", "oh4"), ("hum", "hum2", "hum3"), ("mm", "mm2", "oh4")
POSE_WORDS = dict(curious="head cocked to one side", listening="head tilted, listening", happy="head up", shy="looks down and away",
                  sad="head drooping", surprised="head jerks back", thinking="looks up and aside", sleepy="head sinking low", nod="nods",
                  shake="shakes its head", tilt="tilts its head", wiggle="wiggles", bow="bows", wonder="looks up", droop="droops", perk="perks up")
# Manner: how it carries itself. Mood as distance, speed and gaze, not as sentences (Disney's puppeteered moods). No anger;
# sadness is mild and never used to hold anyone's attention.
MANNERS = {  # further from people (m), walking speed (share), head held lower (rad), share of the time it looks away from who it is with
    "curious": dict(dist=0.0, speed=1.0, head=0.0, away=0.0),
    "happy": dict(dist=-0.05, speed=1.0, head=-0.07, away=0.0),
    "shy": dict(dist=0.35, speed=0.6, head=0.12, away=0.3),
    "tired": dict(dist=0.0, speed=0.6, head=0.15, away=0.0),
    "sad": dict(dist=0.15, speed=0.65, head=0.18, away=0.15),
}
BACK = dict(first=1.1, every=(4.0, 7.0), long=(0.9, 1.4), reach=1.35, far=4.5, room=0.2, turning=0.8)  # s, s, s, rad, m, m, rad/s: _look_back, as on the playground
GLANCE, ENGAGE = 0.5, 0.9  # how curious it has to be about someone to glance at them, and to turn its attention to them


def g_do(d) -> bool:
    return d.goal.kind == "do" and d.cfg["skills"] > 0.5


TURNS_BACK = 15.0  # s: on an errand it stops and turns round for a sentence no more often than this; in between it speaks as it walks. (Stopping for every sentence, with somebody who went on talking to it, it never got away: 0 of 12.)


class RulePolicy:
    """Generation zero. Looks at whoever speaks, stops to listen, keeps a polite distance, follows
    the brain's goal, and otherwise idles by glancing about. No learning, no finesse."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self._idle_point = None
        self._idle_until = 0.0
        self._wander_until = 0.0
        self._wander_to = None

    def __call__(self, d: "Decider", p: Percept) -> Choice:
        t, me, cfg = p.t, d.pos, d.cfg
        c = Choice(liveliness=cfg["liveliness"])
        focus = d.tracks.get(d.focus) if d.focus else None
        talking = focus is not None and t - d.last_exchange < 9.0
        # 1. a voice: look there, hold still to hear it
        game = d.plan.playing() if g_do(d) else None  # (in the middle of a game there is always somebody talking: it hears them, and plays on)
        if p.voice_bearing is not None and not p.self_speaking and game is None and not d.hurry:
            who = d.tracks.get(p.voice_id) if p.voice_id else None
            if who is not None:
                c.attend = who.id
            else:
                ang = d.yaw + p.voice_bearing
                c.gaze_point = np.array([me[0] + 2 * math.cos(ang), me[1] + 2 * math.sin(ang), 1.2])
            c.move, c.tilt, c.mode = "face", cfg["listen_tilt"], "listening"
            c.move_target = who.pos if who is not None else c.gaze_point[:2]
            if cfg["still_to_listen"] > 0.5:
                c.move = "still"
            return c
        if d.goal.kind == "do" and cfg["skills"] > 0.5:  # (it goes on while it speaks; for a voice it stops, above, and until it knows what to say to it)
            return d.plan.run(d, p, c, still=d.down or (d.thinking and t - d.heard_t < 8.0 and game is None and not d.hurry) or t < d.pause_t)
        # 2. waiting for the brain, or speaking: stay with the person
        if (d.thinking or p.self_speaking) and focus is not None:
            c.attend, c.move, c.move_target = focus.id, "face", focus.pos
            c.mode = "speaking" if p.self_speaking else "thinking"
            c.tilt = 0.0 if p.self_speaking else -0.15
            return c
        # 3. the brain's goal
        g = d.goal
        tgt = d.tracks.get(g.target) if g.target else None
        place = tgt is not None and tgt.kind == "obstacle"  # a place it knows: no need to look for it
        if tgt is not None and tgt.kind == "thing" and cfg["places"] > 0.5:
            place = True  # nor for a thing it remembers seeing lying somewhere
        if g.kind in ("follow", "come") and tgt is None:
            # sent to someone it could not place when they spoke (a voice from out of view): the person it now sees
            # looking at it is who it was looking for; so is the only person about. (Until generation 13 it went on
            # searching for ever with them in plain view.)
            about = [k for k in d.tracks.values() if k.kind == "person" and t - k.seen_t < 0.5]
            facing = [k for k in about if k.facing_me]
            pick = min(facing, key=lambda k: float(np.hypot(*(k.pos - me)))) if facing else (about[0] if len(about) == 1 else None)
            if cfg["knows"] > 0.5 and g.target is not None:
                pick = None  # it knows who it is looking for, and this is somebody else
            if pick is not None:
                g.target, tgt = pick.id, pick
                d.focus = d.focus or pick.id
        if g.kind in ("follow", "come", "goto", "fetch") and cfg["search"] > 0.5 and (tgt is None or t - tgt.seen_t > 2.5) and not place:
            # asked to go to something that is not in view: turn towards where it was last seen or heard, and look
            hint = tgt.pos if tgt is not None else (d.voice_point if d.voice_point is not None and g.kind in ("follow", "come") else None)
            c.move, c.move_target, c.mode = "search", hint, "searching"
            sweep = d.yaw + 0.9 * math.sin(1.3 * t)
            c.gaze_point = np.array([me[0] + 2 * math.cos(sweep), me[1] + 2 * math.sin(sweep), 0.25 if g.kind in ("goto", "fetch") else 1.0])
            return c
        if g.kind in ("follow", "come") and tgt is not None:
            c.attend, c.move, c.move_target = tgt.id, "follow" if g.kind == "follow" else "approach", tgt.pos
            tall = cfg["tall_extra"] if tgt.size == "tall" else 0.0  # stand back from tall people: the neck only looks up so far
            c.stop_distance = (cfg["follow_distance"] if g.kind == "follow" else cfg["talk_distance"]) + tall
            if cfg["stand_back"] > 0.5:
                c.stop_distance = (max(d.face_gap(tgt), cfg["follow_distance"]) if tgt.moving else cfg["follow_distance"]) if g.kind == "follow" else d.close_to(tgt) if d.called else d.face_gap(tgt)  # (called, it comes right up to them; to talk, a step back)
            c.mode = "following" if g.kind == "follow" else "coming"
            return c
        if g.kind in ("goto", "fetch") and tgt is not None:
            c.attend, c.move, c.move_target, c.stop_distance, c.mode = tgt.id, "goto", tgt.pos, cfg["fetch_distance"], "going"
            if place:
                c.stop_distance = tgt.radius + (cfg["place_distance"] if tgt.stop is None else tgt.stop)
                if float(np.hypot(*(tgt.pos - me))) < c.stop_distance + 0.3:  # arrived: turn back to whoever it is with
                    people = [k for k in d.tracks.values() if k.kind == "person" and t - k.seen_t < 4.0]
                    if people:
                        near = min(people, key=lambda k: float(np.hypot(*(k.pos - me))))
                        c.attend, c.move, c.move_target, c.mode = near.id, "face", near.pos, "arrived"
                    elif cfg["arrives"] > 0.5:  # nobody here: it stands and looks about
                        ang = d.yaw + 0.8 * math.sin(1.2 * t)
                        c.attend, c.move, c.move_target, c.mode = None, "stay", None, "arrived"
                        c.gaze_point = np.array([me[0] + 2 * math.cos(ang), me[1] + 2 * math.sin(ang), 0.8])
            return c
        if g.kind == "stay":
            c.move, c.mode = "stay", "staying"
        # 4. someone to be with: keep facing them at talking distance
        if talking:
            c.attend, c.move, c.move_target, c.mode = focus.id, "approach" if g.kind != "stay" else "face", focus.pos, "attending"
            c.stop_distance = cfg["talk_distance"] + (cfg["tall_extra"] if focus.size == "tall" else 0.0)
            if cfg["stand_back"] > 0.5:
                c.stop_distance = d.face_gap(focus)
            return c
        # 5. nothing asked: look at whatever is interesting
        people = [k for k in d.tracks.values() if k.kind == "person" and t - k.seen_t < 1.5]
        if people:
            near = min(people, key=lambda k: float(np.hypot(*(k.pos - me))))
            c.attend, c.mode = near.id, "watching"
            if near.facing_me and float(np.hypot(*(near.pos - me))) < 3.0:
                c.move, c.move_target = "face", near.pos
            return c
        ball = d.tracks.get("ball")
        if ball is not None and t - ball.seen_t < 1.0 and ball.moving:
            c.attend, c.mode = "ball", "watching"
            return c
        # 6. alone: glance about; now and then, a few steps somewhere
        if t >= self._idle_until:
            ang = d.yaw + self.rng.uniform(-1.3, 1.3)
            dist = self.rng.uniform(1.0, 4.0)
            self._idle_point = np.array([me[0] + dist * math.cos(ang), me[1] + dist * math.sin(ang), self.rng.uniform(0.0, 1.0)])
            self._idle_until = t + self.rng.uniform(cfg["idle_min"], max(cfg["idle_max"], cfg["idle_min"] + 0.1))
        c.gaze_point, c.mode = self._idle_point, "idle"
        if g.kind in ("free", "explore"):
            if t >= self._wander_until:
                self._wander_until = t + self.rng.uniform(6.0, 12.0)
                r = cfg["wander_radius"]
                self._wander_to = None if self.rng.random() > cfg["wander_prob"] else me + self.rng.uniform(-r, r, 2)
            if self._wander_to is not None and t - d.edge_t < 0.5:
                self._wander_to = None  # the floor ends that way: not there, then
            if self._wander_to is not None:
                c.move, c.move_target, c.stop_distance, c.speed, c.mode = "goto", self._wander_to, 0.2, cfg["wander_speed"], "wandering"
        return c


class CharacterPolicy(RulePolicy):
    """Generation 14: the rules of generation zero underneath (voices, the brain's goals), and on top of them what
    Pixar's and Disney's robot characters do:

    attention   a curiosity score for each person: new people, movement, being looked at and speech raise it; being
                watched wears it down (habituation); it recovers while it looks elsewhere. Above GLANCE it glances
                (a second or so, then back to what it was doing); above ENGAGE it gives them its attention. It never
                stares: after seven seconds on one face with nothing said it looks away for a moment.
    occupation  something of its own to do when nobody wants it: it goes round the things lying on the floor (toys, a
                shoe) and the places it knows, looks each over with its head on one side, and remembers it has. One
                thing at a time: look, hold, go, look again.
    rest        when its battery is low or a servo is warm, or the house has been quiet for a while and it has looked
                at everything: to its dock, and settle. It says so (through the brain) if someone is there.
    manner      how it carries itself (MANNERS): how close it stands, how fast it walks, how it holds its head, how
                much it looks away.
    """

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.cur: dict[str, float] = {}  # curiosity about each person
        self.t_prev = 0.0
        self.watch, self.watch_t0 = None, 0.0  # whose face it is on, and since when
        self.glance = None  # (track id or point, until): a look away from what it was doing
        self.glance_ok = 0.0
        self.done: set[str] = set()  # things and places it has already looked over
        self.job = None  # [track id, phase, since]: what it is looking over now
        self.job_pause = 0.0
        self.quiet_since = 0.0  # since when nobody has said anything
        self.resting = False
        self.rest_told = False
        self.settled = False  # on the dock and turned to face the room
        self.at_dock = False
        self.voice_t0 = 0.0  # when the voice it is listening to began
        self.sound_look = 0.0  # until when it is looking towards a sound
        self.spell = 0  # things looked over since it last rested: three, and it has a sit-down
        self.rest_until = 0.0

    # ---- attention

    def _score(self, d: "Decider", p: Percept, watched: str | None) -> None:
        t = p.t
        dt = min(max(t - self.t_prev, 0.0), 0.1)
        self.t_prev = t
        for k in d.tracks.values():
            if k.kind != "person":
                continue
            if k.id not in self.cur:
                self.cur[k.id] = 1.0  # someone new
            c = self.cur[k.id]
            if t - k.seen_t < 0.5:
                near = float(np.hypot(*(k.pos - d.pos))) < 3.0
                c += dt * (0.25 * k.moving + 0.25 * (k.facing_me and near) + 0.8 * (p.voice_id == k.id))
            if k.id == watched:
                c -= 0.14 * dt  # being watched wears it down
            elif c < 0.4:
                c += 0.05 * dt  # and it comes back while it looks elsewhere
            else:
                c -= 0.02 * dt
            self.cur[k.id] = float(np.clip(c, 0.0, 1.5))

    def _look_away(self, d: "Decider", c: Choice, t: float, seconds: float, others: list) -> None:
        """Break a stare: a moment on someone else if there is anyone, otherwise on the floor a little way off."""
        if others:
            self.glance = (max(others, key=lambda k: self.cur.get(k.id, 0.0)).id, t + seconds)
        else:
            ang = d.yaw + float(self.rng.choice([-1.0, 1.0])) * float(self.rng.uniform(0.5, 0.9))
            self.glance = (np.array([d.pos[0] + 1.2 * math.cos(ang), d.pos[1] + 1.2 * math.sin(ang), 0.1]), t + seconds)

    def _apply_glance(self, d: "Decider", c: Choice, t: float) -> bool:
        if self.glance is None:
            return False
        what, until = self.glance
        if t >= until:
            self.glance = None
            return False
        if not isinstance(what, str) and t < self.sound_look and c.move in ("stay", "face"):
            if abs(wrap(math.atan2(what[1] - d.pos[1], what[0] - d.pos[0]) - d.yaw)) > 1.2:
                c.move, c.move_target = "face", what[:2]  # further round than its neck goes: it turns to look
        if isinstance(what, str):
            if what not in d.tracks:
                self.glance = None
                return False
            c.attend, c.gaze_point = what, None
        else:
            c.attend, c.gaze_point = None, what
        return True

    # ---- its own occupation

    def _things(self, d: "Decider", t: float) -> list:
        """What there is to look over: toys and small things it has seen, and the places it knows, nearest first."""
        me = d.pos
        stairs = next((k for k in d.tracks.values() if k.kind == "obstacle" and k.size == "stairs_down"), None)
        out = []
        for k in d.tracks.values():
            if k.id in self.done:
                continue
            if k.kind in ("toy", "thing") or (k.kind == "obstacle" and k.size in ("toy_box", "bookshelf", "rug", "coffee_table", "sofa", "bench", "pond", "lamp")):
                if stairs is not None and float(np.hypot(*(k.pos - stairs.pos))) < 1.4:
                    continue  # nothing near the top of the stairs is worth it
                dist = float(np.hypot(*(k.pos - me)))
                if dist < (3.0 if k.kind != "obstacle" else 5.0):
                    out.append((dist + (1.0 if k.kind == "obstacle" else 0.0), k))
        return [k for _, k in sorted(out, key=lambda x: x[0])]

    def _occupy(self, d: "Decider", p: Percept, c: Choice) -> Choice:
        t, me = p.t, d.pos
        c.move, c.move_target, c.attend, c.gaze_point = "stay", None, None, None
        if self.job is not None and (self.job[0] not in d.tracks or self.job[0] in self.done):
            self.job = None
        if self.job is None:
            if t < self.job_pause:  # between one thing and the next: stand still, eyes up and ahead, a real hold
                c.gaze_point, c.mode = np.array([me[0] + 3 * math.cos(d.yaw), me[1] + 3 * math.sin(d.yaw), 0.6]), "idle"
                d.activity = "standing still for a moment"
                return c
            things = self._things(d, t)
            if not things:
                c.gaze_point, c.mode = np.array([me[0] + 3 * math.cos(d.yaw), me[1] + 3 * math.sin(d.yaw), 0.5]), "idle"
                d.activity = "standing quietly, having looked at everything there is"
                return c
            self.job = [things[0].id, "look", t]
        k = d.tracks[self.job[0]]
        what = {"toy": f"a toy ({k.size})", "thing": k.size}.get(k.kind, f"the {k.size.replace('_', ' ')}")
        place = k.kind == "obstacle"
        stop = (k.radius + (0.5 if k.stop is None else max(k.stop, 0.3))) if place else 0.45
        dist = float(np.hypot(*(k.pos - me)))
        if d.against is not None and place and k.box:  # (so far from its edge: a sofa is longer than it is deep, and it walked up to that until it stood against it)
            stop += dist - float(np.hypot(*np.maximum(np.abs(me - k.pos) - np.asarray(k.box), 0.0))) - k.radius
        c.attend = k.id
        phase, since = self.job[1], self.job[2]
        if phase == "look":  # look first, hold, then go
            c.mode = "pottering"
            d.activity = f"about to go and look at {what}"
            if t - since > 0.9:
                self.job = [self.job[0], "go", t]
        elif phase == "go":
            c.move, c.move_target, c.stop_distance, c.speed, c.mode = "goto", k.pos, stop, 1.0, "pottering"
            d.activity = f"walking over to look at {what}"
            if len(self.job) < 4:
                self.job.append(dist)  # how far off it was when it set out
            no_nearer = t - since > 8.0 and dist > self.job[3] - 0.25  # eight seconds of walking and no closer: something is in the way
            if dist < stop + 0.12 or t - since > 30.0 or t - d.blocked_since > 3.0 or no_nearer:
                self.job = [self.job[0], "inspect", t]
                d.emote("curious", t)
        else:  # looking it over: still, head on one side
            c.mode = "inspecting"
            d.activity = f"looking closely at {what}"
            if t - since > 3.4:
                self.done.add(k.id)
                d.looked.append((t, k.id, what))
                self.job, self.job_pause = None, t + 1.6
                self.spell += 1
        return c

    # ---- rest

    def _rest_reason(self, d: "Decider", t: float) -> str | None:
        if d.body_low:
            return "your battery is low"
        if d.body_hot:
            return "your leg servos are warm"
        if d.goal.kind == "rest":
            return "you chose to"
        if d.goal.kind in ("free", "explore") and t - self.quiet_since > 20.0 and self.job is None and t > self.job_pause:
            # nobody wants it: after looking over three things (or everything there is), a sit-down of a minute or so.
            # A robot that is always performing is a bore; one that rests seems to have a will of its own (Sony's aibo).
            if self.spell >= 3 or not self._things(d, t):
                self.rest_until = max(self.rest_until, t + 60.0) if not self.resting else self.rest_until
            if t < self.rest_until:
                return "the house is quiet and you have looked at enough for now"
            if self.resting:
                self.spell = 0
        return None

    def _rest(self, d: "Decider", p: Percept, c: Choice, why: str) -> Choice:
        _t, me = p.t, d.pos
        if not self.resting:
            self.resting = True
            if why != "you chose to" and not self.rest_told:
                self.rest_told = True
                d.note = (f"You have decided to go to your dock and rest, because {why}. If someone is with you, tell them so in a few words "
                          "(and when you could play again, if they wanted something); if you are alone, say nothing.")
        dock = next((k for k in d.tracks.values() if k.kind == "obstacle" and k.size == "dock"), None)
        c.attend, c.gaze_point, c.move, c.move_target = None, None, "stay", None
        if dock is not None and float(np.hypot(*(dock.pos - me))) > (0.62 if self.at_dock else 0.5):
            self.at_dock = False
            c.move, c.move_target, c.stop_distance, c.speed, c.mode, c.attend = "goto", dock.pos, 0.25, 1.0, "going", dock.id
            d.activity = "on your way to your dock to rest"
            return c
        c.mode = "resting"
        self.at_dock = dock is not None
        if dock is not None:  # settle with its back to the dock, facing the room
            out = me - dock.pos
            out = out / (float(np.hypot(*out)) + 1e-9)
            if abs(wrap(math.atan2(out[1], out[0]) - d.yaw)) > 0.6 and not self.settled:
                c.move, c.move_target = "face", me + 2.0 * out
            else:
                self.settled = True
        c.gaze_point = np.array([me[0] + 1.5 * math.cos(d.yaw), me[1] + 1.5 * math.sin(d.yaw), 0.15])  # settled: eyes low
        d.activity = "settled on your dock, resting" if dock is not None else "settled where you are, resting"
        return c

    # ---- one step

    def __call__(self, d: "Decider", p: Percept) -> Choice:
        t, me, cfg = p.t, d.pos, d.cfg
        c = super().__call__(d, p)
        m = MANNERS[d.manner]
        people = [k for k in d.tracks.values() if k.kind == "person" and t - k.seen_t < 1.5]
        self._score(d, p, c.attend if c.attend in self.cur else None)
        if p.voice_bearing is not None or p.self_speaking or d.thinking:
            self.quiet_since = t
        if c.attend != self.watch:
            self.watch, self.watch_t0 = c.attend, t
        d.activity = ""
        if c.mode != "listening":
            self.voice_t0 = t
        for e in p.sounds:  # a sound from somewhere it can place (the doorbell, the front door): its eyes go there for a few seconds
            if e.get("pos") is not None:
                self.glance, self.glance_ok = (np.array([e["pos"][0], e["pos"][1], 1.0]), t + 3.5), t + 5.0
                self.sound_look = t + 3.5

        if c.mode == "listening":
            if c.attend is None:
                # a voice it cannot place: not a look at a guess, but at whoever it is with or last saw; failing that, ears up and wait
                known = [k for k in d.tracks.values() if k.kind == "person"]
                pick = d.tracks.get(d.focus) if d.focus in d.tracks else (max(known, key=lambda k: k.seen_t) if known else None)
                if not p.voice_placed:
                    # (the real duck: its ears give no direction at all. It had turned from the one before it, who was speaking to it, to whom it had talked with last. Now it stays with whoever is in view
                    # and looks at it, the one nearest to where its eyes are. If nobody does, its eyes stay where they are until the words are over: its neck is loud, and it looks round afterwards)
                    off = lambda k: abs(wrap(math.atan2(k.pos[1] - me[1], k.pos[0] - me[0]) - math.atan2(d._gaze_dir[1], d._gaze_dir[0])))  # noqa: E731
                    pick = min((k for k in known if k.facing_me and t - k.seen_t < 1.2), key=off, default=None)
                if pick is not None:
                    # where they were when it last saw them. If that is further round than its neck goes, it has to turn to
                    # see who is speaking, and loses some of the words to its own motors: knowing who it is comes first
                    c.attend, c.gaze_point, c.move_target = pick.id, None, pick.pos
                    if abs(wrap(math.atan2(pick.pos[1] - me[1], pick.pos[0] - me[0]) - d.yaw)) > 1.2 and (not d.body_low or pick.id == d.focus):
                        c.move = "face"  # (on a low battery only for whoever it is in talk with: turning on the spot is dear)
                elif p.voice_placed:  # nobody it knows of: its head goes looking, one way and then the other
                    ang = d.yaw + 1.25 * math.sin(2 * math.pi * 0.35 * (t - self.voice_t0))
                    c.gaze_point = np.array([me[0] + 2 * math.cos(ang), me[1] + 2 * math.sin(ang), 1.0])
                    c.move, c.move_target = ("still" if cfg["still_to_listen"] > 0.5 else "stay"), None
            self.glance = None
            return c
        why = self._rest_reason(d, t) if cfg.get("rest", 0.0) > 0.5 else None
        if c.mode in ("thinking", "speaking"):
            if why is not None and (d.body_low or d.goal.kind == "rest") and self.resting:
                # on its way to rest: it keeps walking while it thinks and speaks (its eyes on whoever it is talking to)
                who = c.attend
                c = self._rest(d, p, c, why)
                if who in d.tracks:
                    c.attend, c.gaze_point = who, None
            return c

        if d.goal.kind == "do" and c.mode == "doing":
            self.glance = None
            return c
        asked = d.goal.kind in ("follow", "come", "goto", "fetch", "stay")
        if why is not None and (d.goal.kind == "rest" or not asked or d.body_low):
            c = self._rest(d, p, c, why)
            if c.mode == "resting" and people:  # someone about: its eyes go to them now and then from where it sits
                top = max(people, key=lambda k: self.cur.get(k.id, 0.0))
                if self.glance is None and t >= self.glance_ok and self.cur.get(top.id, 0.0) >= GLANCE:
                    self.glance, self.glance_ok = (top.id, t + (3.0 if self.cur[top.id] >= ENGAGE else 1.4)), t + 6.0
                self._apply_glance(d, c, t)
            return c
        self.resting = self.settled = False

        if cfg["beats"] > 0.5 and d.goal.kind == "stay" and c.mode in ("watching", "idle"):
            # asked to stay (or chose to), it stays with them. (Until generation 16 "stay" lapsed a few seconds after the last
            # word, and it wandered off to look at the furniture while somebody sat there wanting company.)
            if people:
                self.stay_seen = t
                c.mode = "staying"
            elif t - getattr(self, "stay_seen", t) < 25.0:
                c.mode = "staying"
            else:
                d.goal = Goal("free", None, t)  # they have gone
        elif d.goal.kind != "stay":
            self.stay_seen = t
        if c.mode in ("coming", "following", "attending"):
            tgt = d.tracks.get(c.attend) if c.attend else None
            extra = m["dist"] + (cfg["child_extra"] if (cfg["child_care"] > 0.5 and tgt is not None and tgt.size == "small") else 0.0)
            c.stop_distance = max(c.stop_distance + extra, 0.6)
        if c.mode in ("attending", "staying", "arrived", "watching") and c.attend in self.cur:
            # with someone: no staring. Seven seconds on one face with nothing said, and it looks away for a moment;
            # sooner and more often when it is shy or sad
            # (alone with one person the pauses of thinking already break its gaze, so there it is only a long silent stare
            # that gets broken: after ten seconds of nobody speaking, then every twelve)
            others = [k for k in people if k.id != c.attend]
            limit = (7.0 if others else 12.0) if m["away"] == 0.0 else 3.5
            quiet = 1.5 if (others or m["away"] > 0.0) else 10.0
            if self.glance is None and t - self.watch_t0 > limit and t - self.quiet_since > quiet:
                self._look_away(d, c, t, 1.1 if m["away"] == 0.0 else 1.6, others)
                self.watch_t0 = t
            elif cfg["eyes_rest"] > 0.5 and others and self.glance is None and t - self.watch_t0 > 11.0:
                # and in the middle of a lively talk, where there is never a second and a half of quiet, a short look at the
                # others all the same (generation 16's first exam: 26 s on one face with the rest of the family there)
                self._look_away(d, c, t, 0.8, others)
                self.watch_t0 = t
            if c.mode != "watching":
                self._apply_glance(d, c, t)
                return c
        if c.mode in ("coming", "following", "going", "searching", "staying", "arrived", "attending"):
            return c

        # nothing asked of it: whoever is interesting enough gets its attention; otherwise its own occupation, with glances
        top = max(people, key=lambda k: self.cur.get(k.id, 0.0)) if people else None
        if top is not None and self.cur.get(top.id, 0.0) >= ENGAGE and float(np.hypot(*(top.pos - me))) < 4.0:
            c.attend, c.gaze_point, c.mode, c.move, c.move_target = top.id, None, "watching", "stay", None
            if top.facing_me and float(np.hypot(*(top.pos - me))) < 3.0:
                c.move, c.move_target = "face", top.pos
            self.job = None if self.job is not None and self.job[1] == "look" else self.job
            self._apply_glance(d, c, t)
            d.activity = "watching someone"
            return c
        c = self._occupy(d, p, c)
        if top is not None and self.glance is None and t >= self.glance_ok and self.cur.get(top.id, 0.0) >= GLANCE:
            self.glance, self.glance_ok = (top.id, t + 1.2), t + 5.0  # a glance at them, then back to what it was doing
            self.cur[top.id] -= 0.2
        if self._apply_glance(d, c, t) and c.mode == "pottering" and c.move == "goto":
            c.move = "stay"  # it stops to look
        return c


def marks_near(w, t: float) -> list:
    return [m for m in w.marks(t) if m[0] > 0.05][:2]


class Decider:
    def __init__(self, body, policy=None, seed: int = 0, cfg: dict | None = None):
        self.body = body
        self.given = dict(cfg or {})  # the settings this Quark was made with (a scene's own needs never override these)
        self.cfg = {**DEFAULTS, **self.given}
        self.policy = policy or RulePolicy(seed)
        self.rng = np.random.default_rng(seed + 1)
        self.back_rng = np.random.default_rng(seed + 60_000)  # (its own draws: those of a decider without it stay as they are)
        self.dt = body.dt
        self.steer = steer.make(self)  # None unless this decider is set to steer that way
        self.reset()

    def reset(self) -> None:
        if self.steer is not None:
            self.steer.reset()
        self.tracks: dict[str, Track] = {}
        self.space_held = False
        self.voice_paused = False
        self.crossings = Crossings() if self.cfg["crossings"] > 0.5 else None
        self.hold_feet = self.rear_drop = self.front_drop = False
        self._route_requested = False
        self.bill_angle = 0.
        self.last_pivot = -math.inf
        self.goal = Goal()
        self.focus: str | None = None  # who Quark is in conversation with
        self.last_exchange = -1e9
        self.hurry = False  # it is on its way to fetch help (quark/sim.py): it hears and answers as ever, but its legs stop for no sentence, no turning round and no bow. For "stop" they do
        self.thinking = False  # a question is with the brain
        self.waits = None  # what somebody said meanwhile, perhaps to it
        self.pos, self.yaw = np.zeros(2), 0.0
        self.mood = dict(energy=0.6, valence=0.6)
        self._back = None  # looking back at its person on an errand (_look_back)
        self._lean = 0.0  # rad: by how much its head stands lower than it was asked to (_control)
        self.called = False  # was it called to somebody ("come here"), or does it go up to them of its own accord? (the scene loop says so with the goal "come")
        self._came = None  # where it stood when it last walked forwards, its heading, and for how many metres (_back_free)
        self._seek = None  # turning round to look for whoever has spoken (_look_for_them)
        self._talk_end = -1e9  # when it last stood still for that
        self._talk_stop = None  # since when it stands still to speak to somebody its neck does not reach (_talk_to)
        self._cmd = np.zeros(7)
        self._steer_err = 0.0
        self._gaze_dir = np.array([1.0, 0.0, 0.0])
        self._held = None  # where the eyes are being held
        self._emote: tuple[str, float] | None = None
        self._noise_phase = self.rng.uniform(0, 6.28, 4)
        self._last_chirp = -1e9
        self._alone_since = 0.0
        self._last_greet = -1e9
        self._queued = None  # a line heard while the brain was busy
        self.voice_point = None  # where the last voice came from (world x, y)
        self.manner = "curious"  # how it carries itself (MANNERS): set by the brain, or "tired" by its own body
        self.body_low = False  # the battery is low (told by the scene loop from the body's report)
        self.body_hot = False  # a servo is warm
        self.note = None  # something it decided for itself that the brain should know and may say ("going to rest")
        self.activity = ""  # what it is doing of its own accord, in words, for the brain ("looking at a toy car")
        self._voice_was = False
        self._think_at = None  # when to strike the thinking pose (a moment after the words arrived)
        self.reply_due = None  # when its next words will start, once the speech stack knows (told by the scene loop)
        self._walk_t0 = -1e9  # when it last began to want to walk somewhere
        self._walking_wanted = False
        self._face_over = None  # since when what it faces has been beyond the neck's comfortable range
        self.edge_t = -1e9  # when the cliff sensor last stopped it
        self.blocked_t = -1e9  # when it last found no way round what is in front of it
        self.blocked_since = 1e9  # since when it has been standing with no way through (1e9: it is not)
        self._avoid = 0.0  # which way it is steering round something, rad off the straight line (kept, so it does not dither)
        self.looked: list[tuple] = []  # (t, track id, what) of the things it has looked over by itself: its own small history
        self._deictic = None  # (track id or point, from, until): a look at the thing it is talking about, over whatever else it looks at
        self._act = None  # [name, t0, turned so far, last yaw, phase] of a whole-body act
        self._last_reflex = ""
        self._reflex_talk = -1e9  # when a reflex sound was last made in a conversation
        self._shapes = (0, None, None)  # the things it knows from before, as points to steer round (count, points, radii)
        self.report = None  # how its plan came out, for the brain: (why it failed or "done", words)
        if self.cfg["skills"] > 0.5:
            from .plan import Runner
            from .skills import Skills

            self.skills = Skills()
            self.plan = Runner(self.skills)
        self.against = None
        if self.cfg["gives_way"] > 0.5:
            from .against import Against

            self.against = Against()
        self.low = self._low = 0.0  # 1: head and neck down (a plan's "low"); and how far down they are by now
        self.heard_t = -1e9  # when it last heard somebody speak
        self._peer_t = 0.0
        self._mark, self._mark_t, self._stood_t = None, -1e9, -1e9  # what it is looking at to know its place: (point, until when, standing still for it?)
        self.where = None  # its own reckoning of its place (where.Where), if it has to have one
        self.pause_t = self.halt_t = -1e9  # until when it stands still because somebody (a television, perhaps) said stop; when it was last stopped by the word
        self.stopped = None  # it has been stopped by the word: what it was doing (for the scene loop, which takes it)

    # ------------------------------------------------------------ interface for the brain

    def set_goal(self, kind: str, target: str | None, t: float) -> None:
        self.goal = Goal(kind, target, t)

    def do(self, steps: list, t: float, you: str | None = None) -> None:
        """Carry out a plan (quark/mind/plan.py): the steps, and whom "you" means in it."""
        self.goal = Goal("do", you, t)
        self.plan.begin(self, steps, t, you)

    def halt(self, t: float, sure: bool) -> None:
        """Somebody has said stop. Sure of it, it gives up whatever it was doing; if it may have been the television, it stands still for some seconds and goes on."""
        self.halt_t = t
        if not sure:
            self.pause_t = t + 4.0
            return
        doing = self.goal.kind
        if doing == "do":
            self.stopped = self.plan.text
            self.plan.steps, self.plan.i = [], -1
        elif doing not in ("free", "stay"):
            self.stopped = doing
        else:
            self.stopped = "nothing in particular"
        kick = getattr(self.body, "kick", None)
        if kick and kick.phase and kick.phase != "swing":
            kick.stop(self.body, "told")
        self._act = self._emote = None
        self.low = 0.0
        self.goal = Goal("stay", None, t)

    whole: dict = {}
    whole_act = None
    pushed = None  # (when, from where) somebody last pushed it, if its body has felt that by itself and has looked round (quark/show/push.py)
    beat = None  # music: None, there is none; False, it hears some and has not found the beat; or its beats a minute (set by whoever listens: quark/show/beat.py)

    def emote(self, name: str, t: float) -> None:
        if (self.hurry or self.space_held) and (name in WHOLE or name in BODY_ACTS):
            return
        if self.cfg["moments"] > 0.5 and name in WHOLE:
            if name in self.whole:
                self.whole_act, self._emote, self._act = (name, t), None, None
                return
            name = WHOLE[name]
        if name in EMOTES or name in POSES or name in ACTS:
            self._emote = (name, t)
            self._act = [name, t, 0.0, self.yaw, 0] if name in BODY_ACTS else None

    def look_at(self, what, t0: float, seconds: float) -> None:
        """Look at a thing (a track id, or a point) for a moment, while speaking of it, then back to the person."""
        self._deictic = (what, t0, t0 + seconds)

    def reflex(self, pool: tuple) -> str:
        """One of a few like sounds, never the same as last time, a shade different each time."""
        k = [x for x in pool if x != self._last_reflex]
        self._last_reflex = k[int(self.rng.integers(len(k)))]
        return f"{self._last_reflex}~{int(self.rng.integers(1, 4))}"

    def set_manner(self, name: str) -> None:
        if name in MANNERS:
            self.manner = name

    # ------------------------------------------------------------ one step

    def _update_tracks(self, p: Percept) -> None:
        t = p.t
        for s in p.seen:
            ang = self.yaw + s.bearing
            pos = self.pos + s.distance * np.array([math.cos(ang), math.sin(ang)])
            z = HEAD_Z + s.distance * math.tan(s.elevation) if s.kind == "person" else 0.1
            k = self.tracks.get(s.id)
            if k is None:
                self.tracks[s.id] = Track(s.id, s.kind, s.size, pos, z, t, t, s.facing_me, s.moving, solid=s.solid, width=s.radius, face=s.face)
            elif k.radius > 0 or k.box:
                k.seen_t = t  # a place it already knows: where it is does not change
            else:
                a = 0.5  # smooth the noisy estimates
                k.pos = (1 - a) * k.pos + a * pos
                k.z = (1 - a) * k.z + a * z
                k.seen_t, k.facing_me, k.moving, k.face = t, s.facing_me, s.moving, s.face
                if s.sd:  # (the real duck's eyes, robot/mind/people.py: they may see only later that somebody is a child)
                    k.size = s.size
        if self.crossings:
            self.crossings.observe(self, p)
        keep_places = self.cfg["places"] > 0.5  # a pond does not wander off
        for id in [i for i, k in self.tracks.items() if t - k.seen_t > 30.0 and not (keep_places and k.kind == "obstacle")]:
            if keep_places and self.tracks[id].kind in ("toy", "thing"):
                continue  # nor does a toy on the floor, or a shoe: it remembers where it saw them
            del self.tracks[id]

    def _emote_offset(self, t: float) -> tuple[np.ndarray, float]:
        """(offsets for neck pitch, head pitch, head yaw, head roll; extra turn rate) from the running emote."""
        if self._emote is None:
            return np.zeros(4), 0.0
        name, t0 = self._emote
        if name in POSES:  # a held pose: in over BLEND, hold, out over BLEND
            off, hold = POSES[name]
            dt_ = t - t0
            if dt_ >= hold + 2 * BLEND:
                self._emote = None
                return np.zeros(4), 0.0
            env = min(1.0, dt_ / BLEND, (hold + 2 * BLEND - dt_) / BLEND)
            env = 0.5 - 0.5 * math.cos(math.pi * max(env, 0.0))  # eased
            out = np.asarray(off, dtype=float) * env
            if name == "happy":  # and a quick little waggle of the head, which shows even when it cannot lift it
                out[3] += 0.13 * math.sin(2 * math.pi * 2.2 * dt_) * env
            elif name == "surprised":
                out[3] += 0.10 * env
            return out, 0.0
        if name in ACTS:
            return self._act_offset(name, t, t0)
        dur = EMOTES[name]
        u = (t - t0) / dur
        if u >= 1.0:
            self._emote = None
            return np.zeros(4), 0.0
        env = math.sin(math.pi * u)
        off, turn = np.zeros(4), 0.0
        if name == "nod":
            off[1] = 0.35 * math.sin(4 * math.pi * u) * env
        elif name == "shake":
            off[2] = 0.45 * math.sin(4 * math.pi * u) * env
        elif name == "tilt":
            off[3] = 0.4 * env
        elif name == "wiggle":
            turn = 0.9 * math.sin(6 * math.pi * u) * env
            off[3] = 0.2 * math.sin(6 * math.pi * u) * env
        elif name == "bow":
            off[0], off[1] = 0.7 * env, 0.3 * env
        elif name == "wonder":
            off[0], off[1], off[3] = -0.3 * env, -0.5 * env, 0.15 * env
        elif name == "droop":
            off[0], off[1] = 0.8 * env, 0.4 * env
        elif name == "perk":
            off[0], off[1] = -0.3 * env, -0.3 * env
        return off, turn

    def _act_offset(self, name: str, t: float, t0: float) -> tuple[np.ndarray, float]:
        """Generation 16's acts: head offsets and turn rate. A whole-body act has the legs to itself (see _control)."""
        off, turn, dt_, most = np.zeros(4), 0.0, t - t0, ACTS[name]
        u = dt_ / most
        if u >= 1.0:
            self._emote = self._act = None
            return off, 0.0
        env = 0.5 - 0.5 * math.cos(math.pi * min(1.0, dt_ / 0.3, (most - dt_) / 0.3))
        if name == "double_take":  # away, and sharply back
            off[2] = 0.75 * env * (1.0 if dt_ < 0.75 else 0.0)
            off[1] = -0.12 * env * (dt_ >= 0.75)
        elif name == "peek":  # down behind nothing, then up from under
            off[0] = (0.75 if dt_ < 1.3 else 0.35) * env
            off[1] = (0.25 if dt_ < 1.3 else -0.35) * env
        elif name == "lean_in":
            off[0], off[1], off[3] = 0.45 * env, -0.10 * env, 0.14 * env
        elif name == "look_round":
            off[2] = env * 0.85 * (1.0 if dt_ < 1.4 else -1.0)
        elif name == "sniff":
            off[0], off[1] = 0.30 * env, (0.22 + 0.20 * math.sin(2 * math.pi * 2.0 * dt_)) * env
        elif name == "chin_up":
            off[0], off[1], off[3] = -0.34 * env, -0.45 * env, -0.10 * env
        elif self._act is not None:
            a = self._act
            a[2] += wrap(self.yaw - a[3])
            a[3] = self.yaw
            top = min(self.cfg["turn_max"], 0.9)
            if name == "spin":
                if abs(a[2]) > 2 * math.pi - 0.35:
                    self._emote = self._act = None
                    return off, 0.0
                turn = top
                off[1] = -0.15 * env
            elif name == "turn_away":  # round until its back is to them, a wait, a look over the shoulder
                if a[4] == 0:
                    turn = top
                    if abs(a[2]) > 2.3:
                        a[4] = t
                elif t - a[4] > 2.6:
                    self._emote = self._act = None
                    return off, 0.0
                elif t - a[4] > 1.2:
                    off[2], off[3] = 1.0, 0.15
            elif name == "dance":
                turn = 0.55 * math.sin(2 * math.pi * 0.8 * dt_) * env
                off[3] = 0.28 * math.sin(2 * math.pi * 0.8 * dt_) * env
                off[1] = 0.22 * math.sin(2 * math.pi * 1.6 * dt_) * env
        return off, turn

    def step(self, p: Percept, body_state) -> Decision:
        t = p.t
        self.pos, self.yaw = body_state.pos[:2].copy(), body_state.yaw
        if self.steer is not None:
            self.steer.feel(self.yaw, self.dt, float(self._cmd[2]))
        self.eyes = body_state.head_pos[:2].copy()  # where it looks from: the head is carried some centimetres in front of the body's middle
        self.face = body_state.head_dir.copy()
        self.down = bool(getattr(body_state, "down", False))
        if p.voice_bearing is not None and not p.self_speaking:
            self.heard_t = t
        if self.goal.kind == "do" and self.cfg["skills"] > 0.5 and body_state.fell:
            self.plan.fell(self, t)
        self._update_tracks(p)
        # The fast listener and the recogniser can report the same call
        # seconds apart. A named stop can confirm an uncertain first alert
        # during debounce. Never treat it as a request to approach.
        named_stop = self.cfg["clarify"] >= .5 and any(h.named and says_stop(h.text) for h in p.heard)
        if self.cfg["stop_word"] > 0.5:
            if named_stop and (self.goal.kind != "stay" or self.pause_t > t or t - self.halt_t > 3.):
                self.halt(t, True)
            elif p.stop:
                self.halt(t, p.stop == "sure")
            elif t - self.halt_t > 3.0 and any(says_stop(h.text) and (h.named or h.speaker or (self.cfg["lines"] > 0.5 and any(k.kind == "person" and t - k.seen_t < 4.0 for k in self.tracks.values()))) for h in p.heard):  # the small listener missed it, and the ear for words has it
                self.halt(t, True)
        ask, chirp = None, None
        cfg = self.cfg
        if p.voice_bearing is not None:
            ang = self.yaw + p.voice_bearing
            who = self.tracks.get(p.voice_id) if p.voice_id else None
            self.voice_point = who.pos.copy() if who is not None else self.pos + 3.0 * np.array([math.cos(ang), math.sin(ang)]) if p.voice_placed else None

        # words arrived: is it for me, and is it worth the brain?
        for h in p.heard:
            who = self.tracks.get(h.speaker) if h.speaker else None
            near = who is not None and float(np.hypot(*(who.pos - self.pos))) < 4.0
            in_talk = self.focus is not None and h.speaker == self.focus and t - self.last_exchange < 12.0
            if cfg["addressee"] > 0.5:
                mine = h.named or in_talk or (near and who.facing_me)
            else:
                mine = h.named or in_talk or (near and (who.facing_me or h.clarity > 0))
            if cfg["all_ears"] > 0.5 and not mine and who is None and h.clarity > 0:
                # a voice it cannot put a face to, and nobody else in view it could be meant for: that is someone calling it.
                # (Until generation 16 it chirped at such a call and then dropped the words unless its own name had come
                # through: 48 of 446 lines spoken to it in generation 15's examination never reached its brain.)
                mine = not any(k.kind == "person" and t - k.seen_t < 1.0 and k.id != self.focus for k in self.tracks.values())
            sure = True
            if cfg["knows"] > 0.5:
                # Was it meant for me? Named, or said to my face, or by whoever I am talking with (unless I can see them saying it
                # to somebody else): yes. Otherwise I cannot always tell: from down here a face is often out of view. With nobody
                # else about, or when I cannot see which way they are looking, the brain is asked, and told that it may not have
                # been. (Built this way after a scene in which five lines from somebody a metre away never reached the brain.)
                seen_now = who is not None and t - who.seen_t < 0.6
                others = any(k.kind == "person" and (who is None or k.id != who.id) and t - k.seen_t < 12.0 for k in self.tracks.values())
                elsewhere = seen_now and not who.facing_me and (who.face or cfg["lines"] < 0.5)  # in view, and looking at something else
                away = elsewhere and others
                sure = h.named or (who is not None and who.facing_me) or (in_talk and not away) or (h.clarity > 0 and not others and not elsewhere)
                mine = sure or (h.clarity > 0 and not away)
                if cfg["lines"] > 0.5 and not mine and not away and not self.thinking:
                    mine, sure = True, not others  # not one word came through: that somebody spoke, it knows
                if mine and not sure and self.thinking:
                    mine = False  # an answer to somebody is on its way: this does not push it aside
                    if cfg["lines"] > 0.5 and h.clarity > 0:
                        self.waits = dict(reason="heard", heard=h, about=h.speaker, sure=False)  # (it waits its turn: sim.py)
            if mine:
                if who is not None:
                    self.focus = who.id
                    if cfg["beats"] > 0.5:
                        who.greeted = True  # they are already talking: no hello for having "come up" to it
                self.last_exchange = t
                ask = dict(reason="heard", heard=h, about=h.speaker, sure=sure)
                if (cfg["called_reflex"] > 0.5 and h.named and who is None
                        and self.goal.kind in ("free", "stay", "explore")
                        and not (cfg["clarify"] >= .5 and (named_stop or p.stop))):
                    from .routine import in_place
                    if not cfg.get("teachable") or not in_place(
                            h.text, considerate=cfg["considerate"] >= .5, repair_turns=cfg["repair_turns"] >= .5,
                            continuity=cfg["continuity"] >= .5, clarify=cfg["clarify"] >= .5, clarity=h.clarity,
                            improve_dialogue=cfg["improve_dialogue"] >= .5, respect_space=cfg["respect_space"] >= .5):
                        self.goal = Goal("come", None, t)  # someone out of view called: turn and go and look
                if cfg["reflex"] > 0.5:  # the thinking beat: a pose and a low hum a moment after they stop (react_stop)
                    self._think_at = t + float(self.rng.uniform(0.05, 0.2))
                elif t - self._last_chirp > 2.0:
                    chirp, self._last_chirp = ("hm?" if h.clarity < 0.5 else "mm"), t
        # someone new came up and looks at me: worth a hello, if not already in a conversation
        if ask is None and not self.thinking and t - self.last_exchange > 6.0 and t - self._last_greet > 8.0 and (cfg["beats"] <= 0.5 or p.voice_bearing is None):
            for k in self.tracks.values():
                if k.kind == "person" and not k.greeted and k.facing_me and t - k.seen_t < 0.5 and float(np.hypot(*(k.pos - self.pos))) < 2.5 \
                        and t - k.first_t > (0.6 if cfg["beats"] <= 0.5 else 2.0):  # (a moment longer from generation 16: most people who come up speak first)
                    k.greeted, self.focus, self.last_exchange, self._last_greet = True, k.id, t, t
                    ask = dict(reason="arrival", heard=None, about=k.id)
                    break

        if cfg["reflex"] > 0.5:
            voice = p.voice_bearing is not None and not p.self_speaking
            if voice and not self._voice_was:  # a voice has just started
                who = self.tracks.get(p.voice_id) if p.voice_id else None
                with_them = who is not None and who.id == self.focus and t - self.last_exchange < 15.0
                nobody = who is None and not any(k.kind == "person" and t - k.seen_t < 1.0 for k in self.tracks.values())
                # a sound only if it is being spoken to (they are looking at it, or it is in talk with them, or a call from
                # out of sight when nobody is about), and never when it is keeping quiet (energy held low by the brain)
                if ((who is not None and who.facing_me) or with_them or nobody) and self.mood["energy"] >= 0.3 and t - self._last_chirp > 1.5:
                    if cfg["beats"] <= 0.5:
                        chirp, self._last_chirp = "oh", t
                    elif not with_them or t - self._reflex_talk > 9.0 or self.rng.random() < 0.35:
                        # when it is called, always; in the middle of a conversation the turn of its head mostly says it
                        chirp, self._last_chirp, self._reflex_talk = self.reflex(REFLEX_OH), t, t
                if self._emote is None and nobody:
                    self._emote = ("perk", t)  # ears up: a voice, and nobody in sight
            self._voice_was = voice
            if self._think_at is not None and t >= self._think_at:
                self._think_at = None
                if self.thinking and not p.self_speaking and self._act is None:
                    self._emote = ("thinking", t)
                    if self.mood["energy"] >= 0.3 and t - self._last_chirp > 0.6:
                        if cfg["beats"] <= 0.5:
                            chirp, self._last_chirp = "hum", t
                        else:
                            # a hum says "I heard you" to somebody who cannot see it thinking: always to a voice from out of sight or
                            # across the room, about half the time to somebody close by, who can see its head go up and aside
                            who = self.tracks.get(self.focus) if self.focus else None
                            close = who is not None and t - who.seen_t < 1.0 and float(np.hypot(*(who.pos - self.pos))) < 1.8
                            if not close or self.rng.random() < cfg["hum"]:
                                chirp, self._last_chirp = self.reflex(REFLEX_HUM), t
            if self._emote is not None and self._emote[0] == "thinking":
                # eyes back on them just before the words come (look, then speak); the pose is held for as long as the thinking takes
                due = self.reply_due
                if p.self_speaking or (due is not None and t >= due - 0.45):
                    self._emote = None
                elif due is not None and t - self._emote[1] > BLEND + 0.4:
                    self._emote = ("thinking", t - BLEND - 0.4)  # still thinking: hold
        choice = self.policy(self, p)
        if (cfg["continuity"] >= .5 and self.goal.kind == "free" and choice.mode == "attending"
                and choice.move == "approach" and choice.move_target is not None
                and math.dist(self.pos, choice.move_target[:2]) >= choice.stop_distance):
            # The nine-second conversational focus is not a request to
            # approach. Keep facing them. Explicit goals, stepping back
            # for space and the later safety checks are independent.
            choice.move = "face"
        # Keep the side in view throughout a planned pivot. The social
        # glance back is optional. Listening and stops still take priority.
        if cfg["look_back"] > 0.5 and not choice.preview:
            self._look_back(choice, t)
        if self.where is not None and not (g_do(self) and self.plan.playing() is not None):
            self._look_for_marks(choice, t)
        if cfg["peer"] > 0.0:
            self._peer(choice, p)
        if cfg["face_talk"] > 0.5 and (p.self_speaking or (self.reply_due is not None and t >= self.reply_due - 0.45)):
            self._talk_to(choice, t)
        else:
            if self._talk_stop is not None:
                self._talk_stop, self._talk_end = None, t
            if cfg["face_talk"] > 0.5 and self.thinking and t - self.heard_t < 6.0:
                self._look_for_them(choice, t)
        if not (self.thinking or p.self_speaking):
            self._seek = None
        elif cfg["stand_back"] > 0.5:
            self._step_back(choice, t)
        return Decision(self._control(choice, p, body_state), choice, ask, chirp)

    def _talk_to(self, c: Choice, t: float) -> None:
        """It is speaking, or about to: its face goes to whom it speaks to. Until generation 19 it talked to people over its shoulder: on
        errands they saw its face for 16% of what it said, and hardly ever while it walked. If they are further round than its neck goes, its
        legs stop for the sentence and it turns to them; the plan waits."""
        doing = c.mode == "doing" and self.goal.kind == "do" and self.cfg["skills"] > 0.5
        if g_do(self) and self.plan.playing() is not None:
            return  # (whom a game looks at is part of the game: with its back turned, it keeps it turned)
        k = self.tracks.get((self.plan.you if doing else None) or self.focus or "")
        if k is None or k.kind != "person" or t - k.seen_t > 20.0:
            near = [q for q in self.tracks.values() if q.kind == "person" and t - q.seen_t < 5.0]
            k = min(near, key=lambda q: float(np.hypot(*(q.pos - self.pos)))) if near else None
        if k is None and t - self.heard_t < 15.0:
            return self._look_for_them(c, t)
        if k is None or c.mode in ("listening", "resting") or self._act is not None:
            return
        if doing and self.plan.you is None:
            self.plan.you = k.id  # (now it knows whom it is doing it for)
        self.focus = self.focus or k.id
        if doing and self.skills.what == "push" and 0 <= self.plan.i < len(self.plan.steps) and self.plan.steps[self.plan.i][0]["m"] in ("push", "kick") and self.skills.phase != "around":
            return  # (its foot is on its way to the ball)
        c.attend, c.gaze_point = k.id, None
        if self.hurry:
            return
        b = wrap(math.atan2(k.pos[1] - self.pos[1], k.pos[0] - self.pos[0]) - self.yaw)
        if c.move in ("approach", "follow", "goto", "wander", "drive", "search") and abs(b) > (1.25 if self._talk_stop is None else 0.9) and (self._talk_stop is not None or t - self._talk_end > TURNS_BACK):
            self._talk_stop = t
        if self._talk_stop is not None and t - self._talk_stop < 12.0 and c.move != "still":
            c.move, c.move_target, c.drive = "face", k.pos, ()
            if doing:
                self.plan.hold(t)

    @staticmethod
    def close_to(k: Track) -> float:
        """How near it comes to somebody who has called it to them, m from their middle."""
        return 0.45 if k.size == "small" else 0.75

    def face_gap(self, k: Track) -> float:
        """How far from somebody it stands to see their face, and to show them its own. Its head goes no more than 25 degrees up, its eyes are 38 cm above the
        floor; so far off, its face points to within 17 degrees of theirs. 1.4 m from a grown-up on their feet, 0.9 from a six-year-old, 0.6 from somebody on the floor."""
        return float(np.clip((k.z - 0.36) / math.tan(math.radians(42.0)), 0.60, 1.45)) if k.kind == "person" else TALK_DISTANCE

    def _step_back(self, c: Choice, t: float) -> None:
        """Sent to somebody it goes to within arm's reach of them; to talk, it takes a small step back and looks up."""
        k = self.tracks.get(c.attend or "")
        if k is None or k.kind != "person" or t - k.seen_t > 2.0 or self._act is not None or c.mode in ("listening", "resting"):
            return
        if c.move not in ("stay", "face") and not (c.move == "drive" and not any(abs(v) > 0.02 for v in c.drive)):
            return
        d = k.pos - self.pos
        if float(np.hypot(*d)) < self.face_gap(k) - 0.10 and abs(wrap(math.atan2(d[1], d[0]) - self.yaw)) < 0.6 and self._back_free():
            c.move, c.move_target, c.stop_distance = "approach", k.pos, self.face_gap(k)
            if c.mode == "doing" and self.goal.kind == "do" and self.cfg["skills"] > 0.5:
                self.plan.hold(t)

    def _back_free(self) -> bool:
        """It has no eyes behind it: backwards it goes at most 15 cm, and only over floor that it has just walked on."""
        if self._came is None or abs(wrap(self.yaw - self._came[1])) > 0.4 or self._came[2] < 0.15:
            return False
        ahead = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        v = self.pos - self._came[0]
        return float(v @ ahead) > -0.15 and float(abs(v @ np.array([-ahead[1], ahead[0]]))) < 0.12

    def route_pending(self, t):
        """The camera should keep watching during a brake or lateral step.
        Keep this separate from actual walking noise at the microphones.
        """
        return self._route_requested or math.hypot(*self._cmd[:2]) > .03 or t < self.crossings.until or (
            self.cfg["turn_care"] >= .5 and t < max(self.crossings.turn_until.values()))

    def allow_turn(self, t, rate):
        """Also used by the final approach to a ball."""
        return not (self.space_held or self.voice_paused) and not self.crossings.turn_blocked(self, t, rate)

    def allow_adjustment(self, t, vx, vy):
        """The live port can deflect a step or back off a very close person.
        Its final request must still respect a stop, the map and other people.
        """
        if self.space_held or self.hold_feet or (vx < 0.0 and (self.rear_drop or self._reverse_blocked(t, vx, vy))):
            return False
        if self.cfg["watch_route"] >= .5:
            # A deflection at the port can otherwise reintroduce side travel
            # across a ledge after both rangers have already been checked.
            if (self.front_drop and vx > 0.) or ((self.front_drop or self.rear_drop) and abs(vy) > 1e-9):
                return False
        return not self.crossings.blocked(self, t, vx, vy, remember=False)

    def _reverse_blocked(self, t: float, vx: float = -1.0, vy: float = 0.0) -> bool:
        """Would the next 15 cm bring us closer to someone inside their space or a mapped drop?"""
        from .skills import EDGE

        a = self.yaw + math.atan2(vy, vx)
        way = np.array([math.cos(a), math.sin(a)])
        for k in self.tracks.values():
            if k.kind == "person" and t - k.seen_t < (3.0 if self.where is None or k.moving else 8.0):
                # Use the route planner's memory windows and leave children its wider berth.
                room = max(self.cfg["personal_space"], 0.60 if k.size == "small" else 0.0)
                v = k.pos[:2] - self.pos
            elif k.kind == "obstacle" and k.size == "stairs_down":
                room = EDGE
                v = k.pos[:2] - self.pos
                if k.box:
                    v -= np.clip(v, -np.asarray(k.box), k.box)
                else:
                    room += k.radius
            else:
                continue
            # Project onto the normal to the nearest face, so diagonal travel along a wide stair still counts.
            # A positive projection closes the gap. Someone in front must not prevent backing away.
            gap, closing = math.hypot(*v), float(v @ way)
            if gap == 0.0 or (closing > 1e-9 and gap - 0.15 * closing / gap < room):
                return True
        return False

    def _look_for_them(self, c: Choice, t: float) -> None:
        """Somebody has spoken to it whom it does not see. While they speak it keeps still, to hear them; now, while it thinks of an answer and as
        it gives it, it turns round to look for them. (Its ears cannot tell where from; whoever it does not see is behind it, more likely than not.)"""
        if self.hurry:
            return
        if any(k.kind == "person" and t - k.seen_t < 4.0 for k in self.tracks.values()) or c.mode in ("listening", "resting") or self._act is not None:
            return
        if g_do(self) and (self.plan.playing() is not None or (self._seek is None and t - self._talk_end < TURNS_BACK)):
            return
        if self._seek is None:
            self._talk_end = t
            self._seek = dict(way=1.0 if self.back_rng.random() < 0.5 else -1.0, turned=0.0, yaw=self.yaw)
        s = self._seek
        s["turned"] += abs(wrap(self.yaw - s["yaw"]))
        s["yaw"] = self.yaw
        if s["turned"] > 6.6:
            return  # once round, and nobody
        a = self.yaw + 1.0 * s["way"]
        c.attend, c.gaze_point = None, np.array([self.pos[0] + 2 * math.cos(a), self.pos[1] + 2 * math.sin(a), 0.9])
        if c.mode == "doing" and self.goal.kind == "do" and self.cfg["skills"] > 0.5:
            self.plan.hold(t)
        c.move, c.move_target, c.drive = "drive", None, (0.0, 1.1 * s["way"], 0.0)

    def _look_back(self, c: Choice, t: float) -> None:
        """Busy, it still looks back at its person now and then, as a dog does. The rule is the playground's,
        where it is written out: setting out, its eyes stay on them for a moment; on the way, a look every few seconds, when the neck reaches them
        and the floor can spare its eyes. Never while it follows the ball."""
        step = self.plan.steps[self.plan.i][0]["m"] if self.goal.kind == "do" and self.cfg["skills"] > 0.5 and 0 <= self.plan.i < len(self.plan.steps) else None
        errand = step in ("go", "path", "ring", "ahead", "back", "side", "turn") if step else self.goal.kind in ("goto", "rest")
        k = self.tracks.get((self.plan.you if step else None) or self.focus or "")
        if not errand:
            self._back = None  # (the next errand begins with a look)
            return
        if k is None or k.kind != "person" or c.mode in ("listening", "arrived", "resting"):
            return
        if self._back is None:
            self._back = dict(due=t, until=t, first=t)
        b = self._back
        if c.attend == k.id:
            b["due"] = max(b["due"], t + BACK["every"][0])
            return
        d = k.pos - self.pos
        reaches = abs(wrap(math.atan2(d[1], d[0]) - self.yaw)) < BACK["reach"] and float(np.hypot(*d)) < BACK["far"]
        setting_out = t - b["first"] < 0.3
        if t >= b["until"] and t >= b["due"] and reaches and self._open_to(k.pos) and (setting_out or self._eyes_to_spare(t)):
            b["until"] = t + (BACK["first"] if setting_out else float(self.back_rng.uniform(*BACK["long"])))
            b["due"] = b["until"] + float(self.back_rng.uniform(*BACK["every"]))
        if t < b["until"] and reaches:
            c.attend, c.gaze_point = k.id, None

    def _peer(self, c: Choice, p: Percept) -> None:
        """Look across the walk when the head is free. Give priority to a
        conversation, a gesture, finding the ball and checking a landmark.
        """
        t = p.t
        step = self.plan.steps[self.plan.i][0]["m"] if self.goal.kind == "do" and self.cfg["skills"] > 0.5 and 0 <= self.plan.i < len(self.plan.steps) else ""
        busy = (self._back is not None and t < self._back["until"]) or (self._mark is not None and t < self._mark[1]) or p.self_speaking or p.voice_bearing is not None or (self.reply_due is not None and t > self.reply_due - 0.5)
        if self.cfg["watch_steps"] >= .5:
            c.survey = not (busy or c.preview or c.attend is not None or c.gaze_point is not None
                            or self._emote or self._act or self._deictic or getattr(p, "stop", "")
                            or step in ("push", "kick", "look", "find", "tell")
                            or c.mode in ("listening", "searching"))
            if self.cfg["check_departure"] >= .5:
                forward = c.move == "drive" and bool(c.drive) and c.drive[0] > .04
                if c.move in ("approach", "follow", "goto", "wander") and c.move_target is not None:
                    delta = np.asarray(c.move_target[:2]) - self.pos
                    err = wrap(math.atan2(delta[1], delta[0]) - self.yaw)
                    forward = abs(err) < .7 and math.hypot(*delta) > c.stop_distance + .08
                checking = c.survey and forward and not self.space_held and not self.hurry and t >= self.pause_t
                aim = self.crossings.before_walk(self, t, checking)
                if aim is not None:
                    if math.hypot(*self._cmd[:2]) <= .05:
                        self._peer_t = t
                    a = self.yaw + aim
                    c.gaze_point = np.array([self.pos[0]+1.3*math.cos(a), self.pos[1]+1.3*math.sin(a), .12])
                    return
            if not c.survey:
                self._peer_t = t
                return
        ball = step in ("push", "kick") and getattr(self.skills, "phase", "around") != "around"
        walks = float(np.hypot(*self._cmd[:2])) > 0.05 and abs(float(self._cmd[2])) < 0.9
        if c.attend is not None or busy or ball or not walks or step in ("look", "find", "tell") or c.mode in ("listening", "searching") or (step in ("push", "kick") and getattr(self.skills, "ball", None) is None):
            self._peer_t = t
            return
        if c.survey and self._cmd[0] > .05:
            # Start looking along the walk, ease out to each side and
            # slow near the ends. Reversing in jumps loses fast frames.
            side = math.sin(math.pi * (t - self._peer_t) / 1.4)
            look = (.79 if self.cfg["room_ahead"] >= .5 else .63) * side
            if self.cfg["room_ahead"] >= .5:
                look = self.crossings.side_look(self, t, look)
            a = self.yaw + look
            c.gaze_point = np.array([self.pos[0] + 1.3 * math.cos(a), self.pos[1] + 1.3 * math.sin(a), .12])
            return
        k = int((t - self._peer_t) / 1.0) % 4
        if k in (1, 3):
            # Keep the route in the camera during side glances. The head
            # still has to turn back before it can see the opposite side.
            peer = min(.43, self.cfg["peer"]) if self.crossings else self.cfg["peer"]
            a = self.yaw + peer * (1.0 if k == 1 else -1.0)
            c.gaze_point = np.array([self.pos[0] + 1.3 * math.cos(a), self.pos[1] + 1.3 * math.sin(a), .12])

    def _look_for_marks(self, c: Choice, t: float) -> None:
        """On its way it looks up now and then at something that tells it where it is: a printed tag, or the thing it is walking round. The less sure of its place, the oftener. Quite unsure,
        it stands still for it."""
        w, m = self.where, self._mark
        going = c.move in ("drive", "goto", "approach", "follow", "wander", "backoff") or c.mode in ("doing", "going", "coming", "pottering", "searching")
        busy = self.goal.kind == "do" and self.cfg["skills"] > 0.5 and 0 <= self.plan.i < len(self.plan.steps)
        step = self.plan.steps[self.plan.i][0]["m"] if busy else ""
        if not going or c.mode == "listening" or step in ("push", "kick", "find", "tell", "look", "say", "wait", "until", "act"):
            self._mark = None
            return
        if m is not None and t < m[1]:
            c.attend, c.gaze_point = None, m[0]
            if m[2]:
                c.move, c.move_target = "still", None
            return
        if busy and self.plan.checked is not None and (self.cfg["comes_back"] < 0.5 or t - self.plan.check_t < 0.1) and marks_near(w, t):  # it is there, as it reckons, and makes sure
            c.attend, c.gaze_point, c.move, c.move_target = None, marks_near(w, t)[int(2 * t) % len(marks_near(w, t))][1], "still", None
            return
        rest = 1.2 if w.unsure else 2.6
        if t < self._mark_t + rest:
            return
        marks = w.marks(t)
        if step == "ring":  # the thing it goes round will do, and is always there
            k = self.skills.to.track if getattr(self.skills, "to", None) is not None else None
            if k is not None:
                marks = [(0.5, np.array([*self.skills.nearest(k, self.pos), 0.05]))] + marks
        if not marks or marks[0][0] < 0.05:
            return
        stand = w.unsure and t - self._stood_t > 6.0
        if stand:
            self._stood_t = t
        self._mark, self._mark_t = (marks[0][1], t + (1.6 if stand else 0.9), stand), t + (1.6 if stand else 0.9)
        c.attend, c.gaze_point = None, self._mark[0]

    def _open_to(self, at) -> bool:
        """Is there no wall and nothing tall that it knows of between it and there?"""
        for k in self.tracks.values():
            if k.kind == "obstacle" and k.solid and k.box and k.size in ("wall", "stairs_up", "bookshelf", "counter"):
                p = self.pos + np.linspace(0.05, 0.95, 40)[:, None] * (np.asarray(at) - self.pos)
                if (np.abs(p - k.pos) < np.asarray(k.box)).all(axis=1).any():
                    return False
        return True

    def _eyes_to_spare(self, t: float) -> bool:
        """It has room to its sides, is not turning fast, and is not about to step over an edge."""
        from ..house import RUG, THRESHOLD, _in

        if abs(float(self._cmd[2])) > BACK["turning"]:
            return False
        if self.cfg["skills"] > 0.5 and float(self.skills.ground(self, t).room([self.pos])[0]) < BACK["room"] - 0.17:  # (Ground takes off the 17 cm it needs itself)
            return False
        v = self._cmd[:2]
        a = self.yaw + (math.atan2(v[1], v[0]) if float(np.hypot(*v)) > 0.03 else 0.0)
        known = {k.size for k in self.tracks.values() if k.kind == "obstacle"}
        rug = next((k for k in self.tracks.values() if k.size == "rug" and k.box), None)  # (as it knows it from its own map)
        on = (lambda q: (rug is not None and bool((np.abs(np.asarray(q) - rug.pos) < np.asarray(rug.box)).all()),)) if self.cfg["where"] > 0.5 else lambda q: ("rug" in known and _in(RUG, *q), "rug" in known and abs(q[0] - THRESHOLD["x"]) < THRESHOLD["half_width"] and THRESHOLD["y0"] < q[1] < THRESHOLD["y1"])
        here = on(self.pos)
        return all(on(self.pos + r * np.array([math.cos(a), math.sin(a)])) == here for r in (0.08, 0.16, 0.26))

    # ------------------------------------------------------------ steering round things

    def _hazards(self, t: float, skip: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What is in the way, as points with a radius and the room it needs on that account: the outlines of things it
        knows from before (a house's furniture and walls), things it has seen (a chair, a toy), and people it can see.
        Past furniture and people it is its whole body that must fit (16 cm from its middle); past a toy on the floor
        only its feet (11 cm)."""
        known = [k for k in self.tracks.values() if k.kind == "obstacle" and k.solid and (k.radius > 0 or k.box)]
        if self._shapes[0] != len(known) or self._shapes[1] is None:  # (None: it knows of nothing at all yet)
            pts, rad = [], []
            for k in known:
                if k.box:  # points along its outline, 10 cm apart
                    hx, hy = k.box
                    nx, ny = max(2, int(2 * hx / 0.1) + 1), max(2, int(2 * hy / 0.1) + 1)
                    xs, ys = np.linspace(-hx, hx, nx), np.linspace(-hy, hy, ny)
                    edge = [(x, sy * hy) for x in xs for sy in (-1, 1)] + [(sx * hx, y) for y in ys for sx in (-1, 1)]
                    pts += [k.pos + e for e in edge]
                    rad += [0.05] * len(edge)
                else:
                    pts.append(k.pos)
                    rad.append(k.radius)
            self._shapes = (len(known), np.array(pts).reshape(-1, 2), np.array(rad))
        pts, rad, own = [self._shapes[1]], [self._shapes[2]], [np.full(len(self._shapes[2]), 0.16)]
        me = self.pos
        for k in self.tracks.values():
            if k.id in skip:
                continue
            if k.kind == "obstacle" and k.solid and not (k.radius > 0 or k.box) and t - k.seen_t < 20.0:
                away = k.pos - me  # what was seen is its near edge: its middle is half its size further on
                pts.append((k.pos + away / (float(np.hypot(*away)) + 1e-9) * k.width)[None])
                rad.append([max(k.width, 0.05)])
                own.append([0.16])
            elif k.kind == "toy":
                pts.append(k.pos[None])
                rad.append([k.width])
                own.append([0.11])
            elif k.kind == "person" and t - k.seen_t < 1.0:
                pts.append(k.pos[None])
                rad.append([0.2])
                own.append([0.16])
        if self.against is not None:  # (its map is a few centimetres out, and so is its place: as quark/mind/skills.py ``ground`` has it)
            own[0] = own[0] + 0.035
        if self.against is not None and self.against.felt:
            pts.append(np.array(self.against.felt))
            rad.append(np.full(len(self.against.felt), 0.05))
            own.append(np.full(len(self.against.felt), 0.195))
        return np.concatenate(pts), np.concatenate(rad), np.concatenate(own)

    def _steer_round(self, target: np.ndarray, t: float, skip: tuple) -> tuple[float | None, bool]:
        """The direction to walk in (world angle) to get to ``target`` without touching what is in the way: straight at
        it if the way is clear, otherwise just past the edge of what blocks it, on the side that turns it least (and
        the same side as a moment ago). If nothing is wide enough with air to spare it tries without the air, then
        squeezing (the second value says so: go slowly). None: there is no way through within reach."""
        me = self.pos
        d = target - me
        dist = float(np.hypot(*d))
        aim = math.atan2(d[1], d[0])
        pts, rad, own = self._hazards(t, skip)
        if not len(pts):
            return aim, False
        v = pts - me
        dh = np.hypot(v[:, 0], v[:, 1])
        near = (dh - rad < 0.9) & (dh - rad < dist - 0.05)  # close enough to matter, and nearer than where it is going
        if not near.any():
            self._avoid *= 0.9
            return aim, False
        v, dh, rad, own = v[near], dh[near], rad[near], own[near]
        ang = (np.arctan2(v[:, 1], v[:, 0]) - aim + math.pi) % (2 * math.pi) - math.pi
        for tight, room in enumerate((own + self.cfg["avoid_clear"], own, 0.65 * own)):
            half = np.arcsin(np.clip((rad + room) / np.maximum(dh, 1e-6), 0.0, 1.0))
            lo, hi = ang - half, ang + half
            if not ((lo < 0) & (hi > 0)).any():
                self._avoid *= 0.9
                return aim, tight > 0
            cands = np.concatenate([lo - 0.04, hi + 0.04])
            cands = cands[np.abs(cands) < 2.0]
            free = [c for c in cands if not ((lo < c) & (hi > c)).any()]
            if free:
                best = min(free, key=lambda c: abs(c) + 0.7 * abs(c - self._avoid))
                self._avoid = float(best)
                return aim + float(best), tight > 0
        return None, True

    # ------------------------------------------------------------ controller

    def _control(self, c: Choice, p: Percept, s) -> np.ndarray:
        t, dt = p.t, self.dt
        me, yaw = self.pos, self.yaw
        # where to look
        cfg = self.cfg
        stopped = t < self.pause_t or (t - self.halt_t < 20.0 and (self.goal.t <= self.halt_t or self.goal.kind == "stay") and self.heard_t < self.halt_t + 1.5)
        # A bearing can be a placeholder. This is activity, not a command or
        # a known speaker. Keep the listening exceptions of RulePolicy and
        # run the policy even during a pause so it still sees cancellations.
        listens = (cfg["voice_pause"] >= .5 and not self.hurry
                   and not (g_do(self) and self.plan.playing() is not None))
        self.voice_paused = listens and p.voice_bearing is not None and not p.self_speaking
        if self.voice_paused:
            stopped = True
        if self.space_held:
            # The port or a gesture can otherwise supply its own motion
            # after a stay command. Leave a committed swing to the legs.
            stopped = True
            kick = getattr(self.body, "kick", None)
            if kick and kick.phase and kick.phase != "swing":
                kick.stop(self.body, "told")
            self.whole_act = None
            if self._act:
                self._act = self._emote = None
        scan, wait_turn = 0, False
        if self.crossings and cfg["turn_care"] >= .5:
            # A gesture can take priority over aiming the camera. It cannot
            # stand in for the missing image and grant a blind pivot.
            turn = 0.
            if c.move == "drive" and not (stopped or p.stop):
                forward, rotation, lateral = (*c.drive, 0.)[:3]
                if math.hypot(forward, lateral) < .03:
                    turn = c.preview or rotation
            side, wait_turn = self.crossings.glance(p, turn, confirm=bool(c.preview))
            if (c.attend is None and c.gaze_point is None and self._deictic is None
                    and not (p.self_speaking or self._emote) and p.voice_bearing is None
                    and c.mode != "listening"):
                scan = side
        if c.attend is not None and c.attend in self.tracks:
            k = self.tracks[c.attend]
            look = np.array([k.pos[0], k.pos[1], k.z])
            walking_to = c.move in ("approach", "follow", "goto") and float(np.hypot(*(k.pos - me))) > c.stop_distance + cfg["walk_look_gap"]
            if cfg["walk_look_level"] > 0.5 and walking_to and k.kind == "person":
                look[2] = min(look[2], 0.55)  # on the way to someone: eyes on where it is going, not tipped back at their face
        elif c.gaze_point is not None:
            look = np.asarray(c.gaze_point, dtype=float)
        elif scan:
            a = yaw + scan * .74
            look = np.array([me[0] + 1.3 * math.cos(a), me[1] + 1.3 * math.sin(a), .36])
        else:
            look = np.array([me[0] + 2 * math.cos(yaw), me[1] + 2 * math.sin(yaw), 0.5])
        if self._deictic is not None:
            what, t0_, t1_ = self._deictic
            if t >= t1_:
                self._deictic = None
            elif t >= t0_:
                if isinstance(what, str):
                    k = self.tracks.get(what)
                    if k is not None:
                        q = k.pos if not k.box else k.pos + np.clip(me - k.pos, -np.asarray(k.box), np.asarray(k.box))
                        look = np.array([q[0], q[1], k.z if k.kind == "person" else 0.12])
                else:
                    look = np.asarray(what, dtype=float)
        busy_act = self._act is not None and self._emote is not None
        if busy_act and self._act[0] in ("spin", "turn_away"):  # the head goes round with the body
            look = np.array([me[0] + 2 * math.cos(yaw), me[1] + 2 * math.sin(yaw), 0.5])
        want = look - s.head_pos
        want = want / (np.linalg.norm(want) + 1e-9)
        if cfg["breath"] > 0.5:
            # a real hold: the eyes stay where they are until what they are on has moved more than two and a half degrees
            # (the camera's estimate of where a face is jitters; following every wobble of it is a fidget)
            if self._held is not None and float(np.dot(want, self._held)) > 0.99905:
                want = self._held
            else:
                self._held = want
        tau = cfg["listen_gaze_tau"] if c.mode == "listening" else cfg["gaze_tau"]
        if cfg["saccade"] > 0.5 and float(np.dot(want, self._gaze_dir)) < 0.906:  # more than 25 degrees off: jump
            tau = cfg["gaze_tau"]
        near_face = False
        if cfg["child_care"] > 0.5:  # a head swinging fast next to a face is alarming, and worse for a small child
            near_face = any(k.kind == "person" and t - k.seen_t < 1.0 and float(np.hypot(*(k.pos - me))) < 0.75 for k in self.tracks.values())
            if near_face:
                tau = max(tau, 0.35)
        a = 1.0 - math.exp(-dt / max(tau, 0.02))  # how quickly the eyes get there
        if cfg["hush"] > 0.0 and p.voice_bearing is not None and not p.self_speaking:
            a = min(a, cfg["hush"] * dt / max(math.acos(float(np.clip(np.dot(want, self._gaze_dir), -1.0, 1.0))), 1e-6))
        self._gaze_dir = self._gaze_dir + a * (want - self._gaze_dir)
        self._gaze_dir /= np.linalg.norm(self._gaze_dir) + 1e-9
        head = np.zeros(4)
        aim = self._gaze_dir
        if cfg["face_talk"] > 0.5:  # its trunk leans forward as it stands, and its head with it, by 5 to 14 degrees: what is missing is added (its own pitch it feels)
            up = math.asin(float(np.clip(aim[2], -1.0, 1.0)))
            self._lean = float(np.clip(self._lean + 0.9 * dt * (up - math.asin(float(np.clip(s.head_dir[2], -1.0, 1.0)))), -0.05, 0.35))
            flat, el = float(np.hypot(aim[0], aim[1])), min(up + self._lean, max(up, 0.60))  # (higher than that its neck does not go, and asked for more it only loses the direction)
            aim = np.array([aim[0] / max(flat, 1e-6) * math.cos(el), aim[1] / max(flat, 1e-6) * math.cos(el), math.sin(el)])
        head[:3] = self.body.gaze_command(aim, yaw)
        if cfg["face_talk"] > 0.5 and self._gaze_dir[2] > 0.52 and abs(head[2]) < 0.35:  # as high as it goes: this pose stands 4 degrees higher than the one that the drawing of the neck says is the highest
            head[:2] = (0.0, 0.55)
        head[3] = c.tilt
        ph = self._noise_phase
        down = -1.0 if cfg["true_nod"] > 0.5 else 1.0  # poses and acts are written with positive pitch looking down; on the robot it looks up
        if cfg["breath"] > 0.5:
            # stillness with a pulse: no drift, just a slow breathing nod (slower and deeper when resting), and how it carries its head
            # (downwards only from where it is looking: looking up at a face the neck is at its limit, and a nudge further up
            # makes the limit pull the whole head down)
            rate, depth = (0.20, 0.040) if c.mode == "resting" else (0.25, 0.030)
            up = cfg["face_talk"] > 0.5 and float(self._gaze_dir[2]) > 0.35  # looking up at a grown-up every degree is wanted: no nod, no carriage
            depth = 0.0 if up else depth
            head[0] += down * depth * (1.0 + math.sin(2 * math.pi * rate * t + ph[0]))
            head[1] += down * ((0.0 if up else MANNERS[self.manner]["head"]) + (0.18 if c.mode == "resting" else 0.0))
        else:
            # small life: slow drifting offsets so the head is never frozen
            live = c.liveliness * (0.5 + self.mood["energy"])
            head[1] += 0.03 * live * math.sin(0.9 * t + ph[0])
            head[2] += 0.05 * live * math.sin(0.6 * t + ph[1])
            head[3] += 0.04 * live * math.sin(0.45 * t + ph[2])
        if self.low or self._low:  # (these legs have no crouch: head and neck go down)
            self._low += float(np.clip(self.low - self._low, -2.5 * dt, 2.5 * dt))
            head[0] += down * 0.55 * self._low
            head[1] += down * 0.30 * self._low
        # _peer already skipped a scan for this gesture. Its last tick
        # still counts even if _emote_offset clears the pose below.
        reacting = listens and self._emote is not None and self._emote[1] <= self.heard_t
        e_off, e_turn = self._emote_offset(t)
        busy_act = busy_act and self._act is not None  # (it may have ended just now)
        if cfg["breath"] > 0.5 and float(self._gaze_dir[2]) > 0.15:
            e_off = e_off.copy()  # already looking up at someone: a pose cannot lift the head further (see above), so its lift is dropped
            e_off[:2] = np.maximum(e_off[:2], 0.0)
        head += e_off * np.array([down, down, 1.0, 1.0])

        # where to go
        vx = wz = vy = 0.0
        if c.move in ("approach", "follow", "goto", "wander") and c.move_target is not None:
            d = np.asarray(c.move_target[:2]) - me
            dist = float(np.hypot(*d))
            err = wrap(math.atan2(d[1], d[0]) - yaw)
            no_way = tight = False
            if cfg["avoid"] > 0.5 and dist - c.stop_distance > 0.08:  # steer round what stands between it and there
                if c.move == "goto" and cfg["skills"] > 0.5 and hasattr(getattr(self, "walked", None), "doubt"):  # (to a place, over a floor that it knows by having walked on it: by its map all the way)
                    way, tight = self.skills.way_out(self, np.asarray(c.move_target[:2], dtype=float), t), False
                else:
                    way, tight = self._steer_round(np.asarray(c.move_target[:2], dtype=float), t, (c.attend, self.goal.target))
                if way is None and cfg["skills"] > 0.5:  # hemmed in as far as it can see from here: is there a way on the map?
                    way, tight = self.skills.way_out(self, np.asarray(c.move_target[:2], dtype=float), t), True
                if way is None:
                    no_way, self.blocked_t = True, t
                    self.blocked_since = min(self.blocked_since, t)
                else:
                    err, self.blocked_since = wrap(way - yaw), 1e9
            else:
                self.blocked_since = 1e9
            if cfg["steer_tau"] > 0:  # steady steering: the heading error is smoothed, and small errors are left alone
                a_s = 1.0 - math.exp(-dt / cfg["steer_tau"])
                self._steer_err = self._steer_err + a_s * wrap(err - self._steer_err)
                err_s = self._steer_err if abs(self._steer_err) > cfg["steer_deadband"] else 0.0
            else:
                err_s = err
            wz = float(np.clip(cfg["walk_turn_gain"] * err_s, -cfg["turn_max"], cfg["turn_max"])) if self.steer is None else self.steer.ask(yaw + err, cfg["turn_max"], walking=dist - c.stop_distance > 0.08 and abs(err) < 0.7)
            gap = dist - c.stop_distance
            if gap > 0.08 and abs(err) < 0.7:
                vx = float(np.clip(cfg["walk_gain"] * gap, 0.04, cfg["vmax"])) * c.speed * math.cos(err)
            elif gap < (-0.10 if cfg["stand_back"] > 0.5 else -0.25) and c.move != "goto":
                vx = -0.06  # too close: a step back
                if cfg["stand_back"] > 0.5 and not self._back_free():
                    vx = 0.0
            if abs(gap) <= 0.08 and abs(err) < 0.25:
                wz = 0.0
            if no_way:
                vx = min(vx, 0.0)  # hemmed in: stand and face where it wants to go
            elif tight:
                vx *= 0.75 if cfg["head_leads"] > 0.5 else 0.6  # a tight way through: slowly
            if cfg["head_leads"] > 0.5 and 0.0 < vx < 0.07:
                vx = 0.07  # (below about 7 cm/s the legs mark time without getting anywhere, and a rug's edge stops them)
        elif c.move == "face" and c.move_target is not None:
            d = np.asarray(c.move_target[:2]) - me
            err = wrap(math.atan2(d[1], d[0]) - yaw)
            if cfg["head_leads"] > 0.5:
                # the head has been there a while before the body follows, and the body stops turning once the neck is at ease again
                thr = 0.5 if c.mode == "resting" else cfg["face_threshold"]  # settling on the dock: square to the room
                if cfg["face_talk"] > 0.5 and self._gaze_dir[2] > 0.5 and c.mode != "resting":
                    thr = min(thr, 0.22)  # looking up at a grown-up: straight ahead its head goes up 27 degrees, turned to the side only 20
                if abs(err) > thr:
                    self._face_over = t if self._face_over is None else self._face_over
                elif abs(err) < 0.5 * thr:
                    self._face_over = None
                if self._face_over is not None and t - self._face_over >= cfg["body_lag"]:
                    wz = float(np.clip(cfg["turn_gain"] * 0.8 * err, -cfg["turn_max"], cfg["turn_max"]))
            elif abs(err) > cfg["face_threshold"]:  # the head leads; the body follows only when the neck would strain
                wz = float(np.clip(cfg["turn_gain"] * 0.8 * err, -cfg["turn_max"], cfg["turn_max"]))
        elif c.move == "search":
            if c.move_target is not None:
                err = wrap(math.atan2(c.move_target[1] - me[1], c.move_target[0] - me[0]) - yaw)
                wz = float(np.clip(cfg["turn_gain"] * err, -cfg["turn_max"], cfg["turn_max"])) if abs(err) > 0.3 else cfg["search_rate"] * 0.5 * math.sin(0.8 * t)
            else:
                wz = min(cfg["search_rate"], cfg["turn_max"])
        elif c.move == "backoff" and c.move_target is not None:
            vx = -0.08
        elif c.move == "drive":
            vx, wz, vy = (*c.drive, 0.0)[:3]
        # Remember the intended direction before the short-range reflex
        # clips it. A preceding fast step may still be in progress.
        asked = (vx, vy)
        # manners: never walk into someone
        for k in self.tracks.values():
            if k.kind == "person" and t - k.seen_t < 1.0:
                d = k.pos - me
                dist = float(np.hypot(*d))
                ahead = abs(wrap(math.atan2(d[1], d[0]) - yaw)) < 0.9
                if dist < cfg["personal_space"] and ahead and vx > 0:
                    vx = vy = 0.0
        if cfg["head_leads"] > 0.5:  # look, hold, then go: the legs wait while the head gets to where it is going
            wants = c.move in ("approach", "follow", "goto", "wander") and (abs(vx) > 1e-6 or abs(wz) > 0.2)
            if wants and not self._walking_wanted:
                self._walk_t0 = t
            self._walking_wanted = wants
            if wants and t - self._walk_t0 < cfg["look_first"] and abs(self._cmd[0]) < 0.01:
                vx, wz = 0.0, 0.0
        vx *= MANNERS[self.manner]["speed"]
        survey = c.survey and not (stopped or scan or busy_act or self._emote or c.attend is not None)
        waiting = bool(survey and self.crossings and self.crossings.waiting and vx > .04)
        if listens and not survey and self.crossings and cfg["check_departure"] >= .5 and vx > .04:
            # A short voice can end before the listening gesture. An explicit
            # gaze (including a planner's) also owns the head. Keep at
            # least the ordinary departure delay without taking the gaze.
            waiting = not self.voice_paused and (reacting or t - self.heard_t <= self.crossings.DEPARTURE + 1e-6)
        if waiting:
            vx = vy = wz = 0.
        if survey and vx > 0.:
            ceiling = .12
            if cfg["room_ahead"] >= .5:
                # The leg controller adds a starting impulse. Ease in over
                # the first scan, also after a yield. Never amplify a request.
                elapsed = max(0., t - self._peer_t)
                initial, duration = (.085, 1.25) if cfg["check_departure"] >= .5 else (.07, 1.4)
                ceiling = initial + (.12 - initial) * min(1., elapsed / duration)
            if vx > ceiling:
                vy *= ceiling / vx
                vx = ceiling
        if self.crossings and vx > .10:
            # A sideways look can hide a crossing until the very last step.
            # Ease off while the camera is pointed away from the walk.
            look = math.atan2(s.head_dir[1], s.head_dir[0])
            if abs(wrap(look - yaw - math.atan2(vy, vx))) > .26:
                vy *= .10 / vx
                vx = .10
        if cfg["child_care"] > 0.5 and vx > 0.06:  # half speed with a small child within arm's reach of it
            if any(k.kind == "person" and k.size == "small" and t - k.seen_t < 1.5 and float(np.hypot(*(k.pos - me))) < 1.2 for k in self.tracks.values()):
                vx = 0.06
        if cfg["child_stop"] > 0.5:
            # a small child right in front of it or beside it: it stands still until they have moved on (generation 16's legs are twice
            # as quick, and a toddler comes up from the side); if they are behind it, it may go on, unless they are touching it
            for k in self.tracks.values():
                if k.kind == "person" and k.size == "small" and t - k.seen_t < 2.5:
                    d = k.pos - me
                    dist, off = float(np.hypot(*d)), abs(wrap(math.atan2(d[1], d[0]) - yaw))
                    if self.where is not None and vx < 0.0 and off < 1.2:
                        continue  # (a step back, away from him: that it may. It had stood nose to nose with him for a quarter of a minute, each step back forbidden)
                    if dist < 0.36 or (dist < 0.55 and off < 2.1):
                        self._child_t = t
            if t - getattr(self, "_child_t", -9.0) < 0.8 and not (self.where is not None and vx < 0.0 and self._child_t < t):
                vx, wz = 0.0, float(np.clip(wz, -0.3, 0.3))
        if busy_act:  # the legs are the act's
            vx = -0.08 if self._act[0] == "step_back" and t - self._act[1] < 1.4 else 0.0
            wz = 0.0
        wz += e_turn
        # the cliff sensor: the floor drops away the way it is going. Stop, quicker than it usually does.
        brake = 1.0
        if cfg["checks_behind"] > 0.5 and vx < 0.0 and self._reverse_blocked(t, vx, vy):
            vx = vy = 0.0
            brake = 3.0
        if cfg["cliff"] > 0.5:
            for edge, way in ((p.edge_ahead, 1.0), (p.edge_behind, -1.0)):  # the sensor in front, and the one behind
                if edge is not None and (vx * way > 0 or self._cmd[0] * way > 0.005):
                    if vx * way > 0:
                        self.edge_t = t
                    vx, brake = 0.0, 3.0
        if cfg["hush"] > 0.0 and p.voice_bearing is not None and not p.self_speaking and c.mode == "listening":
            brake = 3.0  # (its feet drown out the words too: quicker to a stand than it usually comes)
        if stopped:  # it has been told to stop: not a step, not even to turn to them, until it is given something else to do
            vx = vy = wz = 0.0
            brake = 3.0
        yielding = pivot = False
        if self.crossings:
            check = (vx, vy) if vx or vy else asked
            yielding = self.crossings.blocked(self, t, *check)
            if cfg["watch_route"] >= .5:
                self._route_requested = not stopped and (bool(self.crossings.scanning) or math.hypot(*asked) > .02)
                # A new idle or retreat request can arrive before the old
                # command has slewed to zero. Brake that old vector quickly,
                # then permit retreat once it no longer points into danger.
                if not yielding and math.hypot(*self._cmd[:2]) > .005:
                    yielding = self.crossings.blocked(self, t, *self._cmd[:2])
            if cfg["turn_care"] >= .5:
                # Reference the current head pose, not the next gaze target.
                # 10 cm is the approximate head-centre to bill offset.
                tip = s.head_pos[:2] - s.pos[:2] + .10 * s.head_dir[:2]
                self.bill_angle = wrap(math.atan2(tip[1], tip[0]) - yaw) if math.hypot(*tip) > .02 else 0.
                pivot = self.crossings.turn_blocked(self, t, wz, remember=True) or (wait_turn and not stopped)
                if cfg["watch_steps"] >= .5 and yielding and asked[0] > 0.:
                    # Otherwise a blocked curve becomes an unscanned pivot.
                    pivot = True
                if pivot:
                    wz = 0.
            if yielding:
                vx = vy = 0.0
                brake = 3.0
            self.hold_feet, self.rear_drop = stopped or yielding or pivot or waiting, p.edge_behind is not None
            free = not (stopped or busy_act or p.self_speaking or p.voice_bearing is not None or self._emote)
            self.front_drop = p.edge_ahead is not None
            carrying = waiting or cfg["watch_route"] >= .5 and (vx > .04 or bool(scan) or t < self.crossings.until)
            if survey and carrying and asked[0] > .04:
                self.crossings.recent_walk = t
                self.crossings.walk_pose(head, dt, t < self.crossings.until, compact=cfg["check_departure"] >= .5)
            elif stopped and cfg["tuck_on_stop"] >= .5 and 0. <= t - self.crossings.recent_walk <= 1.4:
                # Keep the head close through the last stride of an interrupted
                # walk. Never restore a velocity or start a new look here.
                self.crossings.walk_pose(head, dt, True, compact=True)
            else:
                self.crossings.draw_back(head, dt, free and t < self.crossings.until, walking=free and carrying,
                                         scan=cfg["turn_care"] >= .5, planned=bool(c.preview))
        if cfg["settle_turn"] >= .5:
            if c.preview:
                self.last_pivot = t
            elif t - self.last_pivot < 3.:
                from .pivot import settle_head
                settle_head(head, t - self.last_pivot)
        # limit how fast the request changes (the body falls if jerked)
        cmd = np.zeros(7)
        accel, turn_accel = (cfg["accel"], cfg["turn_accel"]) if c.move != "drive" else (cfg["drive_accel"], cfg["drive_turn_accel"])
        if stopped and self.steer is not None and 0. <= t - self.last_pivot <= .35:
            # The plan has been cancelled, but its last request is still
            # slewing down. Keep the steering limiter through the brake.
            self.steer.spoke = True
        if self.steer is not None and self.steer.spoke:
            turn_accel = self.steer.accel
        cmd[0] = self._cmd[0] + float(np.clip(vx - self._cmd[0], -accel * brake * dt, accel * brake * dt))
        if cmd[0] > 0.06:
            on = self._came is not None and abs(wrap(yaw - self._came[1])) < 0.4
            self._came = (me.copy(), yaw, (self._came[2] if on else 0.0) + float(cmd[0]) * dt)
        cmd[2] = self._cmd[2] + float(np.clip(wz - self._cmd[2], -turn_accel * dt, turn_accel * dt))
        if busy_act or brake > 1.0 and c.mode != "listening" or t - getattr(self, "_child_t", -9.0) < 0.8:
            vy = 0.0  # (what stops it stops its steps to the side too)
        side_brake = brake
        if cfg["stop_priority"] > 0.5 and cfg["cliff"] > 0.5 and (p.edge_ahead is not None or p.edge_behind is not None):
            # Neither ranger can say which way a ledge runs. Keep the turn and the normal acceleration away from it.
            if vy:
                self.edge_t = t
            vy, side_brake = 0.0, 3.0
        cmd[1] = self._cmd[1] + float(np.clip(vy - self._cmd[1], -accel * side_brake * dt, accel * side_brake * dt))
        cmd[3:7] = head
        if busy_act and self._act[0] == "statue" and t - self._act[1] > 0.25:
            cmd[:3], cmd[3:7] = 0.0, self._cmd[3:7]  # nothing moves at all, not even the breathing nod
        if self.against is not None:
            requested_turn = cmd[2]
            cmd = self.against.step(self, p, cmd, getattr(s, "load", None),
                                    stopped=waiting or yielding or pivot or self.voice_paused or (stopped and cfg["stop_priority"] > 0.5))
            if (self.crossings and cfg["turn_care"] >= .5 and cmd[2] != requested_turn
                    and not self.allow_turn(t, cmd[2])):
                # Obstacle recovery may propose the opposite turn. Recheck
                # that direction before letting it replace a checked request.
                cmd[2] = 0.
                self.against.other = 0.
        self._cmd = cmd
        return cmd
