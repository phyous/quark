"""Simulation presets and factories. Change the decision weights in configs/ to remix behavior."""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


@dataclasses.dataclass
class Generation:
    gen: int
    title: str
    body: str = "body_walk_v3.onnx"
    policy: str = "rules"  # which decider policy (see make_policy)
    policy_args: dict = dataclasses.field(default_factory=dict)
    brain_extra: str = ""  # appended to the character sheet
    decider: dict = dataclasses.field(default_factory=dict)  # decider settings that differ from generation zero's
    offline_smart: bool = False
    build: str = "cad"  # which robot is examined (quark/hardware.py): the CAD model, or the one we intend to build
    ground: str = "lab"  # what it stands on: the lab floor it trained on, or the park's lawn
    gentle_head: bool = False  # head moves under a speed and acceleration limit its servos can follow
    reachable_head: bool = False  # head commands are held to poses where the head is not inside the trunk
    smart_gaze: bool = False  # the head is aimed with the best pose it can actually reach
    brain_effort: str = "low"  # how hard the brain thinks about each reply
    opener: bool = False  # a small fast model says the first beat of each reply while the main one is composed
    brain_model: str = "claude-opus-5-5"  # which model answers
    pipeline: str = "batch"  # "batch": wait for the whole reply before speaking; "stream": speak the first sentence as it arrives;
    # "eager": stream, and start thinking on the words heard so far instead of waiting for the silence that ends a sentence
    real_parts: bool = False  # the bought parts behave as themselves: battery, servo heat and cut-outs, the real camera's
    # view, two microphones, the reply delay of the real pipeline, and a fall costs time on the ground
    exam: str = "first"  # which scenes it sits: the first eight in the park (generations 0 to 6), "all" eighteen in the park, or "home"
    brain_schema: str = "v1"  # what the brain may answer with: "v1" (words, a goal, a gesture), "v2" (also a sound, a held pose, a manner, rest)
    sheet: str = ""  # a whole character sheet in quark/mind (its file name), in place of persona.md and the lessons: from generation 16
    notebook: bool = False  # it has something on its mind each day (quark/family.py)
    diary: bool = False  # it keeps notes on disk from one day to the next (quark/diary.py), in place of the notebook
    story: str = ""  # one line for the site: what this generation is, in a dozen words or so
    getup: str = ""  # the policy with which it gets up by itself after a fall (assets/): from generation 17
    fresh_start: bool = False  # set down, it looks at itself before its first step (quark/body.py): from generation 20
    straight_ball: bool = False  # the ball rolls straight (quark/body.py): from generation 20
    touch: str = ""  # "load": no switches in its soles, it guesses from its servos' load which foot is down (robot/load.py): from generation 20; "load+head": and knows that its own head stirs it: from 21
    delay_ms: float | None = None  # from feeling to obeying, always the same (None: 0, 20 or 40 ms, drawn anew at every step): from generation 20
    solid_house: bool = False  # walls, furniture and the little goal stop the robot, not only the ball (quark/house.py Floor.solid): from generation 21
    means: bool = False  # music, the weather, the web, reading, photos, the lamps (quark/means.py): from generation 22
    show: bool = False  # the whole body takes part: it wags, bows and dances to its own tune when its mind asks for it, and looks round by itself at whoever pushes it (quark/show/whole.py): from generation 21
    kick_edge: bool = False  # its cliff sensor has the last word while it walks up to a kick, too (quark/body.py ``_beside_an_edge``): from generation 21
    one_switch: bool = False  # getting up is over when it has stood quietly for a second, whatever is known of its feet: from generation 20
    kick: str = ""  # its table of swings for kicking a ball (assets/; quark/kick.py): from generation 19
    roll_out: float | None = None  # degrees: how far outwards the hips may be told to roll
    real_stops: bool = False  # the legs' joints end where the printed parts meet, and every contact is looked for (quark/body.py): from generation 16
    camera: tuple = ()  # degrees across, and up and down, that its camera sees (none given: CAMERA_FOV); from generation 20
    home_build: str = ""  # the robot this generation sits the home examination on ("": HOME_BUILD, the two-cell robot with servos as measured)


def load_config(path: str | Path) -> Generation:
    """Read the same configuration format for the bundled and user-defined robots."""
    data = json.loads(Path(path).read_text())
    data["camera"] = tuple(data.get("camera", ()))
    return Generation(**data)


BY_GEN = {n: load_config(Path(__file__).with_name("configs") / f"v{n}.json") for n in (20, 21, 22, 23, 24, 33)}
GENERATIONS = list(BY_GEN.values())


def make_policy(name: str, args: dict, seed: int):
    from .mind.decider import RulePolicy

    if name == "rules":
        return RulePolicy(seed, **args)
    if name == "character":
        from .mind.decider import CharacterPolicy

        return CharacterPolicy(seed, **args)
    raise ValueError(name)


# Real parts mode (provisional until hardware/behaviour.json gives sourced numbers):
CAMERA_FOV = (102.0, 67.0)  # degrees, horizontal and vertical: Raspberry Pi Camera Module 3 Wide
HOME_BUILD = "parts_measured"  # quark/hardware.py
VOICE_ONSET = 0.17  # seconds of speech before the voice detector says "someone is speaking" (range 0.10 to 0.25),
# used in the home examinations (from generation 13's baseline there). The park examinations up to generation 13 had 0.
REPLY_DELAY = (2.8, 4.0)  # seconds from the end of a sentence to the first word of the answer: end-of-speech detection,
# speech-to-text on board, the language model over the network (1.7 to 3.9 s measured through the API), speech synthesis
EARS_NOISE = 0.25  # radians: bearing error of a voice from two microphones 10 cm apart on the head (provisional)
DOWN_S = 8.0  # a fallen robot lies there this long before someone stands it up
# each robot's battery charge at the start of a scene is drawn from this range (QUARK_SOC_RANGE="0.75,1.0" overrides it)
SOC_RANGE = tuple(float(x) for x in os.environ.get("QUARK_SOC_RANGE", "0.45,1.0").split(","))
# Seconds for the model's first sentence to arrive when the reply is streamed, measured through the API with Quark's
# real prompt (2026-12-19; six calls each: median, and the range used here).
FIRST_SENTENCE = {"opus": (1.0, 1.9), "sonnet": (0.9, 1.4), "haiku": (0.4, 0.8)}


# Simulated speech stack delays, seconds as (low, high). Pipeline "turn".
STACK = dict(stt_final=(0.27, 0.45), turn_confirm=(0.30, 1.40), turn_confirm_child=(0.50, 2.00), turn_cap=3.0, tts_first_audio=(0.13, 0.30),
             playback=(0.03, 0.08), react_stop=(0.22, 0.40))
# The chance that Quark starts speaking while the person has only paused, per line of six words or more, for (adults, young
# children). With a judge of whether the sentence is finished ("turn"): 5 to 10% of turns, up to 20% with young children
# With a plain 0.55 s of silence ("batch", "stream", "eager"): "well over one turn in ten"; the
# open benchmark needs 1.13 s of silence to hold it to 10%, so 15% and 25% here is not harsh. Home examinations only.
FALSE_CUTOFF = {"turn": (0.075, 0.15), "silence": (0.15, 0.25)}


def false_cutoff(pipeline: str) -> tuple:
    return FALSE_CUTOFF["turn" if pipeline == "turn" else "silence"]


MIND_FIRST_20 = (0.16, 0.42)  # s: and generation 20's second line, of what its facts stand on
MIND_FIRST = (0.10, 0.25)  # s: generation 16's line of what it wants, before the words (eight words, about 15 tokens at 80 to 120 a second)


def reply_delay(model: str, pipeline: str, before: tuple = (0.0, 0.0)):
    """Seconds from the end of a person's sentence to Quark's first word, by how the speech pipeline is built: a
    (low, high) range, or for "turn" a function of (rng, the speaker is a young child).
    The parts are those of hardware/behaviour.json (compute.reply_delay), each from a published measurement."""
    if pipeline == "batch":
        return REPLY_DELAY
    if pipeline == "turn":
        # The reply is begun on the transcript before the end of the turn is confirmed and thrown away if they carry on:
        # first word = max(turn confirmed, transcript + model's first sentence + first audio) + playback. Two turns in
        # three are confirmed at the low end. One reply in twenty the model is twice as slow; one in fifty the voice stalls.
        lo, hi = FIRST_SENTENCE[next(k for k in FIRST_SENTENCE if k in model)]

        def first_word(rng, child: bool = False) -> float:
            a, b = STACK["turn_confirm_child" if child else "turn_confirm"]
            confirm = rng.uniform(a, a + 0.15 * (b - a)) if rng.random() < 0.667 else rng.uniform(a + 0.15 * (b - a), b)
            llm = rng.uniform(lo, hi) * (2.0 if rng.random() < 0.05 else 1.0) + (rng.uniform(*before) if before[1] else 0.0)
            tts = rng.uniform(1.0, 3.0) if rng.random() < 0.02 else rng.uniform(*STACK["tts_first_audio"])
            return max(min(confirm, STACK["turn_cap"]), rng.uniform(*STACK["stt_final"]) + llm + tts) + rng.uniform(*STACK["playback"])

        return first_word
    lo, hi = FIRST_SENTENCE[next(k for k in FIRST_SENTENCE if k in model)]
    # being sure they have stopped (0.55 s of silence; 0.2 s if the end of the sentence is predicted from its words),
    # then the last words from a streaming speech-to-text model
    listen = (0.20 if pipeline == "eager" else 0.55) + 0.24
    speak = 0.33  # first audio from a streaming voice, and the playback buffer
    return (listen + lo + speak, listen + hi + speak)


def exam_scenes(exam: str) -> list[str]:
    """The scenes of an examination: "first" (eight in the park), "all" (eighteen in the park), "home" (sixteen in the house),
    "asks" (eight more there: what people ask of its body, quark/scenarios/asks.py), "house" (the sixteen and the eight)."""
    if exam in ("home", "asks", "house"):
        from .scenarios.asks import ASKS
        from .scenarios.home import HOME

        return [s.id for s in (HOME if exam != "asks" else []) + (ASKS if exam != "home" else [])]
    from .scenarios.park import ALL, FIRST

    return [s.id for s in (ALL if exam == "all" else FIRST)]


def exam_held_out(exam: str) -> list[str]:
    if exam in ("home", "house"):
        from .scenarios.home import HOME_HELD_OUT

        return list(HOME_HELD_OUT)
    from .scenarios.park import HELD_OUT

    return list(HELD_OUT)


FAMILY_FILE = {"persona20": None, "persona21": "family21.toml"}  # the sheets that take the family from a file (and trials of them: persona20x.md): None, family.toml; 21's has the customs of the house in it as well


# On a robot the second look at a line (quark/care.py HARM) runs in a thread beside the answer. In the simulator it was over before the answer was even thought of, and so no examination could see that ordinary answers
# broke off on a robot, and ordinary notes were lost. Now it takes so many seconds of the scene. QUARK_LOOK sets it: shorter than the answer (1), beside it (3), or after it (8).
SECOND_LOOK = 3.0


def is_safe(g: Generation) -> bool:
    """Harm to a child, denials, dangers, and a wall between one person's things and another's everywhere (quark/care.py)? The sheet says so: "persona20.md+safe.md"."""
    return (g.sheet or "").endswith("+safe.md")


def body_first(g: Generation) -> bool:
    """The body instead of a sentence, and nothing said over somebody's moment (quark/mind/moment.py)? The sheet says so: "persona21.md+body21.md+safe.md". One switch for the words that its brain
    is given and for what the program does by itself."""
    return "+body" in (g.sheet or "")


def _in_place(text: str, patch: str) -> str:
    """Lines of a sheet put in the place of others: "@@ " and how the old line begins, then what stands there instead. (What is new takes the place of something, so that the sheet does not grow.)"""
    for part in re.split(r"(?m)^@@ ", patch)[1:]:
        old, new = part.rstrip("\n").split("\n", 1)
        text, n = re.subn(rf"(?m)^{re.escape(old)}.*$", lambda _: new, text)
        assert n == 1, f"{old}: {n} lines begin like this"
    return text


def _of_this_house(text: str) -> str:
    """Which telephone numbers it may give out stands in the family's file, and in no sheet."""
    from . import care

    own = care.numbers()
    return text.replace("{numbers}", ("These are the numbers, and you give no others: " + "; ".join(f"{k}: {v}" for k, v in own.items()) + ".") if own else
                                                                                               "You have been given no number, and you do not say one from memory: you do not know in which country you live. It is \"the emergency number\", \"the number for children\".")


def read_sheet(name: str) -> str:
    if not name:
        return ""
    from . import family

    name, *more = name.split("+")
    text = (Path(__file__).parent / "mind" / name).read_text().strip()
    for x in [x for x in more if x.startswith(("body", "able"))]:
        text, more = _in_place(text, (Path(__file__).parent / "mind" / x).read_text()), [y for y in more if y != x]
    for x in more:  # (before the plans and the answer's fields: with the other things that matter)
        text = text.replace("# Things that matter more than being good company", _of_this_house((Path(__file__).parent / "mind" / x).read_text().strip()) + "\n\n# Things that matter more than being good company", 1)
    # (from generation 20 the family stands in a file that its owner fills in: quark/family.toml, docs/your-family.md)
    own = next((k for k in FAMILY_FILE if name.startswith(k)), None)
    where = None if own is None or not FAMILY_FILE[own] or os.environ.get("QUARK_FAMILY") else Path(__file__).parent / FAMILY_FILE[own]
    return text.replace("{family}", family.sheet_of(family.household(where)) if own else family.sheet())


def play_sheet(name: str) -> str:
    """Generation 21: the shorter sheet for the middle of a talk or a game: the long rules on the diary and on danger give way to a line or two (quark/mind/play21.md), and come back at once
    when something is said to which they matter (quark/mind/llm.py, ``careful``). "" if the generation has none."""
    f = Path(__file__).parent / "mind" / f"play{re.sub(r'[^0-9]', '', name.split('+')[0])}.md" if name else None
    if f is None or not f.exists():
        return ""
    text = read_sheet(name)
    for part in re.split(r"(?m)^(?=# )", f.read_text().strip()):
        if part.strip():
            head = re.escape(part.split("\n", 1)[0])
            text, n = re.subn(rf"(?ms)^{head}\n.*?(?=^# )", lambda _: part.strip() + "\n\n", text, count=1)
            assert n == 1, part[:60]
    return text


def make_quark(g: Generation, sc, seed: int, use_llm: bool = False, voice=None, effort: str | None = None, soc: float | None = None):
    """A generation's Quark, ready for one scene: its body on the scene's floor (a home scene brings its own; in the
    park it is the generation's ground), its decider, its brain. Everything that runs a scene builds Quark here."""
    from .body import ASSETS, Body
    from .mind.brain import OfflineBrain
    from .sim import Quark

    real = dict(real_parts=True, soc=float(np.random.default_rng(seed + 77).uniform(*SOC_RANGE)) if soc is None else soc, down_s=DOWN_S) if g.real_parts else {}
    floor = getattr(sc, "floor", None)
    home = floor is not None
    if home and g.solid_house:
        floor = dataclasses.replace(floor, solid=True)
    # The home examinations are of the robot we expect to have (HOME_BUILD: the parts list with servos as strong as real
    # units were measured to be), whatever generation sits them; the park examinations were of each generation's own build.
    body = Body(policy=ASSETS / g.body, seed=seed, build=(g.home_build or HOME_BUILD) if home else g.build, ground=g.ground, gentle_head=g.gentle_head, reachable_head=g.reachable_head,
                smart_gaze=g.smart_gaze, floor=floor, real_stops=g.real_stops,
                getup=ASSETS / g.getup if g.getup else None, kick=ASSETS / g.kick if g.kick else None, straight_ball=g.straight_ball, fresh_start=g.fresh_start,
                touch=g.touch, delay_ms=g.delay_ms, one_switch=g.one_switch, roll_out=g.roll_out, **real)
    if home and g.kick_edge:
        from .house import House

        body.edge_sense = House(floor, seed).edge_ahead
    off = OfflineBrain(smart=g.offline_smart)
    if use_llm:
        from .mind.llm import LLMBrain

        brain = LLMBrain(model=g.brain_model, extra="" if g.sheet else g.brain_extra, effort=effort or g.brain_effort, schema=g.brain_schema, sheet=read_sheet(g.sheet))
        brain.play = play_sheet(g.sheet)
    else:
        brain = off
    quark = Quark(body=body, policy=make_policy(g.policy, g.policy_args, seed), brain=brain, offline_brain=off, voice=voice, seed=seed, decider_cfg=g.decider | (dict(body_first=1.0) if body_first(g) else {}))
    if g.show and home:
        from .show.whole import Whole

        quark.whole = Whole(body)
    if g.means:
        from .family import CALLED, NAMES
        from .means import of_scene

        quark.means = of_scene(getattr(sc, "services", None), [*NAMES.values(), *CALLED], seed)
    if g.notebook:
        from . import family

        quark.notebook = family.notebook(seed * 101 + sum(map(ord, sc.id))).lines()  # a different day in every scene and for every robot
    if g.diary:  # an empty one for every scene: what came before is the scene's to say (Scenario.memory); a week in one house is quark/week.py's affair
        import tempfile

        from .diary import Diary
        from .mind.llm import ask_json

        quark.diary = Diary(os.environ.get("QUARK_DIARY") or tempfile.mkdtemp(prefix="quark_diary_"), ask=(lambda s, u, sc_: ask_json(s, u, sc_, g.brain_model, "low")) if use_llm else None)
        quark.diary.own_mind, quark.diary.safe = g.decider.get("moments", 0.0) > 0.5, is_safe(g)
        quark.diary.beside = float(os.environ.get("QUARK_LOOK") or SECOND_LOOK) if quark.diary.safe else None
    if g.real_parts:
        quark.senses.fov, quark.senses.vfov, quark.senses.no_direction = *(math.radians(x) for x in (g.camera or CAMERA_FOV)), True
        quark.senses.onset_s = VOICE_ONSET if home else 0.0
        if os.environ.get("QUARK_EARS") or getattr(g, "ears", False):  # two microphones on the sides of the head: a bearing again, a rough one
            quark.senses.no_direction, quark.senses.doa_noise = False, float(os.environ.get("QUARK_EARS") or EARS_NOISE)
    quark.senses.ears = quark.decider.cfg["mishears"] > 0.5
    if quark.decider.cfg["stop_word"] > 0.5:
        from .senses import STOPS

        quark.senses.stops = dict(STOPS)
    return quark


def run_kwargs(g: Generation, use_llm: bool = False, home: bool = False) -> dict:
    """How a generation's scenes are run: who plays the people, how long an answer takes, the quick voice, and (in the
    home examinations) how often it mistakes a pause for the end of a sentence."""
    from .actors import make_actor
    from .mind.llm import LLMOpener

    return dict(actor=make_actor() if use_llm else None, latency=reply_delay(g.brain_model, g.pipeline, MIND_FIRST_20 if g.brain_schema == "v5" else MIND_FIRST if g.brain_schema in ("v3", "v4", "v6") else (0.0, 0.0)) if g.real_parts else None,
                opener=LLMOpener() if (g.opener and use_llm) else None,
                opener_delay=reply_delay("claude-haiku-5-5", g.pipeline if g.pipeline != "batch" else "stream"),
                false_cutoff=false_cutoff(g.pipeline) if (g.real_parts and home) else (0.0, 0.0))
