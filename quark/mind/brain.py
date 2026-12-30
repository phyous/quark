"""The brain: the slow, clever part, reached over the network.

It is asked rarely (someone spoke to Quark, someone arrived, something surprising happened) and
answers with what to say and what to want next. It never moves anything itself.

    reply = brain.respond(Context(...))   # -> Reply(say, goal, target, emote, mood, remember)

``OfflineBrain`` is the fallback that lives on the robot: a few stock lines, enough to be polite.
``LLMBrain`` (llm.py) is the real one.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass
class Context:
    t: float
    reason: str  # heard | arrival | timer | event (a remark may follow) | sense (a doorbell, a low battery, the cliff sensor) | noticed
    heard: str | None  # the words as recognised ("..." where lost)
    clarity: float
    speaker: str | None  # tracker id
    scene: list[dict]  # what Quark currently sees: id, what, where, distance
    history: list[dict]  # recent turns: who, text
    memory: list[str]  # facts Quark has kept
    goal: str
    mood: dict
    opener: str | None = None  # the few words Quark has already begun its answer with (said by its quick voice)
    notes: list = dataclasses.field(default_factory=list)  # further lines about itself and where it is ("Your body reports: ...")
    v16: dict | None = None  # what generation 16's brain is also told: see sim.py, "what generation 16 is told"


@dataclasses.dataclass
class Reply:
    say: str = ""
    goal: str | None = None  # free | stay | come | follow | goto | fetch | explore; None keeps the current one
    target: str | None = None  # tracker id the goal is about
    emote: str | None = None
    again_in: float = 0.0  # seconds after which the brain wants to be asked again (0: not at all), to follow a plan through
    again_raw: float = 0.0  # the same as it was written, not cut down (generation 20 has a clock to put it on)
    mood: dict | None = None
    remember: str | None = None
    theirs: str | None = None  # whose things it takes the question to be about, while some are held back (generation 21: quark/diary.py)
    remember_for: str | None = None  # whose that note is: the family, only them, anybody (generation 20: quark/diary.py)
    remember_on: str | None = None  # the day it belongs to: a weekday, "tomorrow", a date
    forget: str | None = None  # asked to forget something: the numbers of the notes, or what is meant
    thought: str = ""  # one line of what Quark is thinking, for the video overlay and the journal
    sound: str | None = None  # a small sound without words (decider.SOUNDS): with words it comes first; alone it is the whole reply
    manner: str | None = None  # how it carries itself from now on (decider.MANNERS): curious, happy, shy, tired, sad
    act_when: str = "with"  # the gesture (emote) goes with the words, comes first, or comes after them
    look: str | None = None  # what its eyes go to as it speaks: an id, or ceiling, floor, window, away
    plan: str | None = None  # a few moves for the body, one after the other (quark/mind/plan.py): instead of a goal
    next: str = ""  # what it has in mind for later in this conversation: shown to it next time
    spare: bool = False  # not its brain has answered but the few phrases on board: there is no line to it


class OfflineBrain:
    """What Quark can manage with no network: acknowledge, be kind, do the obvious.

    ``smart`` (learned in generation 2): act on the words that did come through instead of giving up
    on a half-heard sentence."""

    def __init__(self, smart: bool = False):
        self.smart = smart

    def respond(self, c: Context) -> Reply:
        r = self._respond(c)
        r.spare = True
        return r

    def _respond(self, c: Context) -> Reply:
        if c.reason in ("sense", "noticed", "done"):  # something its senses reported that is not speech: no stock line fits
            return Reply()
        text = (c.heard or "").lower()
        if self.smart and c.reason == "heard":
            has = lambda *ws: any(w in text for w in ws)
            if has("follow", "come with", "with me", "show you"):
                return Reply(say="Right behind you.", goal="follow", target=c.speaker, emote="nod")
            if has("come", "over here", "sit with"):
                return Reply(say="Coming.", goal="come", target=c.speaker, emote="perk")
            if has("wait", "stay", "moment"):
                return Reply(say="I will wait right here.", goal="stay", emote="nod")
            if has("ball", "fetch"):
                return Reply(say="The ball. On my way.", goal="fetch", target="ball", emote="wiggle")
            if has("bye", "see you"):
                return Reply(say="Goodbye! Mind the puddles.", goal="free", emote="nod")
            if has("hear me", "hello", "hi "):
                return Reply(say="I hear you. My thinking is a bit slow just now, but I am here.", emote="nod")
            if has("name"):
                return Reply(say="I am Quark.", emote="nod")
            if c.clarity < 0.5:
                return Reply(say="I only caught a little of that. Once more, please?", emote="tilt")
            return Reply(say="My thinking is slow just now. Ask me again in a moment?", emote="tilt")
        if c.reason == "arrival":
            return Reply(say="Oh! Hello.", emote="perk")
        if c.clarity < 0.5:
            return Reply(say="Sorry, my ears are small. Could you say that again?", emote="tilt")
        if "follow" in text or "come with" in text:
            return Reply(say="Right behind you.", goal="follow", target=c.speaker, emote="nod")
        if "come here" in text or "come over" in text:
            return Reply(say="Coming.", goal="come", target=c.speaker)
        if "stay" in text or "wait" in text:
            return Reply(say="I will wait right here.", goal="stay", emote="nod")
        if "ball" in text:
            return Reply(say="The ball! On it.", goal="fetch", target="ball", emote="wiggle")
        if "name" in text:
            return Reply(say="I am Quark.", emote="nod")
        if "bye" in text:
            return Reply(say="Goodbye!", goal="free", emote="nod")
        return Reply(say="Hm. I am thinking about that.", emote="tilt")
