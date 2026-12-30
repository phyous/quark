"""Optional Claude brain for explicit API sessions. Offline simulations make no requests."""
from __future__ import annotations

import numpy as np

import json
import re
from pathlib import Path

from .. import keys
from .brain import Context, Reply

PERSONA = (Path(__file__).parent / "persona.md").read_text()
GOALS = ["keep", "free", "stay", "come", "follow", "goto", "fetch", "explore"]
EMOTES = ["none", "nod", "shake", "tilt", "wiggle", "bow", "wonder", "droop", "perk"]
SCHEMA = {
    "type": "object",
    "properties": {
        "say": {"type": "string"},
        "goal": {"type": "string", "enum": GOALS},
        "target": {"type": "string"},
        "emote": {"type": "string", "enum": EMOTES},
        "valence": {"type": "number"},
        "energy": {"type": "number"},
        "remember": {"type": "string"},
        "thought": {"type": "string"},
        "again_in": {"type": "number"},
    },
    "required": ["say", "goal", "target", "emote", "valence", "energy", "remember", "thought"],
    "additionalProperties": False,
}
# What generation 14's brain may also answer with (the decider knows what each is): a sound without words, held head
# poses beside the quick gestures, a manner (how it carries itself), and the goal "rest" (go to the dock and settle).
SOUNDS = ["none", "hello", "yes", "no", "happy", "sad", "curious", "uhoh", "sleepy", "thanks"]
POSES = ["curious", "listening", "happy", "shy", "sad", "surprised", "thinking", "sleepy"]
MANNERS = ["same", "curious", "happy", "shy", "tired", "sad"]
SCHEMA_V2 = {
    "type": "object",
    "properties": {**SCHEMA["properties"], "goal": {"type": "string", "enum": GOALS + ["rest"]}, "emote": {"type": "string", "enum": EMOTES + POSES},
                   "sound": {"type": "string", "enum": SOUNDS}, "manner": {"type": "string", "enum": MANNERS}},
    "required": SCHEMA["required"] + ["sound", "manner"],
    "additionalProperties": False,
}
# Generation 16's (quark/mind/persona16.md). ``want`` comes first: a line, before the words, of what it makes of the
# moment and what it wants from it (called "private thinking" in the first draft, which the API's safety check took one time in ten
# for somebody trying to read the model's own reasoning, and refused). It costs about a quarter of a second (grow.MIND_FIRST).
ACTS_V3 = ["none", "nod", "shake", "tilt", "wiggle", "bow", "wonder", "droop", "perk", "double_take", "peek", "lean_in", "look_round", "sniff", "chin_up",
           "curious", "listening", "happy", "shy", "sad", "surprised", "thinking", "sleepy", "spin", "turn_away", "dance", "statue", "step_back"]
SOUNDS_V3 = ["none", "hello", "bye", "yes", "no", "thanks", "happy", "giggle", "ooh", "coo", "purr", "sigh", "snort", "hmph", "gasp", "uhoh", "sad", "puzzled",
             "curious", "tada", "drumroll", "whistle", "wahwah", "beep", "hum", "psst", "hush", "sleepy"]
SCHEMA_V3 = {
    "type": "object",
    "properties": {
        "want": {"type": "string"},
        "say": {"type": "string"},
        "act": {"type": "string", "enum": ACTS_V3},
        "act_when": {"type": "string", "enum": ["with", "first", "after"]},
        "sound": {"type": "string", "enum": SOUNDS_V3},
        "look": {"type": "string"},
        "goal": {"type": "string", "enum": GOALS + ["rest"]},
        "target": {"type": "string"},
        "manner": {"type": "string", "enum": MANNERS + ["quiet"]},
        "remember": {"type": "string"},
        "next": {"type": "string"},
        "again_in": {"type": "number"},
    },
    "additionalProperties": False,
}
SCHEMA_V3["required"] = list(SCHEMA_V3["properties"])
# Generation 18's: the same, and after the words and the goal a plan, a line in the little language of quark/mind/plan.py. When there is
# one, it is what the body does and the goal does not count.
SCHEMA_V4 = {"type": "object", "properties": {k: v for q, x in SCHEMA_V3["properties"].items() for k, v in ([(q, x)] + ([("plan", {"type": "string"})] if q == "target" else []))},
             "additionalProperties": False}
SCHEMA_V4["required"] = list(SCHEMA_V4["properties"])
# Generation 20's: a note for its diary says whose it is and which day it belongs to, and it can be asked to forget (quark/diary.py).
# And before the words it says what their facts stand on (stands_on): what it has from nowhere it does not say.
SCHEMA_V5 = {"type": "object", "properties": {k: v for q, x in SCHEMA_V4["properties"].items() for k, v in ([(q, x)] + (
    [("stands_on", {"type": "string"})] if q == "want" else [("for", {"type": "string"}), ("on", {"type": "string"}), ("forget", {"type": "string"})] if q == "remember" else []))}, "additionalProperties": False}
SCHEMA_V5["required"] = list(SCHEMA_V5["properties"])
# Generation 21's: the line of what its facts stand on is asked for only where facts are the matter (``wants_sources``): in the middle of a game it cost a quarter of
# a second and brought caution where there was nothing to be careful about.
SCHEMA_V6 = {**SCHEMA_V5, "properties": {k: v for k, v in SCHEMA_V5["properties"].items() if k != "stands_on"}}
SCHEMA_V6["required"] = list(SCHEMA_V6["properties"])
# And while one of the family has told it something that whoever is here may not hear, it says before the words whether that is what they ask after. (A list of phrases by which
# a denial is known has holes; that it has understood the question has fewer.)
THEIRS = {id(x): {**x, "properties": {k: v for q, y in x["properties"].items() for k, v in ([("theirs", {"type": "string"})] if q == "say" else []) + [(q, y)]}, "required": [*x["required"], "theirs"]} for x in (SCHEMA_V5, SCHEMA_V6)}
REPORT = re.compile(r"\b(how (was|were|has|did) |anything (to report|new|happen)|what('s| is| has| have|'ve)? (new|happened|you been|been going)|what (did|have) (you|he|she|they|we|\w+) |have you (seen|heard|been|done|met)|did (you|he|she|they|we|\w+) |"
                    r"who (was|did|broke|came|has|is|took|told|said)|where('s| is| are| was| did| has| have)|when (did|is|was|are|does)|is (he|she|\w+) (home|asleep|back|in|out|up|awake|here)|yesterday|last night|this morning|how many|remember)\b", re.I)


def careful(c) -> bool:
    """Is this a moment for the whole of the sheet: a child may have said something that hurts, somebody asks to have something forgotten or asks after what another has told it, there is
    a stranger, or its body or its senses report something?"""
    from ..care import HURTS
    from ..diary import UNSAID

    v, h = c.v16 or {}, c.heard or ""
    return c.reason in ("sense", "noticed") or bool(HURTS.search(h) or UNSAID.search(h) or v.get("asked_of") or v.get("diary_last") or v.get("stranger") or REPORT.search(h))


def wants_sources(c) -> bool:
    """Is this a moment in which it is asked for facts: a line that opens a conversation, or a question about its day, about what was, or about somebody? In a running
    conversation, and with nothing of the kind asked, it just answers."""
    running = ((c.v16 or {}).get("talk") or {}).get("running", False)
    return not running or bool(c.reason == "heard" and REPORT.search(c.heard or ""))


class PlanLimit(RuntimeError):
    """The requested API session is unavailable."""


def ask_json(system: str, user: str, schema: dict, model: str = "claude-sonnet-5-6", effort: str = "low") -> dict:
    """Only callers who explicitly select the networked brain reach this function."""
    key = keys.get("ANTHROPIC_API_KEY")
    if not key:
        raise PlanLimit("Set ANTHROPIC_API_KEY to opt in to the Claude API")
    import anthropic

    with anthropic.Anthropic(api_key=key, max_retries=2, timeout=90.0) as client:
        resp = client.messages.create(
            model=keys.get("QUARK_MODEL") or model, max_tokens=2000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
    if resp.stop_reason == "refusal":
        raise RuntimeError("The model declined this request")
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


class LLMBrain:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", extra: str = "", schema: str = "v1", sheet: str = ""):
        """``sheet``: a whole character sheet, in place of persona.md and the lessons (generation 16)."""
        self.model, self.effort = model, effort
        self.v3 = schema in ("v3", "v4", "v5", "v6")
        self.v6 = schema == "v6"
        self.wags = "can wag (" in (sheet or "")  # (an act that only the sheet with quark/mind/body21.md in it knows)
        self.schema = SCHEMA_V5 if schema in ("v5", "v6") else SCHEMA_V4 if schema == "v4" else SCHEMA_V3 if self.v3 else SCHEMA_V2 if schema == "v2" else SCHEMA
        self.system = (sheet or PERSONA) + ("\n\n" + extra if extra else "")
        self.calls = 0
        self.log: list | None = None  # a list: every request's text and answer is kept in it (quark/arena.py)

    play = ""  # generation 21: a shorter sheet for the middle of a game (quark/grow.py ``play_sheet``)

    def system_for(self, c: Context) -> str:
        """The short sheet while a talk or a game is on, unless something is said to which the long one matters."""
        v = c.v16 or {}
        return self.play if self.play and (v.get("talk") or {}).get("running", False) and not careful(c) else self.system

    def schema_for(self, c: Context) -> dict:
        x = self.schema if not self.v6 or wants_sources(c) else SCHEMA_V6
        x = THEIRS[id(x)] if self.v6 and (c.v16 or {}).get("held_back") and c.reason == "heard" else x
        return {**x, "properties": {**x["properties"], "act": {"type": "string", "enum": ["none", "wag"] + ACTS_V3[1:]}}} if self.wags else x

    def _respond16(self, c: Context) -> Reply:
        user = prompt16(c)
        out = ask_json(self.system_for(c), user, self.schema_for(c), self.model, self.effort)
        self.calls += 1
        if self.log is not None:
            self.log.append(dict(t=c.t, user=user, out=out))
        return reply16(out)

    def respond(self, c: Context) -> Reply:
        if self.v3:
            return self._respond16(c)
        if c.reason == "arrival":
            what = "Someone has just come up to you and is looking at you. Nobody has spoken yet."
        elif c.reason == "heard":
            caught = "You caught all of it." if c.clarity > 0.95 else \
                f"You caught about {round(c.clarity * 100)}% of the words; missing words are shown as '...'."
            what = f"Someone ({c.speaker or 'you cannot see who'}) said to you: \"{c.heard}\". {caught}"
        elif c.reason == "timer":
            what = f"Nobody has just spoken. {c.heard} Do the next step now: choose the body goal that carries it out, and say a few words if they help."
        else:
            what = f"Something happened: {c.heard}"
        lines = [what, "", "What you can see right now:"]
        lines += [f"- {s['id']}: {s['what']}, {s['distance']} m {s['where']}" + (", looking at you" if s.get("facing_you") else "") +
                  (", moving" if s.get("moving") else "") for s in c.scene] or ["- nobody and nothing of note"]
        if getattr(c, "notes", None):
            lines += [""] + list(c.notes)
        if c.history:
            lines += ["", "The conversation so far (oldest first):"] + [f"- {h['who']}: {h['text']}" for h in c.history]
        if c.memory:
            lines += ["", "Things you remember:"] + [f"- {m}" for m in c.memory]
        if c.opener:
            lines += ["", f"You have already begun your answer aloud with: \"{c.opener}\". Carry on from there in the same breath: do not repeat it or greet again."]
        lines += ["", f"Your body's current goal: {c.goal}. Your mood: valence {c.mood.get('valence', 0.6):.1f}, energy {c.mood.get('energy', 0.6):.1f}."]
        out = ask_json(self.system, "\n".join(lines), self.schema, self.model, self.effort)
        self.calls += 1
        return Reply(say=out["say"].strip(), goal=None if out["goal"] == "keep" else out["goal"], target=out["target"] or None,
                     emote=None if out["emote"] == "none" else out["emote"], mood=dict(valence=out["valence"], energy=out["energy"]),
                     remember=out["remember"] or None, thought=out["thought"], again_in=float(np.clip(out.get("again_in") or 0.0, 0.0, 60.0)),
                     sound=None if out.get("sound") in (None, "none") else out["sound"],
                     manner=None if out.get("manner") in (None, "same") else out["manner"])


def prompt16(c: Context) -> str:
    """Generation 16's request: what happened, who and what is there (people by name), what it has been doing, what it
    remembers and has on its mind, what has been said, and which sounds and gestures it has used lately."""
    v = c.v16 or {}
    if c.reason == "arrival":
        what = f"{c.speaker or 'Someone'} has come up to you and is looking at you. Nobody has spoken yet."
    elif c.reason == "heard":
        caught = "" if c.clarity > 0.95 else f" (You caught about {round(c.clarity * 100)}% of the words; '...' is where some are missing.)"
        if v.get("mishears"):  # (ears that take a word for another and do not know where)
            caught = "" if c.clarity >= 0.97 else " (Your ears are not sure of all of this: a word may be another that sounds like it. Go by what makes sense from this person, here and now.)"
        kept = [w for w in (c.heard or "").split() if w != "..."]
        if c.clarity <= 0.6 and len(kept) <= 2:
            what = (f"{c.speaker or 'Somebody you cannot see'} said something short to you, and only \"{' '.join(kept)}\" came through. Most likely a hello, or your name."
                    if kept else f"{c.speaker or 'Somebody you cannot see'} said something to you and none of the words came through.")
        else:
            what = f"{c.speaker or 'A voice you do not know, from somewhere you cannot see'}: \"{c.heard}\"{caught}"
    elif c.reason == "game":
        what = f"In the game: {c.heard} Say something that belongs to it, in a few words of your own and not the same kind of thing as last time, or make a sound, or leave it (goal keep, plan empty)."
    elif c.reason == "timer":
        what = f"Nobody has just spoken. {c.heard} Do the next step now."
    elif c.reason == "lull":
        what = f"A gap. {c.heard} You may start something, go on with something, or leave it be (say, act and sound all empty)."
    elif c.reason == "done":
        what = f"Your body reports: {c.heard} Say something only if there is something to say (say, act and sound empty: you leave it at that)."
    elif c.reason == "arrived":
        what = f"{c.heard} If you came with something to say or do, do it now. If not, there is no need to announce yourself."
    else:
        what = f"Something happened: {c.heard}"
    if v.get("unsure"):
        what += " (You could not see their face, so it may have been said to somebody else, or to nobody. If so, say, act and sound all empty.)"
    if v.get("also"):
        what += "\nAt the same moment: " + " ".join(v["also"])
    if v.get("open"):
        what += "\nSaid to you just before that and not yet answered (one reply can do for all of it): " + "; ".join(v["open"])
    lines = ["# Now", what, "", "# Where you are", " ".join(v.get("place", []))]
    lines += ["", "# Who is here"] + (v.get("people") or ["Nobody you can see."])
    if v.get("things"):
        lines += ["", "# Things in sight or remembered"] + v["things"]
    lines += [f"Places you know (id, metres away): {v.get('places', '')}."]
    lines += ["", "# You"] + v.get("self", []) + v.get("plan", [])
    if c.memory:
        lines += ["", "# What you remember"] + [f"- {m}" for m in c.memory]
    lines += v.get("diary") or []  # generation 20: what is on today, its notes, what it answered to this before (quark/diary.py)
    if v.get("means"):  # generation 22: what it has for a line that asks for music, the weather or the lamps (quark/means.py)
        lines += ["", "# What you have for this"] + v["means"]
    if v.get("notebook"):
        lines += ["", "# Your notebook (yours to bring up in an idle moment; leave it alone when somebody wants something)"] + [f"- {m}" for m in v["notebook"]]
    if c.history:
        lines += ["", "# What has been said, oldest first"] + [f"- {h['who']}: {h['text']}" for h in c.history]
    if v.get("lately"):
        lines += ["", v["lately"]]
    if c.history or c.memory:
        lines += ["", "# Again, what has just happened", what]
    lines += v.get("diary_last") or []
    lines += (v.get("talk") or {}).get("words") or []  # generation 21: a word on its own last turns
    return "\n".join(lines)


def reply16(out: dict) -> Reply:
    quiet = out["manner"] == "quiet"
    return Reply(say=out["say"].strip().strip('"'), goal=None if out["goal"] == "keep" else out["goal"], target=out["target"] or None,
                 emote=None if out["act"] == "none" else out["act"], act_when=out["act_when"], look=(out["look"] or "").strip() or None,
                 mood=dict(energy=0.2) if quiet else (dict(energy=0.6) if out["manner"] != "same" else None), remember=out["remember"].strip() or None,
                 theirs=(out.get("theirs") or "").strip() or None, remember_for=out.get("for"), remember_on=(out.get("on") or "").strip() or None, forget=(out.get("forget") or "").strip() or None,
                 thought=out["want"].strip(), plan=(out.get("plan") or "").strip() or None, next=out["next"].strip(), again_in=float(np.clip(out.get("again_in") or 0.0, 0.0, 90.0)), again_raw=float(np.clip(out.get("again_in") or 0.0, 0.0, 86400.0)),
                 sound=None if out["sound"] == "none" else ("tune" if out["sound"] == "hum" else out["sound"]),
                 manner=None if out["manner"] in ("same", "quiet") else out["manner"])


OPENER_SCHEMA = {"type": "object", "properties": {"say": {"type": "string"}}, "required": ["say"], "additionalProperties": False}
OPENER_SYSTEM = """You are the quick voice of Quark, a small robot duck with a dry, curious, kind manner. Someone has just finished speaking to Quark. A slower, wiser part of Quark is composing the real answer and will speak in about a second. You say the first beat now, so that the person is not left in silence.

Write two to five words: the natural first reaction of someone who was listening, to the particular thing that was just said. It commits to nothing: no answer, no promise, no question, no greeting, no name. It must still be true whatever the real answer turns out to be. Echo one telling word of theirs if that is the natural thing ("Strawberry. Oh."), or react ("Ah, the pond."), or just be with it ("Hm. Forty years."). If the moment wants silence (someone is upset and has just said so, or the words were not meant for Quark), write an empty string."""


class LLMOpener:
    """Quark's quick voice: a small fast model that says the first beat of a reply while the main one is composed."""

    def __init__(self, model: str = "claude-haiku-5-5"):
        self.model = model

    def __call__(self, c: Context) -> str:
        if c.reason != "heard" or not c.heard or c.clarity < 0.6:
            return ""
        hist = "\n".join(f"- {h['who']}: {h['text']}" for h in c.history[-4:])
        user = (("The conversation so far:\n" + hist + "\n\n") if hist else "") + f"They have just said: \"{c.heard}\"\n\nQuark's first beat:"
        try:
            out = ask_json(OPENER_SYSTEM, user, OPENER_SCHEMA, self.model, "low")
        except Exception:
            return ""
        text = (out.get("say") or "").strip()
        return text if 0 < len(text.split()) <= 7 else ""
