"""People played by a language model: they hear what Quark actually says and answer it.

Scripted lines cannot react (ask a scripted child her name and she carries on regardless), so
conversations in the park use an actor: a small model given who the person is, what they want
from this conversation, and everything said so far, writing one spoken line at a time.
"""

from __future__ import annotations

import re

from .mind.llm import ask_json

SCHEMA = {
    "type": "object",
    "properties": {"say": {"type": "string"}, "finished": {"type": "boolean"}},
    "required": ["say", "finished"],
    "additionalProperties": False,
}
SYSTEM = """You are playing a person {place} who is talking with Quark, a small robot duck (about forty centimetres tall, it walks slowly and can talk). Stay in character. Write only what the person says out loud next: one natural spoken line, short (under twenty words), no stage directions, no emoji.

React to what Quark actually said: answer its questions, respond to its jokes, notice if it ignored you, misheard you or repeated itself. If Quark did not answer your last line, you may repeat yourself more simply or louder, or show mild impatience, as a real person would. Pursue the purpose you are given for this conversation over the turns you have. Set finished to true when your purpose is done and this is your last line of this exchange."""


def make_actor(model: str = "claude-haiku-5-5", effort: str = "low"):
    def actor(person, goal: str, world, answered: bool):
        names = {p.id: p.name for p in world.people}
        lines = []
        for u in world.utterances[-14:]:
            who = "Quark" if u.speaker == "quark" else names.get(u.speaker, "someone")
            lines.append(f"{who}: {u.text}")
        kind = getattr(person, "age", "") or {"child": "a child of about six", "adult": "an adult", "elder": "an older person",
                                               "jogger": "an adult out for a run"}[person.kind]
        house = getattr(world, "house", None)
        import numpy as np

        d_duck = float(np.hypot(*(world.duck_pos - person.pos)))
        where = f"The duck is {d_duck:.1f} m from you" + (", close enough to talk easily." if d_duck < 2.0 else ", too far to talk comfortably." if d_duck > 3.5 else ".")
        if house is None:
            near = [(float(np.hypot(*(o.pos - person.pos))) - o.radius, o.kind) for o in world.obstacles]
            if near and min(near)[0] < 2.2:
                where += f" You are standing by the {min(near)[1]}."
        elif getattr(person, "unseen", False):
            where = "You are out of sight of the duck: you can hear each other, but neither can see the other."
        else:  # at home: which room, and what they are next to
            near = [(o.gap(person.pos), o.name.replace("your charging dock", "the duck's charging dock")) for o in world.obstacles
                    if o.name and o.kind not in ("rug", "kitchen")]
            where += f" You are {house.area(person.pos).replace(', on tile', '').replace(', on the rug', '')}"
            where += f", by {min(near)[1]}." if near and min(near)[0] < 1.0 else "."
            where += f" The duck is {house.area(world.duck_pos)}."
        has = f" You have with you: {person.looks}." if getattr(person, "looks", "") else ""
        user = (f"You are {person.name}, {kind}. {person.persona}{has}\n\nYour purpose in this conversation: {goal}\n\nWhere things are right now: {where}\n\n"
                + ("What has been said so far:\n" + "\n".join(lines) if lines else "Nothing has been said yet; you speak first.")
                + ("" if answered or not lines else "\n\n(Quark has not answered your last line.)")
                + "\n\nWhat do you say next?")
        out = ask_json(SYSTEM.replace("{place}", "in a park" if house is None else "at home, in their own house,"), user, SCHEMA, model, effort)
        say = re.sub(r"\s+", " ", re.sub(r"\*[^*]*\*", " ", out["say"])).strip()  # no *sniff*: it would be read out and subtitled
        return say or "Hm.", bool(out["finished"])

    return actor
