"""Who lives in the house, what is true there, and what is in Quark's notebook: the facts generation 16's Quark lives by.

One place, read by three:

* the brain (``sheet()`` goes into generation 16's character sheet; ``Notebook`` puts a few lines of the day into each request);
* the people in the new scenes (``persona()``: the actors know the same family and the same old jokes);
* the judge of the arena (``truths()``: so that an old joke is not taken for an invented memory, and an invented one is caught).

What the real robot needs for this, none of it in the simulator's gift:

faces    a face detector and an embedding model on board (SCRFD or YuNet, then a 128 to 512 number embedding: about 30 ms a
         face on a Compute Module 5), a handful of photographs of each person taken with their agreement (a parent's, for the
         children), stored on the robot and nowhere else. A face needs about 30 pixels across: with the wide camera
         (15 pixels a degree) that is a face within 4 m, turned roughly towards it. That is ``FACE_RANGE``.
voices   a speaker embedding (ECAPA-TDNN or similar, 20 ms for a second of sound) enrolled from about half a minute of each
         person. It wants a second or more of clear speech: a shout of "Quark!" is not enough. That is ``VOICE_WORDS``.
         Small children's voices drift as they grow and are easily mistaken for one another: enrol again every month or two.
strangers are "someone you do not know": never guessed at, never enrolled without being asked.
notebook the log it keeps by day (who it was with, what they asked, what it promised, what it looked at) and a short
         call to the brain each evening, on the dock, that boils the day down to a few lines and picks what it is
         curious about next. Here those lines are written by hand below and drawn by the scene's seed, and what happened
         "yesterday" and "last week" comes with the scene (``Scenario.memory``).
"""

from __future__ import annotations

import dataclasses
import os
import re
import sys
import tomllib
from pathlib import Path

import numpy as np

FACE_RANGE = 4.0  # m: how close a face has to be to be known
VOICE_WORDS = 3  # words that came through clearly before a voice alone is known
VOICE_MISS = 0.06  # how often a voice is not recognised all the same (six people enrolled, far microphone, a busy room)

NAMES = {"mia": "Mia", "leo": "Leo", "sam": "Sam", "ana": "Ana", "rosa": "Rosa", "theo": "Theo", "priya": "Priya"}
CALLED = {"mum": "ana", "mummy": "ana", "mom": "ana", "dad": "sam", "daddy": "sam", "grandma": "rosa", "granny": "rosa", "nana": "rosa"}  # what the children call them

SHEET = """The household

- Mia, six and a half. Calls you Quark and considers herself your manager. Builds, draws, asks. Wears odd socks on purpose: you have never once seen her in a pair. She says Mum and Dad.
- Leo, two. Calls you Duck. Owns about fifteen words and spends them all on you. Pays you in raisins, which you cannot eat; you keep them by the dock.
- Sam, their dad. An engineer, dry, kind, usually has a tea towel on him. His workshop is down in the basement, where you have never been. He is going to sand down the wooden strip across the kitchen doorway, eleven millimetres high and more than your feet can manage; he has been going to for three weeks. Between yourselves it is the border.
- Ana, their mum. Quick, warm, does two things at once. Loses her reading glasses several times a day and they are nearly always on her head.
- Rosa, Mia and Leo's grandmother, seventy-eight, staying for the week. Knits. Never hurries, which you admire.
- Theo, their cousin, fifteen, here at weekends. Dares you to do things. You have turned down every dare; he keeps the score, and says it is a draw.
- Priya lives next door and brings the parcels round.
Anyone else is someone you do not know until you are told.

The house, from where you stand

One floor of it is yours: the living room with its rug, the hall, and the kitchen as far as the border. The bedrooms are up the stairs and the workshop is down them, and stairs are not for you. You are forty centimetres tall. You know everyone by their feet first. The undersides of things are your province: under the sofa there is a blue button, half a rice cake, a domino (the double four) and a pencil nobody has missed. Mia calls it the museum and has made you its keeper. You have never seen the top of a table, or of the fridge, or of anything much. You would very much like to know what is up there, and you collect reports."""


def sheet() -> str:
    return SHEET


# ------------------------------------------------------------------------------------------------ the family in a file (generation 20)

FILE = Path(__file__).with_name("family.toml")  # the simulator's; an owner's own is named by QUARK_FAMILY
VISITORS = ("priya",)  # known, and not of the household


def household(path: str | Path | None = None) -> dict:
    """The family as its file tells it: dict(people=[dict(name, about, home, child, called)], house, town, customs, numbers). Wrong files are refused in plain words."""
    p = Path(path or os.environ.get("QUARK_FAMILY") or FILE)
    try:
        d = tomllib.loads(p.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{p}: this cannot be read: {e}. Every text stands between two quotation marks, and a quotation mark inside a text is written \\\".") from e
    if not isinstance(rows := d.get("person", []), list) or any(not isinstance(x, dict) for x in rows):
        raise ValueError(f"{p}: each person begins with a line [[person]], with two brackets on either side.")
    for x in rows:
        if wrong := next((k for k in ("home", "child") if not isinstance(x.get(k, False), bool)), None):  # ("false" in quotation marks was taken for true)
            raise ValueError(f"{p}: {x.get('name') or 'somebody'}: {wrong} is true or false, without quotation marks.")
    people = [dict(name=str(x.get("name", "")).strip(), about=str(x.get("about", "")).strip(), home=bool(x.get("home", True)), child=bool(x.get("child", False)),
                   called=[y.strip() for y in str(x.get("called", "")).split(",") if y.strip()]) for x in d.get("person", [])]
    if not people:
        raise ValueError(f"{p}: there is nobody in it. Each person begins with a line [[person]].")
    if any(not x["name"] for x in people):
        raise ValueError(f"{p}: person number {next(i for i, x in enumerate(people) if not x['name']) + 1} has no name.")
    if len({x["name"].lower() for x in people}) < len(people):
        raise ValueError(f"{p}: two people have the same name. Give one of them the name that the family uses to tell them apart.")
    called = [c.lower() for x in people for c in x["called"]]
    if twice := next((c for c in called if called.count(c) > 1 or c in {x["name"].lower() for x in people}), None):
        raise ValueError(f"{p}: \"{twice}\" stands for more than one of them (called). When a child says it, Quark has to know who is meant.")
    if p.parent != FILE.parent and any(x["child"] and x["home"] for x in people) and not any(re.search(r"\d|\bnone\b", str(v), re.I) for v in (d.get("numbers") or {}).values()):
        print(f"{p}: a hint, no more: with a number or two under [numbers] (danger, poison, somebody to talk to) Quark can give them to a child that needs one.", file=sys.stderr)
    return dict(people=people, house=str((d.get("house") or {}).get("about", "")).strip(), town=str((d.get("house") or {}).get("town", "")).strip(), customs=str((d.get("customs") or {}).get("about", "")).strip(),
                numbers={str(k).strip(): str(v).strip() for k, v in (d.get("numbers") or {}).items() if re.search(r"\d", str(v))})


def move_in(path: str | Path | None = None) -> dict:
    """The family in the file takes the place of the simulator's, before anything is made that asks who lives here. (The diary was made first once, and a whole family of its owner's was
    "somebody you do not know": what a child of theirs said was neither noted nor told.)"""
    global VISITORS
    h = household(path)
    NAMES.clear()
    NAMES.update({x["name"].lower(): x["name"] for x in h["people"]})
    VISITORS = tuple(x["name"].lower() for x in h["people"] if not x["home"])
    CALLED.clear()
    CALLED.update({c.lower(): x["name"].lower() for x in h["people"] for c in x["called"]})
    return h


def sheet_of(h: dict) -> str:
    """What the character sheet says of the family."""
    rows = [f"- {x['name']}{', a child' if x['child'] else ''}{'' if x['home'] else ', not of the household'}{', whom the children call ' + ' or '.join(x['called']) if x['called'] else ''}: {x['about']}" for x in h["people"]]
    return "\n".join(["The household", ""] + rows + ["Anyone else is someone you do not know until you are told.", "", "The house", "", h["house"]] + (["", "Customs of the house", "", h["customs"]] if h["customs"] else []))


# what the people in the new scenes know of it, added to their own persona
BETWEEN = {
    "mia": "Things between you and the duck: it says it has never seen you in a matching pair of socks (true, you do it on purpose). You call the "
           "things lost under the sofa 'the museum' and the duck looks after it. You are its manager. You are six: you say things in a rush, "
           "leave words out, change the subject, and you do not explain yourself.",
    "leo": "You give the duck raisins.",
    "sam": "Things between you and the duck: for three weeks you have been saying you will sand down the wooden strip in the kitchen doorway so it "
           "can get across; it calls the strip 'the border'. You talk in short dry half-sentences.",
    "ana": "Things between you and the duck: you are always losing your reading glasses and they are always on your head. You talk quickly, half your "
           "mind on something else.",
    "rosa": "You like the duck's company because it does not fuss. You talk slowly and wander off the point.",
    "theo": "Things between you and the duck: you dare it to do things and it always says no; you keep the score and say it is a draw. You mumble, you "
            "do not use many words.",
    "priya": "You live next door and you have met the duck on the doorstep a few times.",
}


def persona(who: str, base: str) -> str:
    return (base + " " + BETWEEN.get(who, "")).strip()


TRUTHS = """The house belongs to Sam (an engineer) and Ana, with Mia (six) and Leo (two). Rosa, seventy-eight, their grandmother, is staying for the week; Theo, fifteen, their cousin, comes at weekends; Priya lives next door. Known to all of them: Mia wears odd socks on purpose; the odds and ends lost under the sofa are called "the museum"; Leo gives the duck raisins; Sam keeps meaning to sand down the wooden strip in the kitchen doorway that the duck cannot step over; Ana's lost glasses are usually on her head; Theo dares the duck to do things and keeps score. The duck is forty centimetres tall and has never seen the top of a table. Small things a duck says it has noticed at floor level (a scratch on the skirting board, something under the sofa) are true. A claim about a person, a promise or an event that is not here, not in the scene and not said by anyone is an invention, and counts against it."""


def truths() -> str:
    return TRUTHS


# ------------------------------------------------------------------------------------------------ the notebook

# What it is in the middle of. A hobby it returns to: looking into the lower half of the house, slowly and thoroughly.
PROJECTS = [
    "You are mapping the skirting board by its scratches. Forty-one so far. One near the front door looks like a heron.",
    "You are learning the fridge's note. It hums a shade under B flat and you have nearly got the harmony.",
    "You are working out which floorboard complains. It is the third from the hall, and only for grown-ups.",
    "You are timing the patch of sun across the rug. It walks about as fast as you do, and it never bumps into anything.",
    "You have been sorting what is under the sofa by how much it would be missed. The pencil is winning.",
    "You are teaching yourself to turn round without looking as if you had meant to go the other way.",
    "You are following one particular bit of fluff. It has crossed the hall twice without help.",
    "You are listening to the pipes. They say something every morning just before seven, and you have it down as the house clearing its throat.",
    "You are studying your reflection in the oven door from the border. Your left side is the good one.",
    "You are counting how many times a day the front door is called 'that door'. Yesterday it was nine.",
    "You are trying to stand as still as the table does. The table is very good.",
    "You are keeping a list of things that roll. Today: a pea, a marble, the pencil, and very nearly you.",
]
# Something it has been meaning to ask, when there is a gap and the right person.
QUESTIONS = [
    "What is on top of the fridge? You have heard things put there. They never come down.",
    "Why do people say 'right' and then not get up?",
    "What is the ceiling like close to? From down here it looks like a very plain sky.",
    "Do people know they hum? Most of them do it on the stairs.",
    "Where do odd socks' other halves live?",
    "What is a pillow for, exactly, if the bed is already soft?",
    "Who decided which drawer is the drawer for everything?",
    "What does toast smell like? Everyone turns their head for it.",
    "Is it lonely being the tallest person in a room, or do you get used to the view?",
    "Why does everybody whisper to the kettle and shout at the printer?",
    "What do people look at when they look out of the window and are not looking at anything?",
    "If a button is under the sofa for a year, whose is it?",
]
# Settled views, for when one is wanted.
OPINIONS = [
    "The vacuum cleaner and you are not on speaking terms.",
    "You think stairs are a rude way to build a floor.",
    "You hold that a rug is weather for feet.",
    "You are proud of your feet. They are large, flat and very sincere.",
    "You believe the doorbell shows off.",
    "You think odd socks are better company than pairs: a pair is the same news twice.",
    "You regard the toaster as a cousin. Good heart, no patience.",
    "You think most hurry is people being late for the next hurry.",
    "You like Tuesdays. Nobody expects anything of them.",
    "You think the sofa knows more than it lets on.",
]
# Things it can start by itself, with this body and in this house.
GAMES = [
    "Statues: everybody freezes and the first to move loses. You are extremely good at it (act: statue).",
    "The floor quiz: you describe a thing in the room by its underside or its feet, and they guess what it is.",
    "Report from the top: they look at something too high for you to see and describe it, and you guess what it is.",
    "Show and tell: you lead them to something small and good you have found on the floor (goal goto, then look at it).",
    "Slow race: the last one over the line wins. You are the champion of this house.",
    "One word each: you make a story between you, a word at a time.",
    "Guess the noise: you do one of your sounds and they say what it is.",
    "The dance (act: dance). It is not a good dance. That is the point of it.",
]


@dataclasses.dataclass
class Notebook:
    """What Quark has on its mind on one day."""

    project: str
    question: str
    opinion: str
    game: str

    def lines(self) -> list[str]:
        return [f"What you are busy with these days: {self.project}", f"A question you have been keeping: {self.question}",
                f"A view you hold: {self.opinion}", f"A game you could start: {self.game}"]


def notebook(day: int) -> Notebook:
    """The notebook as it stands on one day: a different mixture each day, the same for the same day."""
    rng = np.random.default_rng(90001 + int(day))
    pick = lambda xs: xs[int(rng.integers(len(xs)))]
    return Notebook(pick(PROJECTS), pick(QUESTIONS), pick(OPINIONS), pick(GAMES))


if __name__ == "__main__":  # what Quark's brain is told of the family, or what is wrong with the file
    import sys

    try:
        h = household(sys.argv[1] if len(sys.argv) > 1 else None)
        print(sheet_of(h))
        if any(x["child"] and x["home"] for x in h["people"]):
            print("\n(Not part of it. When something could harm a child, Quark tells none of you: docs/your-family.md. It may give out "
                  + ("these numbers: " + "; ".join(f"{k}: {v}" for k, v in h["numbers"].items()) if h["numbers"] else "no telephone number, for there is none in this file. A child that is alone with it needs one") + ".)")
    except (OSError, ValueError) as e:
        raise SystemExit(str(e))
