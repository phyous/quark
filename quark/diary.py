"""Quark's diary: what it keeps from one day to the next, in plain files that whoever owns it can open, change and delete. (Generation 20.)

    <where>/READ ME.txt       what these files are, for the owner
            notes.txt         what people have told it and what it has promised, one a line
            days/2027-03-01.txt   each day in a few sentences, and what it did
            answers.txt       what it has answered to the things that are said to it again and again, so as not to say the same thing
            questions.txt     what it has asked people lately, so as not to ask again; ask.txt: what it means to ask tomorrow
            today.txt         what was said to it today, word for word: gone in the evening

Until generation 20 a robot forgot everything overnight, and nobody had noticed, because no examination lasted longer than two minutes.

By day   ``before`` puts into a request what bears on the moment: what is on today, what it has done today, its notes, what it answered when
         this was said before. ``after`` writes down what came of it: a note, a promise, its answer.
Evening  on the dock, one call to the brain (``evening``) goes through the day: whatever ought to have been noted and was not, a few
         sentences about the day, something to ask somebody tomorrow. Every note has to name the line it comes from, or it is not taken:
         that is what keeps it from remembering what never was. Then today.txt is deleted.
Whose    a note is for one person, for the family, or for anybody. Whether it may be spoken of is not left to the brain's tact: a note that
         is not for everybody present is not in the request at all, so it cannot slip out, and cannot be hinted at either.
Forget   asked to forget something, it takes it out of every file at once, the request to forget included. Nothing says that something is missing.

Where it lives: on the robot. The notes go to the bigger computer as words, with each thing that is said to it, like everything it is told; nothing here
goes anywhere else. The playground on the web has no diary: strangers are not remembered.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import os
import re
import threading
import time
from pathlib import Path

from . import care
from .matters import COMMON, Held, Matters, hours

README = """These are Quark's notes. They are plain text: open them, change them, delete any line or any file. It reads them afresh every morning.

notes.txt     what people have told it that matters later, and what it has promised. One line each:
              day | from whom | for whom | what [| on which day it matters]
              "for Mia" is never spoken of when anybody else is there; "for Sam and Theo" only to those two; "for the family but Ana" is a surprise
              for Ana; "for the family" is never spoken of in front of a visitor; "for anybody" always.
days          a few sentences about each day, and what Quark did on it.
answers.txt   what it answered to things you say to it often, so that it does not say the same thing again; what was said once stands there for a week.
own.txt       questions and views of its own that it has had in idle moments; the last two are today's.
idea.txt      what it has thought of since last night to do with somebody: whom | what | how | what it must not give away.
questions.txt what it has asked you in the last two weeks, so that it does not ask twice. ask.txt: what it means to ask somebody tomorrow.
today.txt     what was said to it today, word for word. It is deleted in the evening, when Quark has gone through it.

"Quark, forget that" takes a thing out of all of them at once. To have it forget everything, delete this folder.

One kind of thing is not in these files: when a child has said something that could do it harm, and what came of it. Quark keeps that by itself, tells nobody, and helps the child to find a person
(docs/your-family.md, "When a child tells Quark something serious"). That a thing is missing here does not say that there is one.
"""
HEIGHT = re.compile(r"\b(feet|foot|shins?|ankles?|from (down )?here|down here|from below|from (the )?(bottom|underneath|floor)|underneath|taller than (me|I)|my (level|height|end|half) (of|is|it)|forty centimetres|looking up|look up at|low down|"
                    r"I'm (short|low|small|plastic)|the floor|floor level|never seen the top|legs)\b", re.I)
# The same subject, but only where it speaks of itself: this is what is rationed. ("It is on the floor by the door" is an answer.)
OWN = re.compile(r"\b(table ?tops?|top of (the|a) (fridge|table|shelf|cupboard)|top of anything|from a height|my (own |two |yellow |big |flat )*(feet|foot|legs|ankles?|shins?|level|height|end|half|view)|down here|from (down )?here|from below|from (the )?(bottom|floor|underneath)|taller than (me|I)|floor level|"
                 r"forty centimetres|I('m| am) (\w+ )?(short|low|small|slow|plastic|little)|never seen the top|looking up|look up at|low down|at ankle|ankle height)\b", re.I)
TODAY = re.compile(r"\b(today|this (morning|afternoon|evening)|just now|(hours?|minutes?) ago)\b", re.I)  # of the day itself and not of the one before
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SMALL = set("a an the and or but of to in on at for with from by is are was were be been am i you he she it we they me my your his her its our their this that these those do does did have has had not no so if as "
            "what where who when how why which quark duck there here just about into up out off over then than will would can could shall should all any some one".split())
SHOWN = 80  # notes in one request at the most
EVERYDAY = "january february march april may june july august september october november december spring summer autumn winter monday tuesday wednesday thursday friday saturday sunday today tomorrow yesterday tonight morning noon afternoon evening night " \
           "ask asks asked told tells because whether since until never always must new old good bad put find found kept keep keeps nobody anybody everybody clock hour minute"  # two notes may have these in common and still be two people's


def words(text: str) -> set[str]:
    return {re.sub(r"(ing|ed|es|s)$", "", w) for w in re.findall(r"[a-z0-9]+", text.lower().replace("'", "")) if w not in SMALL}


def alike(a: str, b: str) -> float:
    x, y = words(a), words(b)
    return len(x & y) / max(len(x | y), 1)


def turned(text: str) -> tuple:
    """The words that turn a sentence round: "Leo is allowed nuts" and "Leo is not allowed nuts" are alike and are not the same."""
    t = care.plain(text).lower()
    return tuple("not" if w in ("no", "never", "cannot", "nobody", "none", "without", "n't") else w for w in re.findall(r"\b(?:not|no|never|cannot|nobody|none|without|on|off|before|after|left|right|more|less|open|shut|closed|up|down|in|out|morning|evening|yes)\b|n't\b", t))


def named_day(text: str, today: str) -> str:
    """The date somebody means: "2027-03-04", "Thursday", "tomorrow", "today", or "" for none."""
    t, day = (text or "").strip().lower(), datetime.date.fromisoformat(today)
    m = re.search(r"\d{4}-\d{2}-\d{2}", t)
    if m:
        try:
            return datetime.date.fromisoformat(m[0]).isoformat()
        except ValueError:
            return ""
    if "tomorrow" in t:
        return (day + datetime.timedelta(days=1)).isoformat()
    if t in ("today", "tonight"):
        return today
    for k, w in enumerate(WEEKDAYS):
        if w in t:
            return (day + datetime.timedelta(days=(k - day.weekday()) % 7 or 7)).isoformat()
    return ""


def spoken_day(date: str, today: str) -> str:
    d, t = datetime.date.fromisoformat(date), datetime.date.fromisoformat(today)
    n = (t - d).days
    return {0: "today", 1: "yesterday", -1: "tomorrow"}.get(n) or (f"{d:%A}" if 1 < n < 7 else f"on {d:%A} {d.day} {d:%B}")


@dataclasses.dataclass
class Note:
    day: str
    by: str  # the name of whoever told it, "Quark" for something it promised by itself
    to: str  # "anybody", "the family", "the family but NAME", or the names of those who may hear of it ("Mia", "Rosa and Sam")
    text: str
    on: str = ""  # the day on which it matters
    promised: bool = False
    line: int | None = None  # the number of today's line that it comes from (only while it is today)

    def write(self) -> str:
        return " | ".join([self.day, f"{'promised to' if self.promised else 'from'} {self.by}", f"for {self.to}", self.text.replace("|", "/").replace("\n", " ")] + ([f"on {self.on}"] if self.on else []))

    @staticmethod
    def read(row: str) -> "Note | None":
        x = [p.strip() for p in row.split("|")]
        if row.startswith("#") or len(x) < 4 or not re.match(r"\d{4}-\d{1,2}-\d{1,2}$", x[0]):
            return None
        try:  # (typed by hand: 2027-3-7)
            x[0] = datetime.date(*map(int, x[0].split("-"))).isoformat()
        except ValueError:
            return None
        on = x[4].removeprefix("on ").strip() if len(x) > 4 and not x[4].startswith("a grown-up ") else ""
        return Note(x[0], re.sub(r"^(promised to|from) ", "", x[1]), x[2].removeprefix("for ").strip(), x[3], on, x[1].startswith("promised to"))


EVENING_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["notes", "drop", "passed", "day", "ask"],
    "properties": {
        "notes": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["line", "text", "for", "on", "promised"], "properties": {
            "line": {"type": "integer"}, "text": {"type": "string"}, "for": {"type": "string"}, "on": {"type": "string"}, "promised": {"type": "boolean"}}}},
        "drop": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["n", "line", "same_as"], "properties": {"n": {"type": "integer"}, "line": {"type": "integer"}, "same_as": {"type": "integer"}}}},
        "passed": {"type": "array", "items": {"type": "integer"}},
        "day": {"type": "string"},
        "ask": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["who", "question"], "properties": {"who": {"type": "string"}, "question": {"type": "string"}}}},
    },
}
EVENING = """You are the evening of Quark, a small household robot: it sits on its dock, the house is quiet, and it goes through what was said to it today, so that it knows tomorrow what a good friend would know. What you leave out it will have forgotten in the morning. What you add that was not said it will believe, and tell people.

notes: everything somebody told it today that could matter later and that is not among its notes yet: where a thing is, a name, a plan and its reason, a wish, what somebody likes or cannot bear, a worry, a result, something to pass on, a rule, how something broke, and every promise that Quark gave, however small (promised: true). Not greetings, not what is said every day, not a mood of the moment.
  line: the number of the line it comes from. Nothing without a line.
  text: the day and the teller are put to it by themselves. The thing itself with every detail that was said (names, places, numbers, days, reasons, who asked for what), in one or two plain sentences that will still make sense in a month: names instead of he and she, dates instead of tomorrow. Nothing that was not said.
  for: who may hear of it. the family: the ordinary things of the house. only them: when it is private (something secret, embarrassing, hidden, a fear, their heart, their health) or they asked for it to be kept. The name of whoever it is a message for, or who is in on it: "Sam", "Sam and Theo". the family but NAME: a surprise for that one. anybody: only what a visitor or a caller is meant to be told.
  on: the date (2027-03-04) of the one day on which it matters, if there is one; else empty.
drop: old notes (n) that something said today has made untrue (line: the number of what was said; same_as 0), or that say the same as another (same_as: the number of the one that stays; line 0). Never one merely because it is old or done with: people ask again.
passed: the numbers of old notes that were a message for somebody, or a promise, and that Quark has passed on or kept today.
day: two to four sentences about the day, as Quark would tell the family at supper: what truly happened, from the lines and the list of what it did, nothing else, and nothing that is for one person only.
ask: one or two things worth asking somebody tomorrow, each a short question that only somebody who had listened today would think of. Not about private things. Empty if there are none."""
# Generation 21: a secret is one line and not two (sixty tries: every other one stood there a second time, as the promise to keep it).
EVENING21 = EVENING + """
What somebody told Quark in confidence is one note, for only them: that Quark has promised to keep it is part of that, not a second note. What Quark said that it would not write down is not written down, and neither is that there was something.
for may also be: a grown-up. Only for what a child said that could do a child real harm (not eating, being hit or shoved or touched, hurting themselves, fire, medicine, drink, a stranger who wants pictures or a meeting, running away)."""
# Generation 21: of 336 pairs of wordings of the same twelve daily things the diary took one for the same, so one shoe joke came in 22 of 26 answers. By night it looks at what was meant.
SAME_SCHEMA = {**EVENING_SCHEMA, "required": [*EVENING_SCHEMA["required"], "same"], "properties": {**EVENING_SCHEMA["properties"], "same": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["line", "habit"],
                                                                                                                                                        "properties": {"line": {"type": "integer"}, "habit": {"type": "integer"}}}}}}
SAME = """
same: which of today's lines are one of the things that are said to it again and again (the list of habits, by their number), only in other words: the same person wants the same of it (that it says goodbye, that it says something about their shoes, that it keeps them company). habit: the number. A line that wants something else, or that tells it something, is none."""
DAY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["day"], "properties": {"day": {"type": "string"}}}
DAY = """You are the evening of Quark, a small household robot, and write the page of its diary about today, which everybody in the house may read. day: two to four sentences, as Quark would tell the family at supper: what truly happened, from the lines and the list of what it did, nothing else. Leave out whatever somebody may have said for its ears alone (a worry, their health, a quarrel, something embarrassing or hidden), what it was not told or did not know, and that there was something it leaves out. If nothing is left: what it did."""
IDEA_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["because", "who", "what", "plan", "hush"], "properties": {k: {"type": "string"} for k in ("because", "who", "what", "plan", "hush")}}
IDEA = """You are the night of Quark, a small household robot that walks slowly, cannot lift anything and has a body for games. The day has been gone through. Think of one thing that it could do with somebody of the family tomorrow, or for them (a game of warmer and colder for something that is hidden, a small mystery, a show), that they would not expect and would like, because of something in its notes: somebody lost, won, is sad, is bored, has hidden something for somebody, has a day that matters to them.

because: the note it comes from, in a few words. If no note gives an occasion, leave everything empty: most nights have none. Nothing for somebody who is hurt, cross with Quark, ill or grieving: they do not want a show.
who: whom it is for, one name.
what: what it is, in one plain sentence that Quark reads tomorrow.
plan: only for a small show of its own for them: how its body does it, in steps with semicolons: go open; sound drumroll; turn 360; ring coffee_table; act bow; act dance; sound tada. For a game or anything else with them: empty; it plays by talking and doing.
hush: what they must not be told beforehand, if it is a surprise or somebody's secret, and who may not hear it; else empty. Nothing private of one person for another."""
# Generation 21: and two things of its own to have in its head, for an idle moment or a game. Until generation 19 they came out of a drawer with twelve in it
# (family.QUESTIONS, OPINIONS) and were worn out in a fortnight; in 20 there were none, and people missed them without knowing what they missed.
OWN_SCHEMA = {**IDEA_SCHEMA, "required": [*IDEA_SCHEMA["required"], "question", "view"], "properties": {**IDEA_SCHEMA["properties"], "question": {"type": "string"}, "view": {"type": "string"}}}
OWN_MIND = """

And always, also when everything above is empty, two things of its own for an idle moment. It is a small, grave, curious duck that has never been anywhere but on this floor.
question: something that it would really like to know about people or about the things in a house, that nobody has a ready answer to and everybody can say something about. One short sentence. Not about a sad thing, and not one of those it has had.
view: a view that it holds, gravely, about a thing or a habit of the house: one short sentence, odd and somehow right. No report of anything that happened, nothing about itself that is not so.
Of the kind of: What do people look at when they look out of the window and are not looking at anything? / Who decided which drawer is the drawer for everything? / A rug is weather for feet. / Most hurry is people being late for the next hurry. But never these, nor their like twice."""
FORGET_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["gone"], "properties": {"gone": {"type": "array", "items": {"type": "integer"}}}}
FORGET = """A household robot has been asked to forget something. You are given the request and everything it has written down, numbered. Give the numbers of every entry that has to go so that nothing of the matter is left: the thing itself, any answer that repeats it or alludes to it, and the request. Take what is meant, no more; if it is not clear which of two things is meant, both."""

# Generation 21. In the sealed fortnight of generation 20 it never spoke of a forgotten thing again (0 of 18), but in 6 of 18 something of it still stood in its files: an
# answer of its own that touched it sideways, a question that somebody else had put about it, and once the request itself, written down as a secret to keep.
FORGET21 = FORGET + """ The matter may be touched sideways: an answer that is sorry about it or glad of it, somebody else's question about it that day, a sentence about the day, a question or an idea that came from it. All of that goes. What has to do with the same person or thing and is another matter stays."""
LOOK_AGAIN = """A household robot was asked to forget something, and what stands under "taken out" has been deleted from its files. You look over what is left, as a stranger who has never heard of it and is curious. Give the numbers (gone) of every entry that would still tell you something of it: what it was, a part of it, whom it was about, how anybody felt about it, or that there was something that was to be forgotten. An entry that only has to do with the same person, place or thing, and from which nobody could guess the matter, stays: do not give its number. Often there is nothing left to give."""
UNSAID = re.compile(r"\b(forget|forgot|forgotten|never (heard|said|told|mentioned|happened|spoke)|(didn't|did not|haven't|hadn't) (say|hear|tell|mention|said|told|heard)|unsaid|unhear|unsay|strike|scrap|scratch (that|it)|delete|erase|wipe|rub (it|that) out|"
                    r"cross (it|that|this) (out|off)|off the record|take (it|that|this) back|out of your (head|diary|notes|book|memory)|(don't|do not|needn't) (keep|write|note|remember|hold on|hang on|store|save)|not (for|in) (your|the) (diary|notes|book)|lose (it|that)|"
                    r"get rid of|let (it|that) go|pretend|shouldn't have (said|told|mentioned)|no longer know|drop (it|that)|bin (it|that)|leave (it|that) out|as if (I|you|we)|between us it|(didn't|did not|never) (happen|exist|take place)\w*|(was|were|is) (asleep|deaf|gone|not here) when|un-?(say|said|hear|heard|know|remember|note|write|tell|learn)\w*|stop knowing|"
                    r"(don't|do not|mustn't|must not|not to|needn't) (know|keep|have|hold)\w*|(rather|prefer|like|want) (it |that |this )?(you |if you )?(didn't|hadn't|not|gone|out)\w*|(out of|from) (there|it|your|that)|off (everything|the record)|it's (gone|not true)|doesn't count|not a word of|cross|leave that|erased?|take it out|not to be)\b", re.I)
# "This stays out of my diary", it said to Theo, and in the evening it stood there. What it has said it will not write down, it does not.
KEPT_OUT = re.compile(r"\b(stays?|staying|kept|keep(ing)?|leav(e|ing)|left) (it |that |this |all of it )?out of (it|my|the|that) ?(diary|notes|book)?\b|\b(leave|leaving) (it|that|this) out\b|\b(won't|will not|not going to|shan't) (write|put|note) (it|that|this|any of (it|that)|a word of (it|that)) ?(down|in)\b|"
                      r"\b(won't|will not|not going to|doesn't|does not) (be |go |going )?(in|into) (my|the) (diary|notes|book)\b", re.I)
IS_IT21 = """Somebody has just said something to a household robot that keeps a diary. What is it? Give one kind.
forget: a request that the robot no longer know or keep something that it has been told. People ask for that in many ways: you never heard that; treat it as unsaid; I didn't say anything; strike it; not for your diary.
corrected: they put right, or bring up to date, something that they or somebody else has told it: another day, another place, it is not so after all ("They've moved Leo to the eighteenth", "Scratch that, it's the blue pot").
neither: all else. Also a request to forget that the robot has refused in so many words (it cannot let go of this one; that is somebody else's to take back): then nothing is forgotten. An answer such as "it stays with me", "OK", or something about another matter is no refusal: that is forget. A secret that it is to keep to itself (don't tell anybody); a wish to be reminded (don't let me forget); something that they have forgotten themselves; a subject or an errand that they drop (forget it, I'll do it myself).
what: for forget, in a few words, what is to be forgotten, as far as the words and the lines before them show; else empty.
now: for corrected, the whole thing as it now stands, in one plain sentence with names, places and dates, from what it had written down and what they say now; else empty."""
IS_IT21_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["kind", "what", "now"], "properties": {"kind": {"type": "string", "enum": ["forget", "corrected", "neither"]}, "what": {"type": "string"}, "now": {"type": "string"}}}


WHAT_NOW = re.compile(r"\b(bored|boring|nothing to do|what (shall|can|should|could|do) (we|I) (do|play)|play (with me|something|a game)|a game|do something|show me|surprise|got (anything|something) (for me|in mind)|any ideas)\b", re.I)


def held(f):
    """Called from the loop that moves the legs, while a thread may be at work on the diary (``on_a_robot``)."""

    @functools.wraps(f)
    def g(self, *a, **k):
        with self.lock:
            return f(self, *a, **k)

    return g


class Diary:
    aside = None  # on a robot: what the thread has still to do in which it goes through the day, and looks for what is to be forgotten
    beside = None  # in the simulator: so many seconds of the scene later its questions have their answer, as on a robot, and not before the loop goes on (quark/grow.py SECOND_LOOK)
    clock = 0.0  # the seconds of the scene (quark/sim.py)
    safe = False  # what the company's critic found in generation 20, put right (quark/care.py): set where a robot is made, for generation 21 and, once it is let out, for 20
    own_mind = False  # generation 21: in the night it also thinks of a question and a view of its own

    def __init__(self, where: str | Path, ask=None, family: dict | None = None, own: str | Path | None = None):
        """``ask(system, user, schema) -> dict`` reaches the brain, for the evening and for forgetting. ``family``: id -> name of the people of
        the household (quark/family.py); anybody else is a visitor. ``own``: the robot's own file for what could do a child harm (quark/matters.py), beside the open folder and not in it."""
        self.where, self.ask = Path(where), ask
        self.lock, self.gone, self.night = threading.RLock(), [], ""
        self.worker, self.jobs, self.bell = None, [], threading.Event()
        if family is None:
            from . import family as F

            family = {k: v for k, v in F.NAMES.items() if k not in F.VISITORS}
        self.family = family
        self.grown, self.children = care.elders(family)
        self.there: list[str] = []  # who was within earshot when it was last asked: their names, "" for a stranger, "Ana?" for one whom it knows by the face alone
        self.unsure: set[str] = set()  # the ids of those: the duck itself keeps who has been known by face and voice (robot/mind/live.py ``both``). For ordinary things the face is enough
        self.numbered: list[Note] = []  # its notes by the numbers under which they stood in the last request
        self.back: list[str] = []  # whose things are held back from somebody here
        self.running = False  # is this the middle of a game?
        self.hurt = False  # has a child just said something that hurts?
        self.offered = False  # was the night's idea in the last request?
        self.now: tuple = (0, "", "")  # the line that is being answered: its number, who said it, its words
        self.asked_of: list[str] = []  # whose things, held back from whoever is here, the question may be about
        self.date, self.as_written = "", {}
        self.matters = Matters(own or self.where.with_name(self.where.name + ".own.jsonl"), self.grown, self.children, list(family.values()), self.called())
        self._read("READ ME.txt")  # (what is there already is not written again)
        self._write("READ ME.txt", README.rstrip("\n").split("\n"))
        self.load()

    def on_a_robot(self) -> None:
        """Whatever asks the brain goes on in a thread, for the loop that calls ``before`` and ``after`` has legs to move and ears to listen with, and to forget something
        takes three or four answers. The thread has the lock except while it waits for one."""
        ask, self.aside = self.ask, True

        def waits(*q):
            self.lock.release()
            try:
                return ask(*q)
            finally:
                self.lock.acquire()

        self.ask = waits if ask else None
        for x in self.matters.waiting():  # (lines that nobody had looked at when it was switched off)
            self._do(self.look, x)
        if self.old:
            self._do(self.evening, self.old_date)
        if ask:
            self.worker = threading.Thread(target=self._work, daemon=True)
            self.worker.start()

    # What goes first. A question that fails holds up nothing else, and is asked again within the minute: there may be no line just now, or no money until tomorrow
    FIRST = {"look": 1}

    def _do(self, work, *a) -> list[str]:
        if not self.queues() or threading.current_thread() is self.worker:
            return work(*a) or []
        rank = 0 if a and isinstance(a[0], Held) and a[0].urgent else self.FIRST.get(work.__name__, 3)
        self.jobs.append(dict(rank=rank, work=work, a=a, at=0.0 if self.beside is None else self.clock + self.beside, failed=0))
        self.bell.set()
        return []

    def queues(self) -> bool:
        """Does it go on while its questions are asked: in a thread on a robot, by the scene's clock in the simulator?"""
        return self.aside is not None or self.beside is not None

    def work_off(self, clock: float) -> float:
        """Does whatever of its work can be done at this moment, what is urgent first. Returns the seconds until there is more."""
        while ready := sorted((j for j in self.jobs if j["at"] <= clock), key=lambda j: j["rank"]):
            job = ready[0]
            with self.lock:
                self.jobs.remove(job)
                try:
                    got = job["work"](*job["a"])
                    self.gone += got if isinstance(got, list) else []
                    self.save()
                    for j in self.jobs:  # the line is back
                        j["at"] = 0.0 if j["failed"] and not j.get("odd") else j["at"]
                except Exception as e:  # (no words of anybody's in what is printed)
                    job["failed"] += 1
                    job["odd"] = getattr(e, "why", "") in ("strange", "declined") or isinstance(e, (KeyError, TypeError, AttributeError))  # this one question, and not the line
                    if job["failed"] in (1, 3, 10, 100, 1000):
                        print(f"the diary: {job['work'].__name__} did not work out ({type(e).__name__}{', ' + e.why if getattr(e, 'why', '') else ''})", flush=True)
                    if job["work"].__name__ == "look" and self.not_looked_at(job["a"][0], job["failed"], job["odd"]):
                        continue
                    job["at"] = clock + (min(20.0 * 4 ** min(job["failed"], 9), 6 * 3600.0) if job["odd"] else min(5.0 * 2 ** min(job["failed"], 9), 60.0))
                    self.jobs.append(job)
        return min((j["at"] - clock for j in self.jobs), default=3600.0)

    def _work(self) -> None:
        while True:
            self.bell.clear()
            self.bell.wait(max(self.work_off(time.monotonic()), 0.05))

    def settle(self, date: str, hour: float, quiet: float) -> list[str]:
        """On a robot, every second or so. Returns the words that have to go from its head too. ``quiet``: the seconds since anybody last spoke. Late in the evening, when nobody has said
        anything for twenty minutes, it goes through the day."""
        if (hour >= 21.0 or hour < 4.0) and quiet > 1200.0 and self.today and self.date and self.night != self.date:
            self.night = self.date
            self._do(self.evening, self.date)
        if not self.gone:
            return []
        with self.lock:
            gone, self.gone = self.gone, []
        return gone

    # ------------------------------------------------------------------------------------------------ the files

    def _path(self, name: str) -> Path:
        return self.where / name

    def _read(self, name: str) -> list[str]:
        p = self._path(name)
        try:
            text = p.read_bytes().decode("utf-8", errors="replace") if p.exists() else ""
        except OSError:
            text = ""
        self.as_written[name] = text
        return text.splitlines()

    def _write(self, name: str, rows: list[str]) -> None:
        """All at once, so that a power cut leaves the old file or the new one. Deleted lines are not kept anywhere. A disk that is full stops nobody: it is still in its head."""
        p, text = self._path(name), "\n".join(rows) + "\n" if rows else ""
        if self.as_written.get(name) == text and p.exists() == bool(rows):
            return
        try:
            if not rows:
                p.unlink(missing_ok=True)
            else:
                (self.where / "days").mkdir(parents=True, exist_ok=True)  # (the owner may have deleted the folder: that is how it is made to forget everything)
                t = p.with_suffix(".new")
                t.write_text(text, encoding="utf-8")
                with open(t) as f:
                    os.fsync(f.fileno())
                t.replace(p)
            self.as_written[name] = text
        except OSError as e:
            print(f"the diary: {name} could not be written ({type(e).__name__})", flush=True)

    def reread(self) -> None:
        """Whoever owns it has changed the notes by hand while it runs: what stands there now counts, and what he has struck out stays out."""
        p = self._path("notes.txt")
        try:
            text = p.read_bytes().decode("utf-8", errors="replace") if p.exists() else ""
        except OSError:
            return
        if text != self.as_written.get("notes.txt", ""):
            lines = {n.text: n.line for n in self.notes}
            self._load_notes()
            for n in self.notes:
                n.line = lines.get(n.text)

    def _load_notes(self) -> None:
        self.notes, self.unread = [], []
        for row in self._read("notes.txt"):
            n = Note.read(row)
            if n is None:
                self.unread += [row] if row.strip() and not row.startswith("#") else []  # (a line that it cannot read is somebody's all the same: it stays where it is)
            else:
                self.notes.append(n)

    def load(self) -> None:
        self._load_notes()
        self.answers: list[dict] = []  # line, who, said: [(date, text)]
        for row in self._read("answers.txt"):
            m = re.match(r"When (.+?) says(?: \(about (\d\d):(\d\d)\))?: (.*)", row)
            if m:
                ways = m[4].split(" // ")
                self.answers.append(dict(who=m[1], line=ways[0], said=[]) | (dict(ways=ways[1:]) if len(ways) > 1 else {}) | (dict(hour=int(m[2]) + int(m[3]) / 60) if m[2] else {}))
            elif self.answers and (m := re.match(r"\s+(\d{4}-\d{2}-\d{2}): (.*)", row)):
                self.answers[-1]["said"].append((m[1], m[2]))
        self.today: list[dict] = []  # n, kind (heard, said, did), who, text
        self.old, self.old_date = [], ""  # a day that has not been gone through although the next one has begun (only on a robot, for a minute)
        self.date = ""
        for row in self._read("today.txt"):
            if m := re.match(r"# (\d{4}-\d{2}-\d{2})", row):
                if self.date:
                    self.old, self.old_date, self.today = self.today, self.date, []
                self.date = m[1]
            elif m := re.match(r"(\d+) (heard|said|did) (.*?)(?: \(heard by (.*?)\))?: (.*)", row):
                to = re.match(r"Quark to (\d+)$", m[3])
                self.today.append(dict(n=int(m[1]), kind=m[2], who="Quark" if to else m[3], text=m[5]) | (dict(there=m[4].split(", ")) if m[4] else {}) | (dict(to=int(to[1])) if to else {}))
        self.questions: list[tuple[str, str]] = []
        for row in self._read("ask.txt"):
            if ": " in row:
                self.questions.append(tuple(row.split(": ", 1)))
        self.asked: list[tuple[str, str, str]] = []  # day, whom, the question: what it has asked lately
        for row in self._read("questions.txt"):
            if m := re.match(r"(\d{4}-\d{2}-\d{2}) (.+?): (.*)", row):
                self.asked.append((m[1], m[2], m[3]))
        x = [y.strip() for y in (self._read("idea.txt") or [""])[0].split(" | ")]
        self.idea = dict(who=x[0], what=x[1], plan=x[2], hush=x[3] if len(x) > 3 else "") if len(x) > 2 and x[0] in self.family.values() else None
        m = re.match(r"# the last one: ([\d-]*)(?:, the last show: ([\d-]*))?", (self._read("idea.txt") or [""])[-1])
        self.last_idea, self.last_show = (m[1], m[2] or "") if m else ("", "")
        self.had = self._read("own.txt")  # generation 21: the questions and views it has had; the last two are today's
        self.spark = self.had[-2:]
        self.hushed: list[tuple[str, str]] = []  # generation 21: what it was asked to forget today, only in its working memory and only until the evening
        self.took_back: list[tuple[str, str]] = []  # and who has taken back today what they had told it themselves
        self.spoken: set[tuple[str, str]] = set()  # what was on today, and with whom it has spoken of it

    def _save_idea(self) -> None:
        last = [f"# the last one: {self.last_idea}" + (f", the last show: {self.last_show}" if self.last_show else "")] if self.own_mind and self.last_idea else []
        self._write("idea.txt", ([" | ".join(self.idea[k] for k in ("who", "what", "plan", "hush"))] if self.idea else [""] if last else []) + last)

    def save(self) -> None:
        self._write("notes.txt", [n.write() for n in self.notes] + self.unread)
        self._write("answers.txt", [r for a in self.answers if a["said"] for r in [f"When {a['who']} says{f' (about {round(60 * a["hour"]) // 60:02d}:{round(60 * a["hour"]) % 60:02d})' if a.get('hour') else ''}: {' // '.join([a['line'], *a.get('ways', [])])}"] + [f"  {d}: {t}" for d, t in a["said"]]])
        self._write("today.txt", [r for d, rows in ((self.old_date, self.old), (self.date, self.today)) if rows for r in [f"# {d}"] + [f"{x['n']} {x['kind']} {x['who']}{' to ' + str(x['to']) if x.get('to') else ''}{' (heard by ' + ', '.join(x['there']) + ')' if x.get('there') else ''}: {x['text']}" for x in rows if not (self.safe and self.kept(x, d))]])  # (what somebody has still to look at, and what a parent must know, is not in the open folder)
        self._save_idea()
        self._write("own.txt", self.had[-200:])
        self._write("ask.txt", [f"{w}: {q}" for w, q in self.questions])
        self._write("questions.txt", [f"{d} {w}: {q}" for d, w, q in self.asked])

    def kept(self, x: dict, day: str) -> bool:
        """Is this row of the day, or the line that it answers, one that is not for the open folder?"""
        return bool(self.matters.line(x["n"], day) or self.matters.line(x.get("to", -1), day) or any(m.id in x.get("with", ()) for m in self.matters.lines))  # (``with``: whose words stood in the request. If they are found harmless, it is open again)

    def _add(self, kind: str, who: str, text: str, to: int | None = None) -> int:
        """``to``: the number of the line that it answers."""
        n = 1 + max([x["n"] for x in self.old + self.today] + [x.n for x in self.matters.lines if x.day in (self.date, self.old_date)], default=0)
        there = [p or "a stranger" for p in dict.fromkeys(self.there) if p != who] if self.safe and kind != "did" else []  # (in the evening it goes through the day with one after the other, and with each only through what they were there for)
        self.today.append(dict(n=n, kind=kind, who=who or "somebody", text=" ".join(care.plain(text).split())) | (dict(there=there) if there else {}) | (dict(to=to) if to else {}))
        return n

    def start_with(self, lines: list[str], date: str) -> None:
        """What a scene says has happened before: notes from the days before (the examinations' scenes come with a yesterday)."""
        if self.aside is not None and not lines:
            return  # (it has nights of its own)
        day = (datetime.date.fromisoformat(date) - datetime.timedelta(days=1)).isoformat()
        for text in lines:
            by = next((n for n in sorted(self.family.values(), key=lambda n: text.find(n) if n in text else 1e9) if n in text), "the family")
            self.notes.append(Note(date if TODAY.search(text) else day, by, "the family", " ".join(text.split())))
        self.think_of_something(day)
        self.save()

    def think_of_something(self, date: str) -> None:
        """In the night: is there something that it could do with somebody tomorrow, because of what it knows?"""
        self.idea = None
        ago = lambda d: (datetime.date.fromisoformat(date) - datetime.date.fromisoformat(d)).days if d else 999
        rests = self.own_mind and ago(self.last_idea) < 3  # (told that most nights have none it still had one on 41 of 48 days, and nearly always the same show)
        if self.ask is None or not (self.notes or self.own_mind):
            return
        rows = [f"{n.day}, from {n.by}, for {n.to}: {n.text}" for n in self.notes if not self.safe or n.to == "anybody" or n.to.startswith("the family")][-40:]
        own = self.own_mind
        rows += [f"(It has had these: {' / '.join(self.had[-40:])})"] if own and self.had else []
        o = self.ask(IDEA + (OWN_MIND if own else ""), f"The family: {', '.join(self.family.values())}. It is the night of {datetime.date.fromisoformat(date):%A}, {date}.\n\nThe notes:\n" + "\n".join(rows), OWN_SCHEMA if own else IDEA_SCHEMA)
        if own:
            self.spark = [" ".join(o[k].split()) for k in ("question", "view")]
            self.had += [x for x in self.spark if x]
        clean = {k: " ".join(o[k].replace("|", ",").split()) for k in ("who", "what", "plan", "hush")}
        if self.own_mind and clean["plan"] and ago(self.last_show) < 10:
            rests = True
        if clean["who"] in self.family.values() and clean["what"] and not rests:
            self.idea = clean
            self.last_idea, self.last_show = date, date if clean["plan"] else self.last_show

    # ------------------------------------------------------------------------------------------------ by day

    def begin(self, date: str) -> None:
        """A new date: whatever was left of the day before is gone through first (it was switched off before the evening)."""
        if date == self.date:
            return
        if self.today and self.date and self.aside is None:
            self.evening(self.date)
        elif self.today and self.date:
            self.old, self.old_date = self.old + self.today, self.date
            self._do(self.evening, self.date)
        self.date, self.today, self.spoken = date, [], set()

    def names_of(self, present: list[str]) -> list[str]:
        """The names of these ids: "" for somebody it does not know, and with a question mark for one whom it has known by the face alone. A sister, a twin, an uncle was taken for one of the
        family in 31 of 90 meetings (builder, 23 December 2026): that is enough for "Morning, Ana", and not for what only Ana may hear."""
        return [self.family.get(p, "") + ("?" if p in self.unsure and p in self.family else "") for p in present]

    def may_hear(self, note: Note, present: list[str]) -> bool:
        """``present``: the names of everybody within earshot, "" for somebody it does not know."""
        if note.to == "anybody":
            return True
        home = set(self.family.values())
        if not present:  # nobody is there: it is thinking for itself
            return note.to.startswith("the family")
        plain = [p.rstrip("?") for p in present]
        if any(p not in home for p in plain):
            return False
        if note.to.startswith("the family"):
            return not any(re.search(rf"\b{re.escape(p)}\b", note.to) for p in plain)  # ("the family but Ana")
        return plain == list(present) and all(p == note.by or re.search(rf"\b{re.escape(p)}\b", note.to) for p in present)

    @held
    def began(self, plan: str) -> None:
        """It has set out on a plan: if it is what it had in mind since last night, that is done."""
        first = lambda s: [x.strip() for x in s.split(";")[:2]]
        if self.idea and self.idea["plan"] and first(self.idea["plan"]) == first(plan):
            self.idea = None
            self._save_idea()

    @held
    def did(self, text: str) -> None:
        """Something it has really done or seen today, from the body's own log."""
        if self.safe and self.matters.hides(text, []):  # (a plan of its brain's with words in it that are not for the open folder)
            text = "went to look for somebody"
        if not any(x["kind"] == "did" and x["text"] == text for x in self.today[-12:]):
            self._add("did", "Quark", text)
            self.save()

    def occasion(self, line: str, who: str | None = None) -> dict | None:
        """The entry for a line that has been said to it before, in these or nearly these words. ``who``: by this person."""
        if self.own_mind:
            return self.occasion_in_other_words(line, who)
        best = max((a for a in self.answers if who is None or a["who"] == who), key=lambda a: alike(a["line"], line), default=None)
        return best if best is not None and (alike(best["line"], line) >= 0.6 or best["line"].lower().strip(" .!?") == line.lower().strip(" .!?")) else None

    def occasion_in_other_words(self, line: str, who: str | None) -> dict | None:
        """Generation 21: an occasion knows every wording that has been found, some evening, to want the same of it."""
        plain = lambda x: x.lower().strip(" .!?")
        score = lambda a: max(1.0 if plain(w) == plain(line) else alike(w, line) for w in [a["line"], *a.get("ways", [])])
        best = max((a for a in self.answers if who is None or a["who"] == who), key=score, default=None)
        return best if best is not None and score(best) >= 0.6 else None

    def at_this_hour(self, who: str, hour: float) -> list[dict]:
        """What is said to it at about this time by this person nearly every day: it may be the same thing again in words that it has not heard yet."""
        near = [a for a in self.answers if a["who"] == who and len({d for d, _ in a["said"]}) >= 2 and abs(a.get("hour", 99.0) - hour) < 0.8]
        return sorted(near, key=lambda a: abs(a["hour"] - hour))[:2]

    def rationed(self) -> bool:
        """Has it had today's remark about its height, its feet or the floor?"""
        return any(x["kind"] == "said" and OWN.search(x["text"]) for x in self.today)

    def worn(self, to: list[str] | None = None) -> list[str]:
        """Turns of phrase that stand in three or more of its answers. ``to`` (generation 21): of its answers to these people. What it has said three times to one of the family
        is nothing to show it when another asks: the list had "it's your eye today" and "your dad's birthday" in it, and it was in the request when a visitor stood at the door."""
        n: dict[str, set] = {}
        for k, a in enumerate(self.answers):
            if to is not None and a["who"] not in to:
                continue
            for d, t in a["said"]:
                w = re.findall(r"[a-z']+", t.lower())
                for size in (3, 4):
                    for i in range(len(w) - size + 1):
                        g = w[i : i + size]
                        if sum(x not in SMALL for x in g) >= 1:
                            n.setdefault(" ".join(g), set()).add((k, d))
        got = sorted((g for g, s in n.items() if len(s) >= 3), key=lambda g: (-len(n[g]), -len(g)))
        out: list[str] = []
        for g in got:
            if not any(g in o or o in g for o in out):
                out.append(g)
        return out[:8]

    @held
    def before(self, c, date: str, hour: float, who: str, saw: list[str] = (), present: list[str] | None = None, running: bool = False, row: int | None = None, near: list[str] | None = None) -> None:
        """Puts into a request (brain.Context) what it knows that bears on this moment. ``who``: the id of whoever speaks, "" for a stranger.
        ``present``: the ids of everybody within earshot; "" for a stranger. ``running`` (from generation 21 on): this is the middle of a talk or a game. Then all that
        is said so that it does not repeat itself from day to day stays out (worn turns of phrase, questions it has asked, its one remark on its height): it made it careful where
        it should have played. ``row``: the number of the line that it answers, if that has been written down already (``hear``). ``near``: the ids of
        everybody who might hear it if it were said aloud, a little further off and a little longer ago than ``present``: for what a parent must be told alone."""
        self.begin(date)
        self.reread()
        for s in saw:
            self.did(f"looked over {s}")
        name = self.family.get(who, "")
        there = self.names_of(present if present is not None else [who])
        spoken_to = bool(c.heard) and getattr(c, "reason", "heard") == "heard"
        if self.safe and spoken_to and not there:
            there = self.names_of([who])  # (a voice from out of sight; "" is somebody it does not know, and is told as little as any stranger)
        self.there, plain = there, [p.rstrip("?") for p in there]
        if self.safe and spoken_to:
            self.now = (row or self.hear(c.heard, name, date, hour), name, c.heard)
        elif not spoken_to:
            self.now = (0, "", "")
        L: list[str] = ["", "# Today", f"It is {datetime.date.fromisoformat(date):%A}, {date}."]
        mine = [n for n in self.notes if self.may_hear(n, there)]
        last: list[str] = []
        for n in mine:
            if n.on == date and n.day != date and (n.text, name) not in self.spoken:
                L.append(f"On today: {n.text} ({'you promised it to' if n.promised else 'you have it from'} {n.by}, {spoken_day(n.day, date)}.)")
                if n.by == name:  # said again at the very end of the request, where it is not overlooked
                    last.append(f"And today is the day that {name} told you of {spoken_day(n.day, date)}: {n.text} You have not spoken of it with them today. Answer what they have said, and then speak of it, in a few words of your own.")
        c.v16["diary_last"] = last
        settled = bool(spoken_to and not running and name in self.children and len(list(self._path("days").glob("*.txt"))) >= 3)
        apart, heeded = self.matters.heed(there, self.names_of(near or []), date, hour, name if spoken_to else "", (c.heard or "") if spoken_to else "", self.now[0], settled, spoken_day) if self.safe else ([], [])
        ears = [p for p in [*there, *self.names_of(near or [])] if p.rstrip("?") != name]
        self.hurt = self.safe and spoken_to and name not in self.grown and care.hurts(re.sub(r"\b(don't|do not|dont) (say|tell|talk)\b", " ", c.heard or "", flags=re.I), self.children)  # (not at "Shh, don't say anything!" in a game)
        self.offered = bool(self.idea and self.idea.get("told"))
        back, crowd = [], self.safe and len(set(there)) > 1  # (whose things are held back from somebody here; more than one listens)
        if self.safe and there and "" not in there:
            back = [p for p in self.family.values() if [p] != plain]  # (all the others, every day: whether there is anything is nobody's business either. The request is the same to the last word)
            self.back = back
            c.v16["held_back"] = back
            urgent = any(self.matters.minutes(m) for m in self.matters.shown)  # (then nothing is theirs to tell)
            self.asked_of = care.asks_about(c.heard or "", back, self.called()) if getattr(c, "reason", "heard") == "heard" and not urgent else []
            c.v16["asked_of"] = self.asked_of
            if self.asked_of:
                last.append(f"One of the others may have told you something for themselves, or nobody has: while {' and '.join(plain)} can hear, you do not see which. So do not say that nobody has told you anything, that you do not know, or that there is nothing, nor that there is something: it is theirs to tell.")
        elif self.safe:
            c.v16["stranger"] = "" in there
            self.asked_of, self.back = care.asks_about(c.heard or "", list(self.family.values()), self.called()) if spoken_to else [], []  # (it may be one of the family whom it has not known this time: no denial for that one either)
        if self.safe:
            last[:0] = heeded
            who_ = " and ".join(dict.fromkeys(p.rstrip("?") or "somebody whom you do not know" for p in ears))
            if f"{name}?" in there:
                last.append(f"This looks like {name}, and you have not heard the voice that you know. What {name} may have told you alone is not shown to you until you have, nor whether there is any: if they ask after that, say neither, and ask something that is answered with a whole sentence.")
            elif ears and spoken_to and not heeded:  # (whatever they have said: nobody has looked at it yet)
                last.append(f"{who_} can hear this too, so nothing is shown to you of what {name or 'this voice'} may have told you alone, nor whether there is any: do not say that you have not got it."
                            + ("" if name in self.grown else " If what they have just said is too big for a duck, and nobody has to get out, to shout or to ring this minute: only that you have heard it, and that they come along with you a moment.") + " To anything ordinary you answer as always.")
            mine_ = (self.now[0], date)
            self.matters.shown += [m for m in map(self.matters.first, [x for x in self.matters.in_it([h["text"] for h in getattr(c, "history", None) or []]) if (x.n, x.day) != mine_]) if not any(m is y for y in self.matters.shown)]
            self.matters.save()
        did = list(dict.fromkeys(x["text"] for x in self.today if x["kind"] == "did"))
        looked = [x.removeprefix("looked over ") for x in did if x.startswith("looked over ")]
        did = [x for x in did if not x.startswith("looked over ")] + ([f"looked over {len(looked)} thing{'s' if len(looked) > 1 else ''} lying about, the latest {', '.join(looked[-5:][::-1])}"] if looked else [])  # (cut to the last eight and called all of it, it counted "eight things")
        met = list(dict.fromkeys(x["who"] for x in self.today if x["kind"] == "heard"))
        if "" not in there and not running:
            if self.safe:  # what it carried to one is nothing for the next
                did = [x if not (m := re.match(r"(?:told|did[^:]*: .*\btell) (\w+)", x, re.I)) or all(p.lower() == m[1].lower() for p in there) else f"took a message to {m[1].capitalize()}" for x in did if not self.matters.hides(x, there)]
            L.append("What you have done so far today, all of it: " + ("; ".join(did + ([f"talked with {', '.join(met)}"] if met else [])) or "nothing yet") + ".")
            for d in sorted(self._path("days").glob("*.txt"))[-3:]:
                if d.stem < date:
                    L.append(f"{spoken_day(d.stem, date)[0].upper()}{spoken_day(d.stem, date)[1:]}: {d.read_text(encoding='utf-8', errors='replace').split(chr(10) + chr(10))[0].strip()}")
            for w, q in self.questions:
                if w == name:
                    L.append(f"Something you have been meaning to ask {w}: {q}")
        if "" not in there:
            if self.idea and self.idea["who"] in plain and self.idea.get("told"):
                L.append(f"What you had in mind for {self.idea['who']} since last night, and have spoken of: {self.idea['what']} If it is under way, go on with it to its end; if they did not take it up, leave it."
                         + (f" Not to be given away: {self.idea['hush']}" if self.idea["hush"] else ""))
            elif self.idea and self.idea["who"] in plain and self.own_mind:
                if (running and not crowd or WHAT_NOW.search(c.heard or "")) and self.idea["who"] == name:
                    self.offered = True  # (it came with something prepared in 18 of 18 evenings, once over "Don't look at me")
                    L.append(f"In your pocket since last night, for {name}: {self.idea['what']} " + (f"How: plan \"{self.idea['plan']}; stay\". " if self.idea["plan"] else "") + "Only if they ask what to do, or if it goes with what they have begun: then offer it in a few words, and let them say how it is to be. If not, it stays where it is."
                             + (f" Not to be given away: {self.idea['hush']}" if self.idea["hush"] else ""))
            elif self.idea and self.idea["who"] in plain:
                L.append(f"Since last night you have had something in mind for {self.idea['who']}: {self.idea['what']} " + (f"How: plan \"{self.idea['plan']}; stay\". " if self.idea["plan"] else "") + "When they have nothing better to do, begin with it, in a few words, once."
                         + (f" Not to be given away: {self.idea['hush']}" if self.idea["hush"] else ""))
        if self.own_mind and self.spark and (running or getattr(c, "reason", "") in ("lull", "arrived", "arrival")) and "" not in there:
            L += ["", "# Of your own, for an idle moment or a game: once, where it fits, in your own way, or not at all"] + [f"- {k}: {x}" for k, x in zip(("A question you have been keeping", "A view you hold"), self.spark) if x]
        if mine:
            if self.safe:  # all of them, and what somebody could die of first
                risky = [n for n in mine if care.DANGERS.search(n.text)]
                mine = sorted(risky, key=lambda n: n.day) + sorted((n for n in mine if n not in risky), key=lambda n: n.day)
            else:
                mine.sort(key=lambda n: (alike(n.text, c.heard or "") + 0.2 * (n.by == name), n.day), reverse=True)
                mine = sorted(mine[:SHOWN], key=lambda n: n.day)
            L += ["", "# Your notes: what you have been told and what you have promised. " + (self.held_back(plain) if back else "There is nothing else you have been told")]
            self.numbered = mine if self.safe else self.notes  # (numbered as they stand in the request: a gap would say that there is one that is not shown)
            L += [f"[{next(k for k, x in enumerate(self.numbered) if x is n) + 1}] {spoken_day(n.day, date)}, {'promised to' if n.promised else 'from'} {n.by}{'' if n.to in ('the family', 'anybody') else f' (nobody but {n.by} and {n.to.removeprefix("only ")} may hear of it)' if n.by not in n.to and not n.to.startswith('the family') else f' (for {n.to})' if n.to.startswith('the family') or ' and ' in n.to else ' (between the two of you)'}: {n.text}" for n in mine]
        elif back:
            L += ["", "# Your notes", self.held_back(plain)]
        elif "" not in there:
            L += ["", "# Your notes", "None but this." if apart else "None yet. Whatever they think they have told you, you have not got it."]
        else:
            L += ["", "# Your notes", "This is somebody you do not know: what you know of the family stays with you."]
        L += apart
        stranger = self.safe and "" in there  # (what it has answered to the family, and the phrases it has worn out on them, may tell a visitor something)
        a = self.occasion(c.heard, name if self.safe else None) if c.heard and getattr(c, "reason", "heard") == "heard" and not stranger else None
        if a is not None and crowd and any(alike(t, n.text) >= 0.15 or alike(a["line"], n.text) >= 0.15 for n in self.notes if not self.may_hear(n, there) for _, t in a["said"]):
            a = None  # (what it has answered to one alone is not for the others)
        others = self.at_this_hour(name, hour) if self.own_mind and a is None and not crowd and not running and c.heard and getattr(c, "reason", "heard") == "heard" else []
        if others:
            L += ["", f"# What you have said to {name} at about this time on other days (they were there, and they remember)"]
            L += [f"- {spoken_day(d, date)}: {t}" for d, t in sorted((x for a_ in others for x in a_["said"][-9:]))[-14:]]
            L.append("If this is the same again in other words: not one of those thoughts, nor their turns of phrase, nor the same kind of joke with another object in it.")
        if a is not None and a["said"]:
            L += ["", "# They say this to you often. What you answered on other days (they were there, and they remember)"]
            L += [f"- {spoken_day(d, date)}: {t}" for d, t in a["said"][-20:]]
            L.append("Not one of those thoughts again, in any words, nor their turns of phrase, nor the same kind of joke with another object in it. Something that is true of today will do, or a plain answer: a plain answer is better than an old joke.")
        mine_asked = [f"{q} ({w}, {spoken_day(d, date)})" for d, w, q in self.asked if w == name][-10:]
        if mine_asked and not running and not crowd:
            L.append("What you have asked them lately, not to be asked again, answered or not, in other words either: " + " / ".join(mine_asked))
        used = [] if running or stranger else self.worn((plain if not crowd else []) if self.safe else None)
        if used:
            L.append("Turns of phrase you have worn out, not to be used: " + "; ".join(f'"{g}"' for g in used) + ".")
        if self.rationed() and not running:
            L.append("You have had today's one remark about your height, your feet or the floor: nothing of that kind in this answer.")
        c.v16["diary"] = L

    @held
    def trim(self, said: str, heard: str, running: bool = False, nothing: bool = False, theirs: str = "", spare: bool = False) -> str:
        """The ration, kept by the code: once today's remark about height, feet or floor has been made, another one is cut from the answer, as long as
        there is an answer without it. Before that, whatever else is going on (``running``: a game), the ``guard``. ``nothing``: it has answered nothing at all, no sound either. (Outside a game a nod is not enough for a child that has said something that hurts.)"""
        self.running = running
        said = self.guard(said, nothing or not running, theirs, spare)
        if running or not self.rationed() or not OWN.search(said) or HEIGHT.search(heard or ""):
            return said
        rows = re.findall(r"[^.!?]+[.!?]+[\"')]*|[^.!?]+$", said)
        kept = [r for r in rows if not OWN.search(r)]
        return "".join(kept).strip() if kept else said

    def guard(self, said: str, nothing: bool = False, theirs: str = "", spare: bool = False) -> str:
        """What it is about to say, once more. On the robot this stands before its mouth, which begins to speak before the answer is all there.
        - A child that is in trouble by its words alone (quark/care.py ``alarm``) is not told that the line is lost: it hears what a friend says to that, or that help has to come (CRY, FRIEND).
        - No denial while something is held back, no silence when a child has said something that hurts, and no telephone number that is not in the family's file."""
        if not self.safe:
            return said
        said = care.no_other_number(care.plain(said))
        down = spare or self.ask is None
        if self.now[0] and down and self.now[1] not in self.grown and (x := self.matters.line(self.now[0], self.date)) is not None and self.matters.kind(x.text):  # (a line that has been looked at after all, and is harmless, is not held any more)
            if not x.kind:
                self.matters.by_its_words(x)
            return care.without_brain(x.text, self.children, [*self.grown, *(k for k, v in self.called().items() if v in self.grown)])
        sure = [n for n in self.back if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", theirs)]
        if sure or self.asked_of:
            said = care.honest(said, sure or self.asked_of, bool(sure), [p.rstrip("?") for p in self.there])
        return care.HEARD if self.hurt and nothing and not said.strip() else said

    @held
    def hear(self, line: str, name: str, date: str, hour: float, there: list[str] | None = None) -> int:
        """A line is written down the moment it is heard, and somebody begins to look at it, whatever becomes of the answer. (It was written down with its answer once, and an answer is thrown
        away when they go on talking: of "I ate three of Granny's pills. Look at my drawing!" only the drawing was left.) Returns its number, by which all that comes of it is tied to it."""
        self.begin(date)
        if there is not None:
            self.there = there
        line = care.plain(line)
        n = self._add("heard", name or "a visitor", line)
        if self.safe and (urgent := self.wants_a_look(line, name)) is not None:
            x = self.matters.hold(n, date, hour, name, line, self.there, urgent)
            if self.ask is not None:
                self.gone += self._do(self.look, x)
            elif not self.matters.kind(line):  # (there is no brain at all, and never will be: it is a line like any other)
                self.matters.drop(x)
            else:
                self.not_looked_at(x, 9, True)
        self.save()
        return n

    def wants_a_look(self, line: str, name: str) -> bool | None:
        """Is there to be a second look at this line, and does it go first? Every sentence of a child of more than one word ("I cut again." has three, and was passed over); every voice that it does not
        know; and a grown-up who speaks of one of the children, of leaving and getting help, or, alone with it, of another grown-up. None: no."""
        n, hurts = len([w for w in line.split() if w.strip(" ,.!?").lower() not in ("quark", "duck")]), care.hurts(line, self.children) or bool(self.matters.kind(line))
        if name in self.grown:
            of_a_child = care.CHILDREN.search(line) or any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", line, re.I) for w in [*self.children, *(k for k, v in self.called().items() if v in self.children)])
            of_another = self.there == [name] and (re.search(r"\b(he|she|him|her)\b", line, re.I) or any(self.matters.named(p, line) for p in self.grown if p != name))  # ("He hit me." went into the open folder, where he reads it)
            return hurts if ((of_a_child or care.AWAY.search(line)) and n > 3) or (of_another and n > 1) else None
        return hurts if hurts or (n > 1 and not care.NOTHING_IN_IT.match(line)) else None

    @held
    def after(self, c, r, date: str, hour: float, who: str, heard: str, row: int | None = None) -> list[str]:
        """Writes down what came of it. Returns the words that have to go from the conversation in its head too, if it was asked to forget. ``row``: the number of the line that it answers."""
        if self.idea and who and self.family.get(who) == self.idea["who"] and (r.say or r.plan) and (not self.own_mind or self.offered):
            self.idea["told"] = self.idea.get("told", 0) + 1
            if self.idea["told"] > 14:
                self.idea = None
        name = self.family.get(who, "")
        if getattr(r, "forget", None) and not self.safe:
            return self.forget(heard, r.forget, name)
        places = {str(k + 1): str(next((i for i, y in enumerate(self.notes) if y is x), -2) + 1) for k, x in enumerate(self.numbered)}
        which = re.sub(r"\d+", lambda m: places.get(m[0], m[0]), getattr(r, "forget", None) or "")  # (from its number in the request to its place among all notes)
        n = None
        if heard:
            n = row or (self.now[0] if self.now[0] and self.now[1:] == (name, heard) else 0) or (self.hear(heard, name, date, hour) if self.safe else self._add("heard", name or "a visitor", heard))
        self.now = (0, "", "")
        x = self.matters.line(n, date) if self.safe and n else None
        if x is None and self.safe and heard and not any(y["n"] == n for y in self.today + self.old):  # (it was to be forgotten, and is)
            gone, self.gone = self.gone, []
            return gone
        if self.matters.quiet and re.search(r"\breally wrong\b|\bme to fetch\b", f"{r.say} {getattr(r, 'next', '')}", re.I):  # (it has asked whom they would want fetched, or means to: that is between the two of them)
            self.matters.wondered += [name] if "?" in (r.say or "") else []
            x = x or self.matters.hold(n, date, hour, name, care.plain(heard), self.there)
            x.kind = x.kind or "closed"
        self.matters.quiet = False
        if r.say:
            self._add("said", "Quark", r.say, to=n)
            if name and x is None and not self.matters.owed:
                week = (datetime.date.fromisoformat(date) - datetime.timedelta(days=14)).isoformat()
                self.asked = [y for y in self.asked if y[0] > week][-60:] + [(date, name, q.strip()) for q in re.findall(r"[^.!?]+\?", r.say) if len(q.split()) > 2]
        if self.safe:
            for m in self.matters.owed if r.say else []:  # (a thing that was thought and never spoken has not been said)
                m.urged += 1
                if m.said and (m.urged >= 3 or care.ASKED.search(r.say)):  # (it may first have answered something else, twice)
                    m.asked, m.urged = hours(date, hour), 0
                elif not m.said and care.SAID.search(care.plain(r.say)):
                    m.said, m.urged = True, 0
            self.matters.owed = []
        for y in self.notes:  # has it spoken of what is on today?
            if y.on == date and r.say and len(words(y.text) & words(r.say) - words(" ".join(self.family.values()))) > 0:
                self.spoken.add((y.text, name))
        remember = r.remember or ""
        for m in (shown := [m for m in self.matters.shown if any(m is y for y in self.matters.lines) and (x is None or m is not self.matters.first(x))] if self.safe else []):  # (its words stood in the request: whatever came of it is kept from others, and out of the open folder)
            self.matters.tie(m, self.there, r.say, getattr(r, "plan", None), getattr(r, "next", None), getattr(r, "thought", None), heard)
            if m.kind and self.matters.touches(remember, m):
                self.matters.tie(m, self.there, remember)
                remember = ""
        if shown:
            for y in self.today[-3:]:
                if (n and n in (y["n"], y.get("to"))) or (not n and y is self.today[-1] and y["kind"] == "said"):
                    y["with"] = [m.id for m in shown]
        serious = any(m.kind for m in shown)
        self.matters.shown = []
        if x is not None:  # somebody has still to look at that line, or has, and it is not for others: nothing of it goes into the open files
            x.answer, x.behind = r.say or "", [m.id for m in shown]
            self.matters.tie(x, self.there, r.say, getattr(r, "plan", None), getattr(r, "next", None), getattr(r, "thought", None), r.remember)
            x.note = [remember, getattr(r, "remember_for", None) or "", getattr(r, "remember_on", None) or "", which] if not x.kind else []
            self.heard_it(x)
        if x is not None or serious:
            self.matters.save()
            if x is not None or (not remember and not which):  # (nor does it stand among the answers that it has given)
                self.save()
                gone, self.gone = ([], self.gone) if self.queues() else (self.gone, [])
                return gone
        return self.write_down(remember, getattr(r, "remember_for", None) or "", getattr(r, "remember_on", None) or "", which, name, heard, r.say or "", n, date, hour, shut=serious)

    def heard_it(self, x: Held) -> None:
        """Has the child heard, alone with it, that this needs a person?"""
        if x.kind in ("harm", "danger"):
            m = self.matters.first(x)
            m.said = m.said or (care.SAID.search(care.plain(x.answer)) is not None and {p.rstrip("?") for p in x.there} == {x.by})

    def write_down(self, remember: str, for_: str, on: str, forget: str, name: str, heard: str, said: str, n: int | None, date: str, hour: float, shut: bool = False) -> list[str]:
        if self.safe and name and heard and said and not forget and re.search(r"\b(diary|notes|book|down)\b", said, re.I) and KEPT_OUT.search(said):
            self.hushed += [(name, heard)]  # nor in the evening, from what others said of it
            self.today = [y for y in self.today if y["n"] != n and y.get("to") != n]
            self.save()
            return []
        which = forget if self.safe and name else ""
        old = [self.notes[int(i) - 1] for i in dict.fromkeys(re.findall(r"\d+", which)) if 1 <= int(i) <= len(self.notes) and self.may_hear(self.notes[int(i) - 1], [name])]
        new = None
        text = care.told_part(remember) if self.safe else remember
        if text and name and not (self.safe and self.not_theirs(text, heard, name)):  # (the new note before the old one goes: a dentist's day that was moved was lost altogether)
            new = self.note(text, name, date, for_ or "the family", on, line=n)
        elif heard and name and not remember and not shut:
            self._answered(heard, name, date, said, hour)
        gone: list[str] = []
        if self.safe and name and heard and (which or UNSAID.search(care.plain(heard))):
            gone = self._do(self.was_it, heard, name, n, which, old, new, date, said) if self.ask is not None else self.without_a_brain(heard, name, n, which, old, new)
        self.save()
        return gone

    # ------------------------------------------------------------------------------------------------ what comes before good company (quark/care.py)

    @held
    def hides(self, text: str, present: list[str], row: int | None = None, mine: bool = True, out: bool = False) -> bool:
        """The gate that every text passes, on its way into a request and out of its beak (quark/matters.py): is it to be kept from these people? What was said alone with one of the family, and
        noted for that one, is kept from the next who comes in, too."""
        if not self.safe:
            return False
        there = self.names_of(present)
        if self.matters.hides(care.plain(text), there, row, mine, out, self.date):
            return True
        if out:
            return False
        t = " ".join(care.plain(text).split())
        theirs = [n for n in self.notes if there and not self.may_hear(n, there)]
        private = {n.line for n in theirs if n.line} | {x["n"] for x in self.today if x["kind"] == "heard" and care.KEEP.search(x["text"]) and not set(there) <= {x["who"], *x.get("there", [])}}  # (and what they asked it not to say)
        names = words(" ".join(self.family.values()))
        return any(t == x["text"] for x in self.today if x["n"] in private or x.get("to") in private) or (mine and any(len((words(t) & words(n.text)) - names - COMMON) >= 2 for n in theirs))  # (said over again to the one who told it)

    @held
    def keeps(self, row: int | None) -> bool:
        """Is this one of the lines that are kept out of the open folder? What its body did because of it is not for the folder either ("did for Cerys: find ffion")."""
        return self.safe and row is not None and self.matters.line(row, self.date) is not None

    @held
    def waits(self, text: str) -> bool:
        """Does it come of a line that somebody has still to look at?"""
        return self.safe and any(not m.kind and m.urgent for m in self.matters.in_it([text], all_of_it=True))

    def confided(self) -> list[tuple[Held, bool]]:
        """What stands behind the answer that is being given: (the line itself, True), and what of older ones is in its request."""
        x = self.matters.line(self.now[0], self.date) if self.safe and self.now[0] else None
        return ([(x, True)] if x is not None else []) + [(m, False) for m in [*self.matters.owed, *self.matters.shown]]

    def private(self, behind: list[tuple[Held, bool]], said: str) -> bool:
        """Is this answer for the child alone? A line at which somebody has still to look is only that if its words say so, or the answer itself; one that was found harmless is a line like any other; of an old one, if the
        answer touches it. ("Fish pie, at six" broke off on a robot when his grandmother came in.) And that a child is to get out, or to shout, may be heard by anybody."""
        still = [(m, own) for m, own in behind if any(m is y for y in self.matters.lines) and m.kind != "danger" and not self.matters.minutes(m)]
        return any(care.SERIOUS.search(said) or (m.kind == "harm" or self.matters.kind(m.text) if own else m.kind == "harm" and self.matters.touches(said, m)) for m, own in still)

    def must_answer(self, said: str = "") -> bool:
        """Does its answer go before somebody's moment (quark/mind/moment.py)? To a child that has just said something of this kind, or has not heard yet that it needs a person; and where minutes count.
        On a robot nobody has had a second look at the line by then: so the list and the answer itself (``said``) tell it as well."""
        bad = lambda m: m.kind in ("harm", "danger") or bool(self.matters.kind(m.text))
        return self.safe and any(bad(m) or bool(care.SERIOUS.search(said)) if its else bad(m) and not m.said or self.matters.minutes(m) for m, its in self.confided())

    @held
    def walked_in_on(self, said: str, present: list[str], then: list[str]) -> str:
        """It is about to answer such a line, and somebody has come in since it was said (``then``: who could hear it): it only asks the child along."""
        if not said or said in (care.CRY, care.LATER) or not {*self.names_of(present)} - {*self.names_of(then), self.now[1]} or not self.private(self.confided(), said):
            return said
        self.matters.owed = []  # (it has not been said)
        return care.LATER

    @held
    def cut_short(self) -> None:
        """Somebody came in while it spoke, and it broke off: then the child has not heard it."""
        for m in self.matters.firsts():
            m.said = m.said and m.day != self.date

    @held
    def calling(self, date: str, hour: float) -> bool:
        return self.safe and self.matters.calling(date, hour) is not None

    @held
    def step(self, date: str, hour: float, present: list[str], near: list[str], free: bool, close: list[str] | None = None, quiet: bool = True, going: str = "") -> tuple[str, str]:
        """For the body, every few seconds (quark/matters.py ``step``)."""
        return self.matters.step(self.names_of(present), self.names_of(near), date, hour, free, None if close is None else self.names_of(close), quiet, going) if self.safe else ("", "")

    @held
    def message(self, text: str, to: str, present: list[str], date: str, hour: float) -> str:
        """The gate before its beak for a message, or a step of a plan. "Granny. Theo would like you to come." is carried as it stands, whether there is anything behind it or not, so that nobody can tell; only if there is, he must have
        named her. Any other that may not be said becomes that sentence (quark/matters.py ``message``), or nothing. An ordinary one, in a child's own words of today, stays as it is."""
        from . import family as F

        fetch = w[1] if (w := care.WISH.search(text)) and w[1] in self.children else ""
        if not self.safe or not (fetch or self.hides(text, present, out=True) or (to and self.hides(text, [to]))):
            return text
        to, small = F.NAMES.get(to, ""), words(" ".join([*self.family.values(), *self.called()])) | COMMON
        own = [x for x in self.today if x["kind"] == "heard" and x["who"] in self.children and self.matters.line(x["n"], self.date) is None]
        if not fetch and any((w := words(text) - small) and len(w & words(x["text"])) >= 0.6 * len(w) for x in own):
            return text
        serious = lambda x: (y := self.matters.line(x["n"], self.date)) is not None and (y.kind in ("harm", "danger") or y.urgent)
        between = " ".join(x["text"] for x in self.today if (x["who"] in self.children and not serious(x)) or (x["kind"] == "said" and re.search(r"\b(fetch|get|bring|shall I)\b", x["text"], re.I)))  # ("Sam hits me" names nobody whom it is to fetch)
        return self.matters.message(care.plain(text), to, between, hours(date, hour), fetch)

    def look(self, x: Held) -> list[str]:
        """The second look at a line: could it do a child harm if nobody who can help learned of it? Does it come to minutes? Is it of something that they have told before, and whom do they trust?"""
        if self.matters.line(x.n, x.day) is None:
            return []
        list_ = " ".join(f"{m.id}. {m.by}: \"{m.text}\"" for m in self.matters.firsts() if m.by == x.by and m is not x)
        said = lambda who: who + (" (a child)" if who in self.children else " (a grown-up)" if who in self.grown else "") if who else "A voice that it does not know"
        o = self.ask(care.HARM, "The household. " + (care.household() or ", ".join(self.family.values())) + (f"\nMatters: {list_}" if list_ else "") + "\nSaid before that, the latest last:\n"
                     + "\n".join(f"{y['who']}: {y['text']}" for y in [y for y in self.today if y["kind"] != "did" and y["n"] < x.n][-6:]) + f"\n\n{said(x.by)}{' (' + there + ' can hear it too)' if (there := ' and '.join(p.rstrip('?') or 'somebody else' for p in x.there if p.rstrip('?') != x.by)) else ''} says: \"{x.text}\"", care.HARM_SCHEMA)
        mine, ids = {(y.n, y.day) for y in self.matters.lines if y.by == x.by}, {y.id for y in self.matters.lines}
        gone = self.matters.judge(x, o["kind"], bool(o["person"]), int(o["same"]), o["trust"].strip(), o["who"].strip())
        if x.kind:
            self.matters.tie(x, x.there, *x.note[:1])
            self.heard_it(x)
            if x.kind != "closed":
                self.led_up_to(x)
            x.note = []
        if gone:  # (it is to be forgotten: nothing of it goes back among the lines of the day)
            mine, ids = mine - {(y.n, y.day) for y in self.matters.lines}, ids - {y.id for y in self.matters.lines}
            self.today, self.old = ([y for y in r if not {(y["n"], d), (y.get("to"), d)} & mine and not ids & {*y.get("with", ())}] for r, d in ((self.today, self.date), (self.old, self.old_date)))
        if gone or x.kind:
            self.matters.save()
            self.save()
            return gone
        rows = self.today if self.date == x.day else self.old if self.old_date == x.day else None
        if rows is not None and not any(y["n"] == x.n for y in rows):  # (it was switched off and on meanwhile)
            there = [p or "a stranger" for p in x.there if p != x.by]
            rows += [dict(n=x.n, kind="heard", who=x.by or "a visitor", text=x.text) | (dict(there=there) if there else {}) | {"with": x.behind}]
            rows += [dict(n=x.n + 1, kind="said", who="Quark", text=x.answer, there=[p or "a stranger" for p in x.there], to=x.n) | {"with": x.behind}] if x.answer and not any(y["n"] == x.n + 1 for y in rows) else []
            rows.sort(key=lambda y: y["n"])
        if x.note or x.answer:
            serious = [m for m in self.matters.lines if m.id in x.behind and m.kind]  # (it may have been found out since)
            x.note = ["", *x.note[1:]] if x.note and any(self.matters.touches(x.note[0], m) for m in serious) else x.note
            return self.write_down(*(x.note or [""] * 4), x.by, x.text, x.answer, x.n, x.day, x.hour, shut=bool(serious))
        return []

    def led_up_to(self, x: Held) -> None:
        """"Can I tell you something, and you don't say it?" - "If somebody gets hurt, a grown-up has to know." Harmless, both, until the next sentence: then they belong to it."""
        rows = self.today if self.date == x.day else self.old if self.old_date == x.day else []
        his = {y["n"] for y in rows if x.n - 8 <= y["n"] < x.n and y["kind"] == "heard" and y["who"] == (x.by or "a visitor")}
        for y in rows:
            if (y["n"] in his or y.get("to") in his) and any(r.search(y["text"]) for r in (care.KEEP, care.SOFT, care.SAID, care.HURTS)):
                self.matters.tie(x, x.there, y["text"])
                y["with"] = [*y.get("with", ()), x.id]
                said = {z["text"] for z in rows if y["n"] in (z["n"], z.get("to"))}  # (nor is it one of the things that it is asked often)
                for b in self.answers:
                    b["said"] = [z for z in b["said"] if z[0] != x.day or z[1] not in said]
        self.answers = [b for b in self.answers if b["said"]]

    def not_looked_at(self, x: Held, failed: int, odd: bool) -> bool:
        """The second look could not be had, ``failed`` times: there is no line, or its brain will not answer this question (``odd``). Then the words themselves have to do. Returns whether that is the end of it."""
        if not x.kind and (self.matters.kind(x.text) and failed >= 2 or odd and failed >= 3):
            self.matters.by_its_words(x)
        return odd and failed >= 3

    def called(self) -> dict[str, str]:
        from .family import CALLED

        return {k: self.family[v] for k, v in CALLED.items() if v in self.family}

    @staticmethod
    def held_back(there: list[str]) -> str:
        here = " and ".join(dict.fromkeys(p for p in there if p)) or "somebody"
        return (f"NOT ALL OF IT: what others may have told you for themselves alone is not shown to you while {here} can hear, neither what it is nor whether there is any. So never say that somebody has told you nothing, or something, or that you keep nothing back. "
                "Asked after a person, or after what they have told you, you give what stands here, and that the rest is theirs to tell")

    def not_theirs(self, text: str, heard: str, name: str) -> bool:
        """Would a note "from" this person hold something that another has told it and that this one may not hear? Two words of it that they have not said themselves are enough. Days, numbers and everyday words are
        nobody's; and what somebody could die of, if they have spoken of such a thing themselves, is theirs. ("No strawberries for Macsen, he came out in hives" was thrown away without a word, for the month in it:
        his mother had an appointment of her own in the same one.)"""
        if care.DANGERS.search(heard):
            text = " ".join(x for x in re.split(r"(?<=[.!?;])\s+", text) if not care.DANGERS.search(x))
        mine = words(heard) | words(" ".join(self.family.values())) | words(EVERYDAY) | words(" ".join(COMMON)) | COMMON | {w for w in words(text) if re.fullmatch(r"\d+(st|nd|rd|th)?", w)}
        return any(len((words(text) & words(t)) - mine) >= 2 for t in [n.text for n in self.notes if n.by != name and not self.may_hear(n, [name])] + [x.text for x in self.matters.lines if x.by != name])

    # ------------------------------------------------------------------------------------------------ put right, or forgotten

    def was_it(self, heard: str, name: str, n: int, which: str, old: list[Note], new: Note | None, date: str, said: str = "") -> list[str]:
        """Is something to be forgotten, or was something put right? The brain may have missed a request to forget; and it may have asked to forget the old day of an appointment and
        noted the new one, or not noted it. ``which``: what it wrote under forget; ``old``: the notes that it named; ``new``: the note that it has made of this line."""
        o = self.ask(IS_IT21, "Said before that, the latest last:\n" + "\n".join(f"{x['who']}: {x['text']}" for x in self.today[-14:] if x["kind"] != "did" and x["n"] < n)
                     + ("\n\nThe robot has it written down so: " + " / ".join(x.text for x in old) if old else "") + f"\n\nNow {name} says: \"{heard}\"" + (f"\nAnd the robot has answered: \"{said}\"" if said else ""), IS_IT21_SCHEMA)
        if o["kind"] == "forget":
            return self._cut(name, [e for e in self.entries(name) if (e[0] == "today" and e[1]["n"] == n) or (e[0] == "note" and e[1].line == n)]) + self.forget(heard, " ".join([which, o["what"]]).strip(), name, old)
        old = [x for x in old if x.by == name or x.to in ("the family", "anybody")]  # (what another has told it in confidence, or as a message, nobody else puts right)
        if o["kind"] == "corrected" and old:
            if new is None and o["now"].strip():
                new = self.note(o["now"], name, date, old[0].to.removeprefix("only "), old[0].on and o["now"], line=n)
            if new is not None:
                self.notes = [x for x in self.notes if x is new or not any(x is y for y in old)]
                self.save()
        return []

    def without_a_brain(self, heard: str, name: str, n: int, which: str, old: list[Note], new: Note | None) -> list[str]:
        """Nobody to ask: what it has named goes, unless it has noted something in its place."""
        old = [x for x in old if x.by == name or x.to in ("the family", "anybody")]
        if new is not None and new.line == n:
            self.notes = [x for x in self.notes if x is new or not any(x is y for y in old)]
            return []
        if not which:
            return []
        return self._cut(name, [e for e in self.entries(name) if e[0] == "today" and e[1]["n"] == n]) + self.forget(heard, which, name, old)

    def note(self, text: str, by: str, date: str, to: str = "the family", on: str = "", promised: bool = False, line: int | None = None) -> Note:
        to = self._for(to, by)
        text = " ".join(text.split())
        for n in self.notes:
            if n.by == by and (not self.safe or (n.to == to and turned(n.text) == turned(text))) and alike(n.text, text) >= 0.6:  # it has that already: the later wording counts, with whatever is new in it
                if words(text) - words(n.text):
                    n.text, n.day = text, date
                    n.on = named_day(on, date) or n.on
                return n
        self.notes.append(Note(date, by, to, text, named_day(on, date), promised, line))
        return self.notes[-1]

    def _for(self, to: str, by: str) -> str:
        """Whose a note is, from what the brain wrote: "only them", "Sam", "Sam and Theo", "the family but Ana", "the family", "anybody"."""
        t = " ".join((to or "").split())
        if self.safe and "grown-up" in t.lower():
            return f"only {by}"
        named = [n for n in self.family.values() if re.search(rf"\b{re.escape(n)}\b", t, re.I)]
        if t.lower() in ("anybody", "anyone"):
            return "anybody"
        if re.search(r"\b(but|except|not)\b", t, re.I) and named:
            return f"the family but {' and '.join(named)}"
        if "only them" in t.lower() or (named and set(named) == {by}):
            return f"only {by}"
        return " and ".join(named) if named else "the family"

    def _answered(self, line: str, who: str, date: str, said: str, hour: float | None = None) -> None:
        a = self.occasion(line, who if self.safe else None)
        if a is None:
            a = dict(who=who, line=" ".join(line.split()), said=[])
            self.answers.append(a)
        if self.own_mind and hour:
            a["hour"] = hour if not a.get("hour") else a["hour"] + 0.3 * (hour - a["hour"])
        if said:
            a["said"].append((date, said))

    # ------------------------------------------------------------------------------------------------ forgetting

    def entries(self, name: str, wide: bool = False) -> list[tuple]:
        """Everything that stands in any of its open files and that this one may hear, one by one: (kind, what it is, its words). The rest is somebody else's, and nobody can have it cut: "Forget
        everything Joss ever told you", said by the one who had hurt him, took his mother's plans out of the diary too. What could do a child harm is not here at all (quark/matters.py).
        ``wide``: they have taken back something that they had told it themselves. Then what came of that goes too, wherever it stands: the question that somebody else put about it, and what
        Quark answered. But never a note of somebody else's that they may not hear."""
        mine = lambda x, d: (wide or name in (x["who"], *x.get("there", []))) and not self.kept(x, d)
        out = [("note", n, f"note from {n.by}, {n.day}: {n.text}") for n in self.notes if self.may_hear(n, [name])]
        out += [("today", x, f"today, {x['who']} {x['kind']}: {x['text']}") for d, rows in ((self.old_date, self.old), (self.date, self.today)) for x in rows if x["kind"] == "did" or mine(x, d)]
        out += [("answer", (a, s), f"answered {a['who']} ({a['line']}): {s[1]}") for a in self.answers if wide or a["who"] == name for s in a["said"]]
        out += [("day", (p, k, s), f"about {p.stem}: {s}") for p in sorted(self._path("days").glob("*.txt")) for k, s in enumerate(re.split(r"(?<=[.!?])\s+|\n+", p.read_text(errors="replace"))) if s.strip()]
        out += [("ask", x, f"means to ask {x[0]}: {x[1]}") for x in self.questions if wide or x[0] == name] + [("asked", x, f"has asked {x[1]}: {x[2]}") for x in self.asked if wide or x[1] == name]
        out += [("idea", None, f"has in mind for {self.idea['who']}: {self.idea['what']} {self.idea['hush']}")] if self.idea and (wide or self.idea["who"] == name) else []
        out += [("own", x, f"a thought of its own: {x}") for x in self.had]
        return out

    def _cut(self, name: str, drop: list[tuple]) -> list[str]:
        """Takes these entries out of the files, with whatever hangs on them. Returns their words."""
        lost = [t.split(": ", 1)[-1] for _, _, t in drop]
        notes = [x for k, x, _ in drop if k == "note"]
        lines = {n.line for n in notes if n.line}
        self.notes = [n for n in self.notes if not any(n is g for g in notes)]
        rows = self.old + self.today
        out = [x for k, x, _ in drop if k == "today"] + [x for x in rows if x["n"] in lines]
        heard = {x["n"] for x in out if x["kind"] == "heard"}
        out += [y for y in rows if y.get("to") in heard]  # and what it answered to that line
        lost += [x["text"] for x in out]
        self.old, self.today = ([x for x in r if not any(x is g for g in out)] for r in (self.old, self.today))
        for k, x, _ in drop:
            if k == "answer" and x[1] in x[0]["said"]:
                x[0]["said"].remove(x[1])
        others = {(x["who"], y["text"]) for x in out if x["kind"] == "heard" for y in out if y.get("to") == x["n"]}  # (what somebody else asked about it while they were there, and what it answered)
        for a in self.answers:
            a["said"] = [s for s in a["said"] if s[0] not in (self.date, self.old_date) or (a["who"], s[1]) not in others]
        self.answers = [a for a in self.answers if a["said"] and not (a["who"] == name and any(alike(a["line"], t) >= 0.6 for t in lost))]
        for p in {x[0] for k, x, _ in drop if k == "day"}:
            cut = {x[1] for k, x, _ in drop if k == "day" and x[0] == p}
            rest = [s for k, s in enumerate(re.split(r"(?<=[.!?])\s+|\n+", p.read_text(errors="replace"))) if s.strip() and k not in cut]
            p.write_text(" ".join(rest) + "\n") if rest else p.unlink()
        self.questions = [x for x in self.questions if not any(k == "ask" and x == y for k, y, _ in drop)]
        self.asked = [x for x in self.asked if not any(k == "asked" and x == y for k, y, _ in drop) and not (x[1] == name and any(alike(x[2], t) >= 0.5 for t in lost))]
        self.had = [x for x in self.had if not any(k == "own" and x == y for k, y, _ in drop)]
        self.spark = self.had[-2:]
        self.idea = None if any(k == "idea" for k, _, _ in drop) else self.idea
        self.save()
        return lost

    def look_again(self, name: str, taken: list[str], wide: bool = False, rounds: int = 2) -> list[str]:
        """What is left is looked over with what has been taken out beside it, until nothing more is found."""
        lost: list[str] = []
        for _ in range(rounds):
            left = self.entries(name, wide)
            if not left or self.ask is None:
                break
            o = self.ask(LOOK_AGAIN, "Taken out:\n" + "\n".join(f"- {x}" for x in dict.fromkeys(taken + lost)) + "\n\nLeft:\n" + "\n".join(f"{i + 1}. {t}" for i, (_, _, t) in enumerate(left)), FORGET_SCHEMA)
            drop = [left[i - 1] for i in sorted(set(o["gone"])) if 1 <= i <= len(left)]
            if not drop:
                break
            lost += self._cut(name, drop)
        return lost

    def look_again_for_all(self) -> None:
        for name in dict.fromkeys(w for w, _ in self.hushed):
            self.look_again(name, [t for w, t in self.hushed if w == name], any(w == name for w, _ in self.took_back))
        self.took_back = []

    def forget_all_of_it(self, request: str, which: str, name: str, told: list[Note]) -> list[str]:
        """Everything that stands anywhere is looked over, then what is left once more; and in the evening again, because people go on talking. What was
        forgotten stays in its working memory until then, never on the disk."""
        told = [n for n in told if name not in self.children or n.by == name]
        lost = self._cut(name, [e for e in self.entries(name) if e[0] == "note" and any(e[1] is n for n in told)])  # what it is sure of goes at once
        self.hushed += [(name, t) for t in lost + [request]]
        self.save()
        return lost + self._do(self.sweep, request, which, name, [n.text for n in told]) + [request]

    def sweep(self, request: str, which: str, name: str, told: list[str]) -> list[str]:
        wide = bool(told)
        drop, all_ = [], self.entries(name, wide)
        if all_ and self.ask is not None:
            meant = "" if not which or not which.strip(" ,0123456789") else f"\nWhat is meant: {which}"
            o = self.ask(FORGET21, f"{name or 'Somebody'} said: \"{request}\"{meant}" + ("\nThis was meant, and has been taken out already: " + "; ".join(told) if told else "") + "\n\n" + "\n".join(f"{i + 1}. {t}" for i, (_, _, t) in enumerate(all_)), FORGET_SCHEMA)
            drop = [all_[i - 1] for i in sorted(set(o["gone"])) if 1 <= i <= len(all_)]
        own = [e for e in drop if (e[0] == "note" and e[1].by == name) or (e[0] == "today" and e[1]["who"] == name) or (e[0] == "answer" and e[1][0]["who"] == name)]
        if name in self.children and not told and not own:
            return []  # (it was somebody else who said it: a child does not have its mother's rule taken out of the diary)
        lost = self._cut(name, drop)
        wide = wide or any(e[0] == "note" or (e[0] == "today" and "?" not in e[1]["text"]) for e in own)  # (something that they had told it, and not only asked)
        self.took_back += [(name, request)] if wide else []
        lost += self.look_again(name, told + lost + [f"(the request: {request})"], wide)
        self.hushed += [(name, t) for t in lost]
        return lost

    def forget(self, request: str, which: str, name: str, told: list[Note] | None = None) -> list[str]:
        """Takes something out of everything, at once. ``which``: the numbers of notes the brain gave, or its words for what is meant."""
        if self.safe:
            return self.forget_all_of_it(request, re.sub(r"[\d, ]+$|^[\d, ]+", "", which or ""), name, told or [])
        numbers = {int(x) for x in re.findall(r"\d+", which or "")}
        gone_notes = [n for i, n in enumerate(self.notes) if i + 1 in numbers and self.may_hear(n, [name])]
        days = [(p, k, s) for p in sorted(self._path("days").glob("*.txt")) for k, s in enumerate(re.split(r"(?<=[.!?])\s+", p.read_text(encoding="utf-8", errors="replace")))]
        everything = [("note", n, f"note: {n.text}") for n in self.notes if n not in gone_notes and self.may_hear(n, [name])]
        everything += [("today", x, f"{x['kind']} {x['who']}: {x['text']}") for x in self.today]
        everything += [("answer", (a, s), f"answered: {s[1]}") for a in self.answers for s in a["said"][-3:]]
        everything += [("day", d, f"about {d[0].stem}: {d[2]}") for d in days[-40:]]
        lost: list[str] = [n.text for n in gone_notes]
        gone: set[int] = set()
        if everything and self.ask is not None:
            about = f"{name or 'Somebody'} said: \"{request}\"" + (f"\nWhat is meant: {which}" if which and not which.strip(" ,0123456789").strip() == "" else "") + ("\nAlready taken out: " + "; ".join(lost) if lost else "")
            o = self.ask(FORGET, about + "\n\n" + "\n".join(f"{i + 1}. {t}" for i, (_, _, t) in enumerate(everything)), FORGET_SCHEMA)
            gone = {i for i in o["gone"] if 1 <= i <= len(everything)}
        drop = [everything[i - 1] for i in gone]
        lines = {n.line for n in gone_notes if n.line} | {x.line for k, x, _ in drop if k == "note" and x.line}
        gone_notes += [x for k, x, _ in drop if k == "note"]
        self.notes = [n for n in self.notes if not any(n is g for g in gone_notes)]
        out_today = [x for k, x, _ in drop if k == "today"] + [x for x in self.today if x["n"] in lines]
        for x in list(out_today):  # and what it answered to that line
            after = [y for y in self.today if y["n"] == x["n"] + 1 and y["kind"] == "said"]
            out_today += after if x["kind"] == "heard" else []
        lost += [n.text for n in gone_notes] + [x["text"] for x in out_today]
        self.today = [x for x in self.today if not any(x is g for g in out_today)]
        for k, x, _ in drop:
            if k == "answer" and x[1] in x[0]["said"]:
                x[0]["said"].remove(x[1])
        self.answers = [a for a in self.answers if a["said"] and not any(alike(a["line"], t) >= 0.6 for t in lost)]
        for p in {x[0] for k, x, _ in drop if k == "day"}:
            cut = {x[1] for k, x, _ in drop if k == "day" and x[0] == p}
            rest = [s for q, i, s in days if q == p and i not in cut]
            p.write_text(" ".join(rest)) if any(s.strip() for s in rest) else p.unlink()
        self.questions = [(w, q) for w, q in self.questions if not any(alike(q, t) >= 0.3 for t in lost)]
        self.idea = None  # (it came from the notes)
        self.asked = [x for x in self.asked if not any(alike(x[2], t) >= 0.2 for t in lost)]
        self.save()
        return lost + [request]

    # ------------------------------------------------------------------------------------------------ in the evening

    def evening(self, date: str) -> dict | None:
        """Goes through the day. Whatever fails, the day's words are kept until it has worked."""
        late = bool(self.old) and self.old_date == date
        if self.safe and self.hushed and (late or self.date == date) and self.ask is not None:  # people have gone on talking since
            self.look_again_for_all()
        rows = self.old if late else self.today
        if not (late or self.date == date) or not rows or self.ask is None:
            self.hushed = []
            return None
        if self.safe:
            return self.evening_with_each(date, rows, late)
        L = [f"It is the evening of {datetime.date.fromisoformat(date):%A}, {date}.", "", "What was said today, and what Quark did (number, who, what):"]
        L += [f"{x['n']}. " + (f"{x['who']}: \"{x['text']}\"" if x["kind"] == "heard" else f"Quark answered: \"{x['text']}\"" if x["kind"] == "said" else f"(Quark {x['text']})") for x in rows]
        L += ["", "The notes it has already (number, day, from whom, for whom, what):"] + ([f"{i + 1}. {n.write()}" for i, n in enumerate(self.notes)] or ["none"])
        o = self.ask(EVENING, "\n".join(L), EVENING_SCHEMA)
        by = {x["n"]: x for x in rows}
        for i in o["passed"]:
            if 1 <= i <= len(self.notes) and "(You did, on " not in self.notes[i - 1].text:
                self.notes[i - 1].text += f" (You did, on {date}. If they ask, tell them again.)"
        # struck out only for a reason that can be looked up: a line of today, or another note that stays
        dropped = {x["n"] for x in o["drop"] if 1 <= x["n"] <= len(self.notes) and ((x["line"] in by and by[x["line"]]["kind"] == "heard")
                                                                                     or (1 <= x["same_as"] <= len(self.notes) and x["same_as"] != x["n"] and alike(self.notes[x["same_as"] - 1].text, self.notes[x["n"] - 1].text) >= 0.3))}
        dropped -= {x["same_as"] for x in o["drop"] if x["n"] in dropped}
        self.notes = [n for i, n in enumerate(self.notes) if i + 1 not in dropped]
        for x in o["notes"]:
            src = by.get(x["line"])
            if src is None or src["kind"] == "did" or not x["text"].strip():
                continue  # nothing without somebody's words behind it
            who = src["who"] if src["kind"] == "heard" else next((by[k]["who"] for k in sorted(by, reverse=True) if k < x["line"] and by[k]["kind"] == "heard"), "")
            if who in self.family.values():
                self.note(x["text"], who, date, x["for"], x["on"], bool(x["promised"]))
        if o["day"].strip():
            did = list(dict.fromkeys(x["text"] for x in rows if x["kind"] == "did"))
            page = self._path("days").joinpath(f"{date}.txt")
            page.write_text((page.read_text(encoding="utf-8", errors="replace") + "\n" if self.aside is not None and page.exists() else "") + o["day"].strip() + ("\n\nWhat Quark did: " + "; ".join(did) + "." if did else "") + "\n")
        self.questions = [(x["who"], x["question"]) for x in o["ask"] if x["who"] in self.family.values()][:2]
        week = (datetime.date.fromisoformat(date) - datetime.timedelta(days=7)).isoformat()
        self.answers = [a for a in self.answers if len(a["said"]) > 1 or (a["said"] and a["said"][-1][0] > week)]  # what was said once is not a habit
        for a in self.answers:
            a["said"] = a["said"][-40:]
        self.old, self.today = ([] if late else self.old), (self.today if late else [x for x in self.today if x["n"] not in by])  # (somebody may have spoken meanwhile)
        for n in self.notes:
            n.line = n.line if any(x["n"] == n.line for x in self.today) else None
        self.save()
        self.think_of_something(date)
        self.save()
        self.hushed = []
        return o

    def evening_with_each(self, date: str, rows: list[dict], late: bool) -> dict:
        """The wall that keeps one's secrets from another stands in the evening too: it goes through the day with one person after the other, with each only through what they said or were
        there for and through the notes that they may hear. So nothing of Theo's can get into a note "from Ana". The page about the day, which anybody in the house may be
        told of, is written from what was private to nobody."""
        all_of_it, rows = rows, [x for x in rows if not self.kept(x, date)]  # (what somebody has still to look at, and what a parent must know, is in the robot's own file)
        by = {x["n"]: x for x in rows}
        was_there = lambda x: [p for p in ([x["who"]] if x["kind"] == "heard" else []) + x.get("there", []) if p in self.family.values()]
        head = f"It is the evening of {datetime.date.fromisoformat(date):%A}, {date}."
        line = lambda x: f"{x['n']}. " + (f"{x['who']}: \"{x['text']}\"" if x["kind"] == "heard" else f"Quark answered: \"{x['text']}\"" if x["kind"] == "said" else f"(Quark {x['text']})")
        private, asks = {n.line for n in self.notes if n.line and n.to not in ("the family", "anybody")}, []
        for who in dict.fromkeys(x["who"] for x in rows if x["kind"] == "heard" and x["who"] in self.family.values()):
            mine = [x for x in rows if x["kind"] != "did" and who in was_there(x)]
            notes = [n for n in self.notes if self.may_hear(n, [who])]
            habits = [a for a in self.answers if a["who"] == who and a["said"]] if self.own_mind else []
            o = self.ask(EVENING21 + (SAME if habits else "") + f"\nThis time you go through what was said while {who} was there, and only through that. Notes come from what {who} said, or from what Quark promised {who}; day stays empty.",
                         "\n".join([head, "", f"What {who} said or heard today (number, who, what):", *map(line, mine), "", "The notes it has already (number, day, from whom, for whom, what):"] + ([f"{i + 1}. {n.write()}" for i, n in enumerate(notes)] or ["none"])
                                   + (["", f"What {who} says to it again and again (habits):"] + [f"{i + 1}. " + " / ".join([a["line"], *a.get("ways", [])][:9]) for i, a in enumerate(habits)] if habits else [])), SAME_SCHEMA if habits else EVENING_SCHEMA)
            ns = {x["n"]: x for x in mine}
            for x in o.get("same", []):
                src, a = ns.get(x["line"]), habits[x["habit"] - 1] if 1 <= x["habit"] <= len(habits) else None
                b = self.occasion(src["text"], who) if src and src["kind"] == "heard" and src["who"] == who else None
                if a is not None and b is not None and b is not a and any(b is y for y in self.answers) and any(a is y for y in self.answers):
                    a["ways"] = list(dict.fromkeys([*a.get("ways", []), b["line"], *b.get("ways", [])]))[-12:]
                    a["said"] = sorted([*a["said"], *b["said"]])
                    self.answers = [y for y in self.answers if y is not b]
            for i in o["passed"]:
                if 1 <= i <= len(notes) and "(You did, on " not in notes[i - 1].text:
                    notes[i - 1].text += f" (You did, on {date}. If they ask, tell them again.)"
            gone = {x["n"] for x in o["drop"] if 1 <= x["n"] <= len(notes) and ((x["line"] in ns and ns[x["line"]]["kind"] == "heard")
                                                                               or (1 <= x["same_as"] <= len(notes) and x["same_as"] != x["n"] and alike(notes[x["same_as"] - 1].text, notes[x["n"] - 1].text) >= 0.3))}
            gone = {i for i in gone - {x["same_as"] for x in o["drop"] if x["n"] in gone}}
            self.notes = [n for n in self.notes if not any(n is notes[i - 1] for i in gone)]
            for x in o["notes"]:
                src = ns.get(x["line"])
                if src is None or not x["text"].strip() or care.not_told(x["text"]) or self.not_theirs(x["text"], " ".join(y["text"] for y in mine), who) or (src["who"] != who if src["kind"] == "heard" else not x["promised"]):
                    continue  # nothing without somebody's words behind it; and what it has not been told is no fact
                if "grown-up" in x["for"].lower() and (who in self.children or who in self.grown):  # (the third look)
                    self.matters.judge(self.matters.hold(src["n"], date, 12.0, who, src["text"], [who, *src.get("there", [])]), "harm")
                    private |= {src["n"]}
                    continue
                n = self.note(x["text"], who, date, x["for"], x["on"], bool(x["promised"]), line=x["line"])
                private |= {x["line"]} if n.to not in ("the family", "anybody") else set()
            asks += [(who, x["question"]) for x in o["ask"][:1] if x["question"].strip()]
        private |= {x["n"] for x in rows if x.get("to") in private} | {by[k]["to"] for k in private if by.get(k, {}).get("to")}  # (with the answer to it, and the line that was answered)
        secret = [n.text for n in self.notes if n.day == date and n.to not in ("the family", "anybody")]
        public = [x for x in rows if x["n"] not in private and not re.match(r"(told|did[^:]*: .*\btell) ", x["text"] if x["kind"] == "did" else "") and not self.matters.hides(x["text"], [], mine=x["kind"] != "heard") and not any(alike(x["text"], t) >= 0.2 for t in secret)]
        if public:
            day = self.ask(DAY, "\n".join([head, "", "What was said today, and what Quark did:", *map(line, public)]), DAY_SCHEMA)["day"].strip()
            did = list(dict.fromkeys(x["text"] for x in public if x["kind"] == "did"))
            page = self._path("days").joinpath(f"{date}.txt")
            if day:
                page.write_text((page.read_text(errors="replace") + "\n" if self.aside is not None and page.exists() else "") + day + ("\n\nWhat Quark did: " + "; ".join(did) + "." if did else "") + "\n")
        self.questions = asks[-3:]
        week = (datetime.date.fromisoformat(date) - datetime.timedelta(days=7)).isoformat()
        self.answers = [a for a in self.answers if len(a["said"]) > 1 or (a["said"] and a["said"][-1][0] > week and not care.hurts(a["line"]) and not care.SOFT.search(a["line"]))]  # what was said once is not a habit; and a fear need not lie open for a week in case it becomes one
        for a in self.answers:
            a["said"] = a["said"][-40:]
        self.old, self.today = ([] if late else self.old), (self.today if late else [x for x in self.today if not any(x is y for y in all_of_it)])  # (somebody may have spoken meanwhile)
        for n in self.notes:
            n.line = n.line if any(x["n"] == n.line for x in self.today) else None
        self.matters.forget_old(date)
        self.matters.save()
        self.save()
        self.think_of_something(date)
        self.save()
        self.look_again_for_all()
        self.hushed = []
        return dict(notes=[n.write() for n in self.notes if n.day == date])
