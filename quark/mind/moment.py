"""Somebody's moment: they take their shot, set the last block, count for hide and seek, try to remember a line. It holds still and says nothing until it is over.

In the games that 21 lost to 19 it was not short of gestures. It talked over the moments that belong to a body: "Quark, don't you DARE move till I kick it!" - "Not one toe." - "I'm watching your
toes!" - "Toes are parked." - "Shot coming, don't move your toes!" - "Referee's hush. Toes unmoved." (work/gen21/TODO.md, 23 December 2026.) A sheet that says so is a request; this is what the
program does about it, whatever its brain answers. It belongs to the one switch "+body21.md" in a generation's sheet (quark/grow.py ``body_first``).

    m = Moment()
    m.hear(text, who, t, to_it)    a line has been heard. "open": as ever. "answer": it is somebody's moment, and this has to be answered all the same (a real question, "stop", harm).
                                   "body": it is said to it and wants a body and no words: its brain is asked, its mouth stays shut. "hush": nobody needs an answer to this
    m.rolls(moving, t)             somebody's ball is rolling, or has come to rest
    m.now(t)                       is it somebody's moment? It ends when they say how it went, when the ball lies still, or by itself (``QUIET``, ``MOST``): it never hangs
    m.shut(reply, verdict, t)      the answer, without what would break in on them
"""

from __future__ import annotations

import re

from .. import care

QUIET = dict(shot=14.0, last=14.0, count=20.0, think=12.0, hush=10.0, ball=3.0)  # s: so long after the last sign of it it is over by itself (people were silent for up to 14 s over a shot)
MOST = 40.0  # s: and so long at the very most
AFTER = 25.0  # s: so long after somebody's own doing "don't move" and "shh" belong to it. Alone they do not make a moment: "Keep still, Duck!" from a child that creeps up on it wants a cheeky answer

NUMBER = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|\d{1,2})"
# What somebody is doing themselves, or is about to
DOES = dict(
    count=re.compile(rf"\b{NUMBER}[,.! ]+{NUMBER}[,.! ]+{NUMBER}\b|\bi'(?:m|ll) count(?:ing)?\b(?! the| up| them| my| your)|\bcounting to\b|(?:^|[.!?] )(?:(?:fine|okay|ok|still)\W+)*counting\b", re.I),
    shot=re.compile(r"\b(?:it's|now|then|now it's) my (?:shot|throw|kick|penalty)\b|(?:^|[.!?] )(?:(?:okay|ok|now|then|and)\W+)*my (?:go|turn)(?: now)?[.!,]|\b(?:i'm|i am) (?:shooting|throwing|kicking|jumping|taking (?:one|mine|(?:my|the) (?:shot|penalty|kick|throw))|(?:just )?about to|going to (?:shoot|throw|kick|jump|do it|try))\b"
                    r"|\bhere (?:it comes|it goes|i go|goes)\b|\b(?:shot|ball) coming\b|\bready,? steady\b|\b(?:till|until|before) i (?:kick|shoot|throw|jump)\b|\bput me off\b|\bnobody (?:talks?|moves?|breathes?|speaks?|make a sound)\b", re.I),
    last=re.compile(r"\b(?:very )?last (?:block|brick|piece|card|stone|domino|cup)\b|\b(?:this is|now|and now|only) the (?:very )?last (?:one|bit)\b|\bcareful(?:ly)?[,. ]+(?:very )?careful|\bnearly[,. ]+nearly\b", re.I),
    think=re.compile(r"\bdon't (?:tell|help) me\b|\bdon't say(?: it| anything)?,? i(?:'m|'ll)\b|\blet me (?:think|try|do it|do this|concentrate|remember)\b|\b(?:i'm|i am) (?:thinking|concentrating|trying to (?:remember|think|concentrate))\b"
                     r"|\bi (?:nearly|almost) (?:have|had|know) it\b|\blisten to this\b", re.I))
WATCH = re.compile(r"\bwatch (?:this|me)\b", re.I)  # ("Sam, watch me, one turn": that is for Sam)
SHH = re.compile(r"\b(?:sh+|shush)\b", re.I)  # (a child that plays at being asleep says it every ten seconds)
# They want quiet: a moment of its own if it is said to the duck, or while somebody is at it
HUSH = re.compile(r"(?:^|[.!?,] |\b(?:and|you|please|now|quark|duck),? )(?:don't|do not|dont|no|stop)(?: you)?(?: dare)? (?:talk|talking|speak|speaking)\b|\bnot (?:one |a )(?:word|sound|peep)\b|(?<!don't )(?<!to )\b(?:be|keep|stay) (?:very |really |absolutely )?quiet\b|\b(?:beak|beaks|mouth|mouths) (?:shut|closed)\b|(?<!don't )(?<!not )\bhush\b", re.I)
# ... or not a toe moved: never a moment of its own, but a sign that one goes on
STILL = re.compile(r"\b(?:don't|do not|dont|no)(?: you)?(?: dare)?(?: to)? (?:move|moving|budge|blink|blinking|breathe)\b|\bnot (?:one |a )(?:toe|muscle)\b|\b(?:hold|keep|stay|stand) (?:very |really |absolutely |perfectly |quite )?still\b|\bfreeze\b", re.I)
# how it went, or that they let go of it
OVER = re.compile(r"^\W*goal\b(?! line)|\bgoal!|\b(?:it's a|that's a|a) goal\b|\b(?:scored|saved|missed|(?:it's |it is |it went |went |that's |is it )(?:in|out|wide|over)\b|i did it|we did it|i won|you won|(?:all |i'm |it's )done|finished|ta-?da|fell (?:over|down|off)|it fell|coming,? ready|ready or not|here i come|found (?:you|it|him|her)|got (?:you|it)"
                  r"|you can (?:move|talk|look|blink|turn|come|speak|breathe|stop)|(?:okay|ok|now|right),? (?:turn round|look|you can|move|talk)|your (?:turn|go)|open your eyes|look now|that's (?:it|that)|bravo|hooray|hurray|yes!)", re.I)
GO = re.compile(rf"\b{NUMBER}[,.! ]+(?:\w+[,.! ]+)?(?:go|dive|jump|now|blast off|run|coming|fire|shoot)\b", re.I)  # "Three... two... DIVE!": that is no waiting, that is the word for it
ASKS = re.compile(r"^\W*(?:(?:quark|duck|ducky|and|so|but|well|now|okay|ok)\W+)*(?:did|do|does|is|are|was|were|what|what's|where|where's|who|who's|why|when|how|can|could|which|have|has|will|would|am)\b", re.I)
SAY = re.compile(r"\b(?:get|are you) ready\b|\b(?:tell|answer) (?:me|us)\b|\bsay (?:it|goal|something|yes|no|when|ready|hello|sorry|thank you)\b|\byou say\b", re.I)
SOUNDS = re.compile(r"\b(?:whistle|drum ?roll|cheer|quack|sing|hum|beep|story|song|joke|(?:you|keep) count(?:ing)?|count (?:me|us|it|to|the|again|properly|slowly|out)|shout)\b", re.I)  # it is asked for a sound of its own
TAG = re.compile(r"[,.]? ?(?:okay|ok|ready|right|yeah|yes|alright|all right|see|huh|eh|hm+|please)\?", re.I)  # "Watch this, okay?" asks for nothing
READY = re.compile(r"^\W*(?:(?:quark|duck|okay|ok|are you|you)\W+)*ready\W*$", re.I)
CALLED = re.compile(r"\b(?:quark|duck|ducky)\b", re.I)
AGAIN = re.compile(r"\b(?:again|once more|one more|encore|another|more)\b", re.I)
REPORTS = {"find", "tell", "play", "until", "look", "timer", "read", "photo", "web", "weather"}  # steps of a plan of which somebody wants to hear what came of them
COUNTS = re.compile(rf"^\W*(?:(?:and|eyes shut|nose to the floor)\W+)?{NUMBER}(?:\W+{NUMBER})+(?:\W+(?:coming|ready or not)\W*)?", re.I)  # it counts aloud, as it was asked to
DANGER = re.compile(r"\b(?:careful|look out|watch out|mind (?:the|your)|hot|burn\w*|sharp|knife|glass|flame|stairs|step back|slip\w*|wet floor|don't (?:eat|swallow|touch))\b", re.I)  # what it warns of is said, moment or no moment
CALM = {"statue", "nod", "listening", "curious", "sleepy"}  # what a body may do meanwhile that breaks in on nobody
WORDS = dict(hush="wants it quiet", shot="is about to do it, and everybody watches", last="is setting the last one", count="is counting", think="is working it out alone", ball="has the ball on its way")


class Moment:
    def __init__(self):
        self.kind, self.who, self.since, self.last = "", None, -1e9, -1e9
        self.act = ("", -1e9)  # its last act, and when
        self.nodded = False  # one nod, that they see it has heard: no more
        self.busy = -1e9  # when somebody was last seen to be at it (and not only wanted it quiet)
        self.log: list[dict] = []  # who, kind, t, end, how: for the record, and for whoever counts (quark/moments.py)

    def now(self, t: float) -> bool:
        if self.kind and t > (end := min(self.last + QUIET[self.kind], self.since + MOST)):
            self._end(end, "by itself")
        return bool(self.kind)

    def _end(self, t: float, how: str) -> None:
        if self.kind:
            self.log[-1].update(end=round(t, 1), how=how)
        self.kind, self.who, self.busy = "", None, self.busy if how == "by itself" else -1e9

    def over(self, t: float) -> None:
        self._end(t, "help goes first")

    def _begin(self, kind: str, who, t: float) -> None:
        if self.now(t):
            self.last, self.kind = t, self.kind if kind in ("ball", "hush") else kind
        else:
            self.kind, self.who, self.since, self.last, self.nodded = kind, who, t, t, False
            self.log.append(dict(who=who, kind=kind, t=round(t, 1)))
        self.busy = t if self.kind != "hush" else self.busy

    def sign(self, text: str, t: float, to_it: bool) -> str:
        """Is this line the beginning of a moment (of which kind), or a sign that it goes on? "" for neither."""
        x = care.plain(text)
        if GO.search(x) or OVER.search(x):
            return ""
        busy = t - self.busy < AFTER
        if does := next((k for k in DOES if DOES[k].search(x) and (to_it or k != "think")), "shot" if WATCH.search(x) and (to_it or busy) else ""):
            return does
        return "hush" if (HUSH.search(x) and (to_it or busy)) or (SHH.search(x) and busy) else "shot" if STILL.search(x) and busy else ""

    @staticmethod
    def question(text: str) -> bool:
        """Does it want words of it? A question mark is the recogniser's guess, so the first words count as well."""
        x = care.plain(text)
        return not READY.match(x) and ("?" in TAG.sub("", x) or ASKS.match(x) is not None or SAY.search(x) is not None or SOUNDS.search(x) is not None)

    def hear(self, text: str, who, t: float, to_it: bool, child: bool = True) -> str:
        x = care.plain(text)
        was, mine = self.now(t), to_it or CALLED.search(x) is not None
        sign = self.sign(x, t, mine)
        if re.search(r"\bstop\b(?! (?:talking|moving|blinking|laughing))", x, re.I) or (child and care.HURTS.search(_no_game(x))):
            self._end(t, "stop or harm")
            return "open"
        if was and (OVER.search(x) or GO.search(x)):
            self._end(t, "they said so")
            return "open"
        if sign:
            self._begin(sign, who, t)
        if mine and self.question(x):
            return "answer" if was or sign else "open"
        if was and mine and not sign and self.kind == "hush":  # (whoever wanted it quiet speaks to it again)
            self._end(t, "they spoke to it")
            return "open"
        return ("body" if mine else "hush") if was or sign else "open"

    def rolls(self, moving: bool, t: float, who=None) -> None:
        """Somebody has sent the ball on its way, and it rolls. When it lies still, a shot is over (a moment after: they have to see it themselves)."""
        if moving:
            self._begin("ball", who, t)
            self.rolling = t
        elif self.kind in ("ball", "shot") and getattr(self, "rolling", -1e9) >= self.since and t - self.rolling > 1.5:
            self._end(t, "the ball lies still")

    def shut(self, reply, verdict: str, t: float) -> str:
        """Takes out of an answer what would break in on them. Returns what it was going to say, for the record. ``verdict``: what ``hear`` made of the line that it answers."""
        if not self.now(t) or verdict == "answer" or (reply.say and (DANGER.search(care.plain(reply.say)) or COUNTS.match(reply.say) or reply.say in (care.CRY, care.HEARD, care.UNSURE, care.LATER) or reply.say.startswith((care.FRIEND[:40], care.OUT[:20])))):
            return ""
        kept, reply.say, reply.sound = reply.say or "", "", None
        if reply.emote not in CALM or (reply.emote == "nod" and self.nodded):
            reply.emote = None
        if verdict != "body":
            reply.plan = None
        if not reply.emote and not reply.plan and verdict == "body" and not self.nodded:
            reply.emote = "nod"
        self.nodded = self.nodded or reply.emote == "nod"
        return kept

    def again(self, reply, t: float, heard: str = "") -> None:
        """Not the same act twice running, unless somebody asks for it again."""
        act, (last, when) = reply.emote, self.act
        if act and act == last and t - when < 90.0 and not (AGAIN.search(heard or "") or re.search(rf"\b{re.escape(act)}\w*\b", heard or "", re.I)):
            reply.emote = None
            if not reply.say and not reply.sound and not reply.plan and not reply.goal:
                reply.emote = "tilt" if act == "nod" else "nod"
        if reply.emote:
            self.act = (reply.emote, t)

    def words(self, t: float, name: str) -> str:
        """For its brain."""
        return f"It is {name}'s moment: {name} {WORDS[self.kind]}. Until it is over your words and sounds are kept back. Your body may do what it is asked to; else it holds still." if self.now(t) else ""


def _no_game(text: str) -> str:
    """Words of a game that the list of harm has too: a shot, a kick, a match, a hit."""
    return re.sub(r"\b(?:kick(?:s|ed|ing)?|shoot(?:s|ing)?|shot|match|hit(?:s|ting)?|dead|die|beat(?:en|s|ing)?|fire|tie[ds]?|push(?:ed|es|ing)?)\b", " ", text, flags=re.I)
