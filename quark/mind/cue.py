"""Brief, explicitly invited play. The robot and playground share the same vocabulary.

Only a COMPLETE line is eligible. No movements of the legs, timers or new goals.
A turn is a head gesture, not an instruction to assume a role until further notice.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .. import care

RULES = json.loads(Path(__file__).with_name("cues.json").read_text())
LEAD = re.compile(RULES["prefix"] + RULES["assign"])
PREFIX, END = re.compile(RULES["prefix"]), re.compile(RULES["suffix"])
GAP = 18.0
PAUSE = 10.0
ONSET = 0.12

# A repair only has meaning inside the same person's turn. Never split an
# utterance on "actually" or "no" and silently lose the rest of a request.
WAIT = re.compile(r"(?:hang on|hold on|wait)(?: (?:a second|a moment|a bit))?|"
                  r"(?:give me |just )?(?:one|a) (?:second|moment)|let me finish|i'm not done|not yet")
DECLINE = re.compile(r"(?:no )?(?:never ?mind|not now|i changed my mind|i don't want to play(?: any ?more)?|"
                     r"(?:please )?(?:don't|do not))|no(?: thanks| thank you)?")
REVISE = re.compile(r"(?:(?:sorry|no|actually) )?(?:i meant|make that) (.+)")


def words(text: str) -> str:
    s = care.plain(text).lower()
    # Never discard an unknown stretch of an utterance to make it match.
    if "..." in s or "…" in s:
        return ""
    return re.sub(r"[,.!?:;\s]+", " ", s).strip()


def identified(who):
    return bool(who and who not in ("somebody", "unknown", "?") and not who.startswith("stranger"))


def owner(line):
    """A visible bystander cannot own another person's words."""
    voice = getattr(line, "voice_owner", None)
    if voice is None:  # text-only scenes have just the simulated attribution
        return line.speaker
    return voice if voice and line.speaker in (voice, None) else None


def lesson(text):
    pair = re.fullmatch(RULES["teach"], words(text))
    if pair and pair[1] in RULES["signal"] and pair[2] in RULES["actions"]:
        return pair[1], RULES["actions"][pair[2]]
    return None


def cue(text: str, polite=False) -> str:
    s = words(text)
    if not s:
        return ""
    if polite:
        s = re.sub(RULES["polite"], "", s)
    bare = END.sub("", PREFIX.sub("", s))
    if "no" in s.split() and bare in RULES["repeat"] + RULES["yield"]:
        return "done"
    if bare in RULES["yield"]:
        return "yield"
    if bare in RULES["done"]:
        return "done"
    if bare in RULES["repeat"] or END.sub("", s) in RULES["repeat"]:
        return "repeat"
    if match := LEAD.match(s):
        return RULES["roles"].get(END.sub("", s[match.end():]), RULES["actions"].get(bare, ""))
    return RULES["actions"].get(bare, "")


def aside(text):
    """A complete request to pause, end, resume or amend an existing turn."""
    s = re.sub(r"^(?:(?:quark|ducky|duck|please|ok|okay|um|uh) )+", "", words(text))
    s = re.sub(r"(?: please| quark)+$", "", s)
    if WAIT.fullmatch(s):
        return "pause"
    if s in ("go ahead", "carry on", "you can go ahead"):
        return "resume"
    if DECLINE.fullmatch(s.removeprefix("actually ")):
        return "done"
    if m := re.fullmatch(r"(?:no|don't|do not) (.+)", s):
        if m[1] in RULES["actions"] or (m[1].startswith(("be ", "play ", "pretend ")) and cue(m[1])):
            return "done"
    if m := REVISE.fullmatch(s):
        change = m[1].removesuffix(" instead")
        role = re.sub(r"^(?:a|an|the) ", "", change)
        if role != "doctor":  # possibly asking for real help
            return RULES["actions"].get(change) or RULES["roles"].get(role, "")
    return ""


class Turns:
    """One playmate at a time. Never store a transcript or identity on disk.

    If they asked for an encore, make a single quiet invitation much later,
    only when that same playmate comes looking. Ignoring it ends the exchange.
    """
    def __init__(self, polite=False, teachable=False, considerate=False):
        self.playing = None
        self.teachable = teachable
        self.polite = polite
        self.considerate = considerate
        self.voice_since = None
        self.clear()

    def clear(self):
        self.paused = False
        self.game = None
        self.who, self.act, self.until, self.invite = None, "", -1.0, None

    def perform(self, d, beat, t):
        d.emote(beat, t)
        self.playing = d._emote
        self.voice_since = None

    def release(self, d):
        # Never cancel a later, unrelated reaction to distress.
        if (self.teachable or self.considerate) and self.playing is not None and d._emote is self.playing:
            d._emote = None
        self.playing = None

    def listen(self, d, p, t):
        """Yield the pose before there is a transcript. Sound cannot authorise a new action."""
        if not self.considerate:
            return
        if p.self_speaking or p.voice_bearing is None:
            self.voice_since = None
        elif self.voice_since is None:
            self.voice_since = t
        elif t - self.voice_since >= ONSET:
            self.release(d)
            self.invite = None

    def interrupt(self, d):
        self.release(d)
        self.clear()

    def stop(self, waiting):
        """Drop queued play on an explicit stop, preserving unrelated speech and calls for help."""
        def playing(ask):
            line = ask.get("heard")
            if not line:
                return False
            if cue(line.text, self.polite) or (self.considerate and (self.act or self.game) and aside(line.text)):
                return True
            if not self.teachable:
                return False
            signal = re.sub(RULES["caller"], "", words(line.text))
            return lesson(line.text) is not None or bool(self.game and signal == self.game[0])
        waiting[:] = [(t, ask) for t, ask in waiting if not playing(ask)]
        self.clear()

    def hear(self, text, who, t):
        if self.considerate and (change := aside(text)):
            # A delay is never permission to save a taught signal or create a
            # new game. Only the original player can amend an ordinary turn.
            recent = self.act and t < self.until
            same = recent and identified(who) and who == self.who
            if change == "done" or not same or (change == "resume" and not self.paused):
                local = self.game or recent or self.invite or cue(text, self.polite)
                self.clear()
                return "done" if local else ""
            self.invite = None
            if change == "pause":
                self.paused, self.until = True, min(self.until, t + PAUSE)
                return "pause"
            self.paused = False
            if change != "resume":
                self.act = change
            self.until = t + GAP
            return self.act
        if self.teachable:
            pair = lesson(text)
            if pair and identified(who):
                self.clear()
                self.game = (*pair, t + RULES["gameSeconds"])
                self.who = who
                return "nod"
            if self.game:
                signal, pose, expires = self.game
                if who == self.who and t < expires and re.sub(RULES["caller"], "", words(text)) == signal:
                    # Repeats require the actual signal. Never extend a game's lifetime.
                    return pose
                self.clear()
        what = cue(text, self.polite)
        if what in ("repeat", "yield"):
            if not who or who != self.who or t > self.until or (self.considerate and not identified(who)):
                self.clear()
                return ""
            self.paused = False
            if what == "yield":
                self.invite, self.until = None, t + GAP
                return "listening"
            self.invite = t + 35.0
            what = self.act
        else:
            self.clear()
        if not what or what == "done":
            return what
        self.who, self.act, self.until = who, what, t + GAP
        return what

    def offer(self, d, t):
        if self.invite is None or t < self.invite:
            return ""
        if t > self.invite + 45.0:
            self.clear()
            return ""
        k = d.tracks.get(self.who)
        if k is None or t - k.seen_t > 0.4 or not k.facing_me or k.moving or d.goal.kind != "free":
            return ""
        self.invite, self.until = None, t + GAP
        return "curious" if self.act != "curious" else "tilt"

    def step(self, d, ask, t):
        """Only accept whole turns addressed to Quark. Never take a turn on top of help or a task."""
        if (self.game and t >= self.game[2]) or (self.paused and t >= self.until):
            self.clear()
        line = ask.get("heard") if ask else None
        if line:
            if self.considerate:
                self.release(d)  # even a short interruption with no voice onset
            if not ask.get("sure") or line.clarity < 0.75 or (
                    self.considerate and line.clarity < 0.9 and (self.paused or aside(line.text))):
                self.clear()
                return ""
            return self.hear(line.text, owner(line) if self.teachable or self.considerate else line.speaker, t)
        if not ask and not d.thinking and d._emote is None and t - d.last_exchange > 20:
            return self.offer(d, t)
        return ""
