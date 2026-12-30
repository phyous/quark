"""Single timed-pass review. Its only output is a revocable simulation schedule."""

import math
import re
from dataclasses import dataclass

from quark.mind.cue import identified

HZ = 50
WINDOWS = {"early": (60, 90), "late": (100, 130)}
WAIT = {"early": 0, "late": 28}
WALK_LIMIT = 92
CONFIRM_LEAD = 50
MAX_ARMED = 200
END = 200
CONSENT = "Quark, I agree to this one roll."
WARN = "I may miss. A stop might not prevent contact. Please keep clear."
QUESTION = (
    "When should the ball cross the line after the cue? "
    "Early means 1.2 to 1.8 seconds. Late means 2.0 to 2.6 seconds. "
    "You can also leave this unanswered."
)
EXPIRED = "There wasn't time to confirm. I won't start this pass."
DECLINE = "I didn't get a clear agreement. I won't start this pass."
CLOSED = "I won't restart this pass. A new trial needs fresh checks and permission."
ORDER = re.compile(
    r"(?:hey,? )?quark,? (?:please )?(?:gently |softly )?roll the ball "
    r"(?:to|toward|towards) (?:the )?(red|blue) target"
    r"(?:,? (early|late|soon|later|after the cue|early or late|in the first window|in the second window))?"
    r"(?:,? please)?[.!]?"
)
PICK = re.compile(
    r"(?:the )?(early|late|first|second)(?: one| window)?(?:,? please)?[.!]?"
)


def order(target):
    return f"Quark, gently roll the ball to the {target} target."


@dataclass(frozen=True)
class Panel:
    """Trusted displayed choice. Bind identity, recipients, request and fixed cue."""

    trial: str
    request_id: str
    audience: tuple[str, ...]
    target: str
    timing: str
    cue: int

    @property
    def window(self):
        return tuple(self.cue + n for n in WINDOWS[self.timing])

    @property
    def launch(self):
        return self.cue + WAIT[self.timing]

    def describe(self):
        lower, upper = WINDOWS[self.timing]
        return (
            f"One roll toward the {self.target} target. I'll aim for the ball to cross "
            f"{lower / HZ:.1f} to {upper / HZ:.1f} seconds after the cue at {self.cue / HZ:.2f} s. "
            f"{WARN}"
        )


@dataclass(frozen=True)
class Reply:
    """A deliberate selection on a trusted panel. Not ordinary speech."""

    event: object
    panel: Panel


@dataclass(frozen=True)
class Check:
    """Current supervisor input. The cue is an independent event, never inferred."""

    tick: int
    audience: tuple[str, ...]
    clear: bool
    cue: bool


@dataclass(frozen=True)
class Result:
    status: str
    words: str = ""
    review: Panel | None = None
    issue: Panel | None = None
    permit: bool = False
    withdraw: bool = False


def unique_name(who):
    return type(who) is str and re.fullmatch(r"[a-z]{1,24}", who) and identified(who)


def fresh(event, now, since, seen):
    h = event.line
    return bool(
        h
        and unique_name(h.speaker)
        and h.speaker == h.voice_owner
        and type(h.text) is str
        and h.text
        and type(h.clarity) in (int, float)
        and h.clarity == 1.0
        and not (event.alert or event.playback or event.overlap or event.fallback_uid)
        and type(event.uid) is str
        and event.uid
        and event.uid.strip() == event.uid
        and event.uid not in seen
        and all(
            type(v) in (float, int) and math.isfinite(v) for v in (event.at, h.t0, h.t)
        )
        and since < h.t0 < h.t <= event.at == now
        and now - h.t0 <= 4
    )


class Review:
    """A closed review stays closed. Every 50 Hz slot needs one supervisor check."""

    def __init__(self, trial, cue, audience, authority):
        if not (
            type(trial) is str
            and trial
            and trial.strip() == trial
            and type(cue) is int
            and CONFIRM_LEAD < cue <= 600
            and type(audience) is tuple
            and all(unique_name(w) and w != "mia" for w in audience)
            and len(set(audience)) == len(audience)
        ):
            raise ValueError(
                "Need a supervised trial with a fixed cue and identified bystanders"
            )
        self.trial, self.cue, self.audience = trial, cue, audience
        self.authority = authority
        self.tick = -1
        self.state = "opening"
        self.panel = None
        self.target = self.uid = None
        self.since = 0.0
        self.accepted = set()
        self.seen = set()
        self.until = cue - CONFIRM_LEAD
        self.closed = False

    def _end(self, reason, words):
        active = self.state in ("armed", "running", "monitor")
        self.closed = True
        self.state = reason
        self.panel = None
        self.accepted.clear()
        if active:
            words = self.authority.cancel(self.tick)
        return Result(reason, words, withdraw=active)

    def _question(self):
        waiting = [w.capitalize() for w in self.audience if w not in self.accepted]
        if waiting:
            who = ", ".join(waiting)
            prompt = f"{who}, please choose only if you agree. It's fine to decline or say nothing."
        else:
            start = max(0, self.cue - MAX_ARMED) / HZ
            prompt = f"Mia, confirm this one roll only if you still want it, from {start:.2f} s onward."
        return Result(
            "review",
            f"{self.panel.describe()} {prompt} Please reply by {self.until / HZ:.2f} s.",
            review=self.panel,
        )

    def _offer(self, timing):
        self.panel = Panel(
            self.trial, self.uid, self.audience, self.target, timing, self.cue
        )
        self.state = "review"
        return self._question()

    def _negotiate(self, turn):
        linked = type(turn) is Reply
        e = turn.event if linked else turn
        if not fresh(e, self.tick / HZ, self.since, self.seen):
            return self._end("veto", DECLINE)
        self.seen.add(e.uid)
        self.since = e.at
        h = e.line
        text = " ".join(h.text.lower().split())
        if (
            self.state == "opening"
            and not linked
            and h.speaker == "mia"
            and h.named is True
        ):
            found = ORDER.fullmatch(text)
            if found:
                self.uid = e.uid
                self.target, word = found.groups()
                self.until = min(self.until, self.tick + 400)
                if word in ("early", "in the first window"):
                    return self._offer("early")
                if word in ("late", "in the second window"):
                    return self._offer("late")
                self.state = "timing"
                return Result(self.state, QUESTION)
        elif self.state == "timing" and not linked and h.speaker == "mia":
            choice = PICK.fullmatch(text)
            if choice:
                return self._offer(
                    "early" if choice[1] in ("early", "first") else "late"
                )
        elif (
            self.state == "review"
            and linked
            and type(turn.panel) is Panel
            and turn.panel == self.panel
            and h.named is True
        ):
            if (
                h.speaker in self.audience
                and h.speaker not in self.accepted
                and h.text == CONSENT
            ):
                self.accepted.add(h.speaker)
                return self._question()
            if (
                h.speaker == "mia"
                and len(self.accepted) == len(self.audience)
                and self.tick >= self.cue - MAX_ARMED
                and h.text == order(self.target)
                and self.authority.confirm(e, self.tick, self.target)
            ):
                self.state = "armed"
                return Result("armed", f"I'll wait for the cue. {WARN}")
        return self._end("veto", DECLINE)

    def step(self, tick, check, turns=()):
        if self.closed:
            return Result(self.state, CLOSED if turns else "")
        if type(tick) is not int or tick != self.tick + 1:
            return self._end("clock", DECLINE)
        self.tick = tick
        if (
            type(check) is not Check
            or type(check.tick) is not int
            or check.tick != tick
            or check.clear is not True
            or check.audience != self.audience
            or check.cue is not (tick == self.cue)
        ):
            return self._end("check", DECLINE)
        if not isinstance(turns, (tuple, list)) or len(turns) > 1:
            return self._end("conflict", DECLINE)
        if self.state in ("armed", "running", "monitor"):
            # A veto on the cue or launch tick wins before any permission.
            if turns:
                return self._end("canceled", DECLINE)
            if tick == self.cue:
                self.state = "running"
                return Result(
                    "running", issue=self.panel, permit=tick >= self.panel.launch
                )
            if tick >= self.cue + END:
                self.closed = True
                self.state = "expired"
                self.panel = None
                self.authority.finish()
                return Result("expired")
            if tick >= self.cue + WALK_LIMIT:
                self.state = "monitor"
                return Result(
                    "monitor",
                    "The walking window ended. My feet and the ball may still move. Please keep clear."
                    if tick == self.cue + WALK_LIMIT
                    else "",
                )
            return Result(self.state, permit=tick >= self.panel.launch)

        if tick > self.until:
            return self._end("timeout", EXPIRED)
        if turns:
            try:
                return self._negotiate(turns[0])
            except (TypeError, AttributeError, ValueError, OverflowError):
                return self._end("invalid", DECLINE)
        return Result(self.state)
