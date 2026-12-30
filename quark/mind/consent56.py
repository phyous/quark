"""A single, revocable permission for a moving-light simulation. No motor access."""

import math
import re
from dataclasses import dataclass, replace

from quark.mind import timed_consent54 as base

WAITS = {"early": 0, "middle": 14, "late": 28}
WINDOWS = {"early": (60, 90), "middle": (80, 110), "late": (100, 130)}
ORDER = re.compile(
    r"quark,? (?:please )?(?:gently )?roll the ball through the moving (red|blue) light"
    r"(?: in the (early|middle|late) window| (?:soon|later))?[.!]?"
)
TIMING = (
    "Which window after the cue? Early is 1.2 to 1.8 seconds, middle is 1.6 to 2.2, "
    "late is 2.0 to 2.6. Please choose one by name. No reply means no pass."
)
DIRECTION = "Keep to the first direction."
TURN = "Try to follow one reversal."
QUESTION = "Should I cancel if the light reverses, or may I try to follow one reversal? You can leave this unanswered."
CAUTION = "I might miss or react too late. A stop might not prevent contact. Please keep clear."
LOST = "I lost track of the agreed light or it moved outside the plan."
CAP = 0.070
PIVOT = 36
TOO_LATE = "The light turned too late for a new reading before my decision."
ORIGINAL = "The light reversed. We agreed on one direction only."


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


@dataclass(frozen=True)
class Light:
    name: str
    target: str
    center: tuple[float, float]
    velocity: float
    phase: str = "launch"

    def __post_init__(self):
        if not (
            type(self.name) is str
            and re.fullmatch("[a-z0-9-]{1,48}", self.name)
            and self.target in ("red", "blue")
            and type(self.center) is tuple
            and len(self.center) == 2
            and all(finite(v) for v in self.center)
            and finite(self.velocity)
            and 0.090 <= abs(self.velocity) <= 0.160
            and self.phase in ("launch", "midpoint")
        ):
            raise ValueError("Unknown moving light")


@dataclass(frozen=True)
class Offer:
    trial: str
    request_id: str
    audience: tuple[str, ...]
    cue: int
    light: Light
    timing: str
    follow: bool | None = None

    @property
    def launch(self):
        return self.cue + WAITS[self.timing]

    @property
    def window(self):
        return tuple(self.cue + k for k in WINDOWS[self.timing])

    def describe(self):
        lamp = self.light
        direction = "left" if lamp.velocity > 0 else "right"
        moment = "at launch" if lamp.phase == "launch" else "midway through the window"
        lo, hi = WINDOWS[self.timing]
        scope = (
            QUESTION
            if self.follow is None
            else (
                "I may adjust once if it reverses."
                if self.follow
                else "I'll cancel if it reverses."
            )
        )
        return (
            f"One roll through the moving {lamp.target} light ({lamp.name}). "
            f"Cross in the {self.timing} window, {lo / 50:.1f} to {hi / 50:.1f} seconds after the cue at {self.cue / 50:.2f} s. "
            f"The light is centered {moment}. It moves to my {direction} at about {abs(lamp.velocity) * 1000:.0f} mm/s, "
            f"up to 70 mm either side. {scope} {CAUTION}"
        )

    def approval(self, owner):
        if type(self.follow) is not bool:
            raise ValueError("No choice about reversals")
        first = "roll the ball" if owner else "I agree to one roll"
        scope = (
            "You may try to follow one reversal."
            if self.follow
            else "Original direction only."
        )
        return f"Quark, {first} through the moving {self.light.target} light in the {self.timing} window. {scope}"


@dataclass(frozen=True)
class Reply:
    event: object
    offer: Offer


@dataclass(frozen=True)
class Reading:
    """Trusted projector status. Signed speed denotes the drive even while clamped."""

    tick: int
    light: Light
    velocity: float
    offset: float


@dataclass(frozen=True)
class Decision:
    status: str
    words: str = ""
    review: Offer | None = None
    issue: Offer | None = None
    permit: bool = False
    withdraw: bool = False
    redirect: bool = False


def clamp(value):
    return min(CAP, max(-CAP, value))


class Review(base.Review):
    """V54 timing, roster, clock, ambiguity and cancellation rules remain in force."""

    def __init__(self, trial, cue, audience, authority, light):
        super().__init__(trial, cue, audience, authority)
        if type(light) is not Light:
            raise ValueError("Expected a specific moving light")
        self.light = light
        self.reverse = None
        self.reason = LOST

    def _scope(self, timing):
        self.panel = Offer(
            self.trial, self.uid, self.audience, self.cue, self.light, timing
        )
        self.state = "scope"
        return base.Result("scope", self.panel.describe(), review=self.panel)

    def _negotiate(self, turn):
        linked = type(turn) is Reply
        event = turn.event if linked else turn
        if not base.fresh(event, self.tick / 50, self.since, self.seen):
            return self._end("veto", base.DECLINE)
        self.seen.add(event.uid)
        self.since = event.at
        h = event.line
        owner = h.speaker == "mia"
        text = " ".join(h.text.lower().split())
        if self.state == "opening" and owner and not linked and h.named is True:
            found = ORDER.fullmatch(text)
            if found and found[1] == self.light.target:
                self.target, self.uid = found[1], event.uid
                self.until = min(self.until, self.tick + 400)
                if found[2]:
                    return self._scope(found[2])
                self.state = "timing"
                return base.Result("timing", TIMING)
        elif self.state == "timing" and owner and not linked:
            choice = re.fullmatch(
                r"(?:the )?(early|middle|late)(?: window)?(?:,? please)?[.!]?", text
            )
            if choice:
                return self._scope(choice[1])
        elif (
            linked
            and self.state in ("scope", "review")
            and type(turn.offer) is Offer
            and type(turn.offer.follow) is type(self.panel.follow)
            and turn.offer == self.panel
        ):
            if self.state == "scope" and owner and h.text in (DIRECTION, TURN):
                self.panel = replace(self.panel, follow=h.text == TURN)
                self.state = "review"
                return self._question()
            if (
                self.state == "review"
                and h.named is True
                and h.text == self.panel.approval(owner)
            ):
                if h.speaker in self.audience and h.speaker not in self.accepted:
                    self.accepted.add(h.speaker)
                    return self._question()
                if (
                    owner
                    and len(self.accepted) == len(self.audience)
                    and self.tick >= self.cue - base.MAX_ARMED
                ):
                    # Pass only the validated roll component through the older
                    # consent checker. Keep the timing and tracking limits here.
                    command = replace(
                        event, line=replace(h, text=base.order(self.target))
                    )
                    if self.authority.confirm(command, self.tick, self.target):
                        self.state = "armed"
                        return base.Result("armed", f"I'll wait for the cue. {CAUTION}")
        return self._end("veto", base.DECLINE)

    def _validate(self, tick, frame):
        if not (
            type(frame) is Reading
            and type(frame.tick) is int
            and frame.tick == tick
            and type(frame.light) is Light
            and frame.light == self.light
            and finite(frame.velocity)
            and abs(frame.velocity) == abs(self.light.velocity)
            and finite(frame.offset)
            and abs(frame.offset) <= CAP
        ):
            return False, False
        at = self.panel.launch
        if self.light.phase == "midpoint":
            at = sum(self.panel.window) / 2

        def position(t):
            elapsed = t - at if self.light.phase == "midpoint" else max(0, t - at)
            return clamp(elapsed * self.light.velocity / 50)

        turn = frame.velocity != self.light.velocity
        new = turn and self.reverse is None
        if new:
            if self.panel.follow is not True:
                self.reason = ORIGINAL
                return False, False
            decision = self.panel.launch + PIVOT
            # Captures 1,5,... arrive four ticks later. At the turn
            # itself both paths still have identical light positions.
            last_capture = decision - 4 - (decision - 1) % 4
            if tick >= last_capture:
                self.reason = TOO_LATE
                return False, False
            if tick <= self.panel.launch:
                return False, False
            self.reverse = tick
        if turn != (self.reverse is not None):
            return False, False
        expected = (
            position(tick)
            if not turn
            else clamp(
                position(self.reverse) + (tick - self.reverse) * frame.velocity / 50
            )
        )
        return abs(frame.offset - expected) < 1e-10, new

    def step(self, tick, check, turns=(), *, reading=None):
        # Reuse the original veto path before considering any change of heading.
        out = super().step(tick, check, turns)
        redirect = False
        if self.state in ("running", "monitor") and not self.closed:
            valid, changed = self._validate(tick, reading)
            if not valid:
                out = self._end("motion", base.DECLINE)
                out = replace(out, words=out.words + " " + self.reason)
                redirect = False
            elif changed:
                out = replace(
                    out,
                    words="The light reversed. I can try one adjustment. Please keep clear.",
                )
            elif self.reverse is not None and tick == self.panel.launch + PIVOT:
                redirect = True
        return Decision(
            out.status,
            out.words,
            out.review,
            out.issue,
            out.permit,
            out.withdraw,
            redirect,
        )
