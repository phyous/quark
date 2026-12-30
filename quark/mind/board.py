"""What it keeps on board without the brain: a real clock, and the messages it has been given (generation 20).

Until then ``wait 600`` was cut to twenty seconds and "remind me" to ninety, and the brain was not told: "That's your ten minutes" came after twenty-four seconds.

timers     put there by a plan (``timer 600 "Ana. That's your ten minutes."``, ``timer 19:00 "Pills, Rosa."``) or by the brain's own "ask me again in". They run on whatever the
           body does meanwhile. Whoever asked is looked for in good time (``LEAD``); when it is time the words are said to the second, wherever it is; and if nobody was
           near enough to hear them, it goes and says them again (``tell``)
messages   for somebody it did not find. Kept with who sent them until they have been said within earshot

On the robot the hour comes from the network and is kept by the computer's own clock (a Compute Module 5 has one; without its small battery a flat pack loses the hour until the network is back:
``sure`` is then False, and it says that it does not know the time).
"""

from __future__ import annotations

import dataclasses
import datetime
import re

EARSHOT = 2.6  # m: how far a small speaker carries to somebody with something else on their mind (as in quark/sim.py)
LEAD = 30.0  # s before a timer is up: if whoever asked is not near, it sets out to them
MOST = 12  # timers at a time

ASKING = re.compile(r"\b(go|come|find|tell|ask|bring|fetch|get|look|check|see if|wake|show|take|walk|follow|wait|help|remind|let me know|watch|keep an eye|turn|spin|dance|kick|push|stay|stop|hide|play|count)\b", re.I)
# The words that promise the legs, and those that take it back: the playground's
PROMISING = re.compile(r"\b(on my way|off i go|setting off|here i (go|come)|that way|coming|when i('m| am| get) (there|back)|i('ll| will) (go|walk|head|be there|be back|set off|report|fetch|bring|push|kick|try|do (it|that)|take|look|find|tell|ask|check|see|have a look)|"
                       r"i'm (going|off|walking|heading)|let me (go|walk|look|see)|round i go|watch (me|this)|gladly|very well|right away|at once)\b", re.I)
REFUSING = re.compile(r"^\W*(no|nope|never|not)\b|\b(can't|cannot|can not|won't|will not|shan't|couldn't|not going|rather not|i don't (go|do|know)|there('s| is) no|isn't (a|any)|nobody can|i'm staying|i('ll| will) stay)\b|\?\s*$", re.I)


SAYS_WRITTEN = re.compile(r"\b(written (it|that|them) down|wrote (it|that) down|in my (notes|diary|book)|on (the|my) list|made a note|noted down|i've (noted|kept) (it|that)|it's down|got (it|that) down)\b", re.I)  # words that say it has been put down
HOURS = "twelve one two three four five six seven eight nine ten eleven".split()


def as_said(n) -> str:
    """The time as people say it, to the nearest five minutes: "nearly half past three" (told to the brain, which else said "gone half past three" at 15:28)."""
    m = n.minute + n.second / 60
    k = int(round(m / 5)) * 5
    words = {0: "{h} o'clock", 5: "five past {h}", 10: "ten past {h}", 15: "a quarter past {h}", 20: "twenty past {h}", 25: "twenty-five past {h}", 30: "half past {h}", 35: "twenty-five to {j}", 40: "twenty to {j}", 45: "a quarter to {j}",
             50: "ten to {j}", 55: "five to {j}", 60: "{j} o'clock"}[k].format(h=HOURS[n.hour % 12], j=HOURS[(n.hour + 1) % 12])
    return words if abs(m - k) < 0.75 else f"nearly {words}" if m < k else f"just after {words}"


def idle_yes(heard: str, say: str, sound: str | None, act: str | None) -> bool:
    """It was asked for something and said yes: words that promise, or a yes without words."""
    if not ASKING.search(heard or "") or re.search(r"\b(stop|stay|wait)\b", heard, re.I):
        return False
    if (say or "").strip():
        return bool(PROMISING.search(say)) and not REFUSING.search(say)
    return sound in ("yes", "happy", "thanks", "tada") or act in ("nod", "bow", "perk")


@dataclasses.dataclass
class Timer:
    due: float  # s, on the scene's (or the robot's) running clock
    text: str  # what to say; "" for the brain's own reminder
    who: str | None  # track id of whoever asked
    set_t: float
    brain: str = ""  # the brain wants to be asked then; what it had in mind
    sent: bool = False  # it has set out to them
    local: bool = False  # a personal countdown rings in place and belongs to its caller


@dataclasses.dataclass
class Message:
    to: str  # track id, or a name that is nobody's
    text: str
    by: str | None  # who sent it
    t: float
    tried: float = -1e9


class Board:
    def __init__(self, now: datetime.datetime | None = None, sure: bool = True):
        self.start, self.sure = now or datetime.datetime(2026, 12, 22, 10, 24), sure
        self.timers: list[Timer] = []
        self.messages: list[Message] = []

    def now(self, t: float) -> datetime.datetime:
        return self.start + datetime.timedelta(seconds=float(t))

    def hour(self, t: float) -> str:
        n = self.now(t)
        return f"{n:%A} {n.day} {n:%B}, {n:%H:%M} ({as_said(n)})"

    # ---- timers

    def set(self, step: dict, t: float, who: str | None, asked: float | None = None) -> Timer | None:
        """From a plan's ``timer`` step. {"s": 0}: cancel planned reminders. Local timers need an explicit cancellation. ``asked``: when they asked for it: ten minutes are counted from then, not from its answer."""
        if step.get("s") == 0 and "at" not in step:
            self.timers = [x for x in self.timers if not x.text or x.local]
            return None
        due = (asked if asked is not None and t - asked < 15.0 else t) + float(step["s"]) if "s" in step else self.at(step["at"], t)
        k = Timer(due, step["text"], who, t)
        keep = [x for x in self.timers if x.local or x.text != k.text or
                (abs(x.due - k.due) >= 5.0 and t - x.set_t <= 1.0)]
        # A new plan cannot evict an acknowledged countdown, even if it is due sooner.
        if len(keep) >= MOST and any(x.local for x in keep):
            return None
        self.timers = sorted(keep + [k], key=lambda x: x.due)[:MOST]
        return k

    def at(self, hhmm: str, t: float) -> float:
        """The next time that it is that o'clock."""
        n, (h, m) = self.now(t), map(int, hhmm.split(":"))
        d = n.replace(hour=h, minute=m, second=0, microsecond=0)
        if d <= n:
            d += datetime.timedelta(days=1)
        return t + (d - n).total_seconds()

    def remind(self, seconds: float, t: float, note: str) -> None:
        """The brain asks to be asked again. The latest such wish replaces the one before."""
        self.timers = sorted([x for x in self.timers if x.text] + [Timer(t + seconds, "", None, t, brain=note)], key=lambda x: x.due)

    def cancel_follow_up(self):
        """An interrupted activity has no second act. Keep every spoken reminder."""
        self.timers[:] = [timer for timer in self.timers if timer.text]

    def up(self, t: float) -> Timer | None:
        """A timer that is up, taken off the list."""
        if self.timers and t >= self.timers[0].due:
            return self.timers.pop(0)
        return None

    # ---- what the brain is told of it

    def words(self, t: float, name) -> list[str]:
        out = []
        for x in self.timers:
            if x.text:
                left = x.due - t
                far = f"{left:.0f} seconds" if left < 100 else f"{left / 60:.0f} minutes" if left < 5400 else f"{left / 3600:.1f} hours"
                out.append(f"A timer of yours is running: at {self.now(x.due):%H:%M:%S}, in {far}, you will say \"{x.text}\"" + (f" to {name(x.who)}" if x.who else "") + ". Your body does that by itself.")
        for m in self.messages:
            out.append(f"You still have a message for {name(m.to)}" + (f", from {name(m.by)}" if m.by else "") + f", given {self.ago(t - m.t)} ago and not yet said to them: \"{m.text}\" You will say it when you come across them.")
        return out

    @staticmethod
    def ago(s: float) -> str:
        return f"{s:.0f} seconds" if s < 100 else f"{s / 60:.0f} minutes"
