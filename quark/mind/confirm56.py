"""Require agreement between revocable authority and the delayed tracker in simulation."""

from quark.mind import consent56, track56

UNCERTAIN = (
    "I couldn't confirm the light's direction, so I'm stopping. Please keep clear."
)
LOST = "I lost a light reading, so I'm stopping. Please keep clear."


class Review(consent56.Review):
    """The trusted supervisor may veto. Its hidden turn time never enters inference."""

    def __init__(self, trial, cue, audience, authority, light):
        super().__init__(trial, cue, audience, authority, light)
        if light.phase != "launch" or (cue - 50) % 4:
            raise ValueError(
                "The tracker requires a launch-centered light and aligned captures"
            )
        self.frames = []
        self.estimate = None

    def fail(self, reason):
        stop = self._end("unconfirmed", consent56.base.DECLINE)
        return consent56.Decision(
            stop.status, stop.words + " " + reason, withdraw=stop.withdraw
        )

    def step(self, tick, check, turns=(), *, reading=None, frame=None):
        result = super().step(tick, check, turns, reading=reading)
        if self.closed or self.state not in ("armed", "running"):
            return result
        # Frame clocks are relative to simulator start, 50 ticks before the cue.
        k = tick - self.cue + 50
        pivot = self.panel.launch + track56.PIVOT
        if k < 0 or tick > pivot:
            return result
        due = k >= 5 and k % 4 == 1
        if due != (frame is not None):
            return self.fail(LOST)
        if due:
            if (
                type(frame) not in (list, tuple)
                or len(frame) != 3
                or type(frame[0]) is not int
                or type(frame[1]) is not int
                or frame[0] != k
                or frame[1] != k - 4
                or type(frame[2]) not in (float, int)
                or not -0.095 <= frame[2] <= 0.095
            ):
                return self.fail(LOST)
            self.frames.append(list(frame))
        if tick == pivot:
            try:
                self.estimate = track56.infer(
                    self.frames, self.panel.launch - self.cue, self.light.velocity
                )
            except (TypeError, ValueError, OverflowError):
                return self.fail(LOST)
            if (self.estimate["turn"] is not None) != result.redirect:
                return self.fail(UNCERTAIN)
        return result


def screened(choose):
    """Quarantine the outward pulse after the two-foot contact on the print model."""

    def decide(*args):
        action, why = choose(*args)
        if action not in ("stay", "soft", "outside") or not isinstance(why, dict):
            raise ValueError("Unknown movement")
        return ("stay" if action == "outside" else action), {**why, "requested": action}

    return decide
