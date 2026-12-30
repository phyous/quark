"""Simulation exclusion for motion 5 on the left after the V57 pressure study."""

from copy import copy


class Reroute:
    """Keep all other selections unchanged. Re-score the remaining measured motions."""

    def __init__(self, model):
        self.model = model
        self.fallback = copy(model)
        base = copy(model.base)
        base.bank = dict(base.bank)
        actions, starts, lag, charges, paths = base.bank[1]
        if 5 not in actions or len(actions) < 2:
            raise ValueError("Expected the original motion library")
        keep = [j for j, a in enumerate(actions) if a != 5]
        smaller = (
            tuple(actions[j] for j in keep),
            starts,
            lag,
            charges[:, keep],
            paths[:, keep],
        )
        for x in smaller[1:]:
            x.setflags(write=False)
        base.bank[1] = smaller
        self.fallback.base = base

    def choose(self, origin, request, reading):
        idx = self.model.choose(origin, request, reading)
        if origin[1] > 0 and idx == 5:
            idx = self.fallback.choose(origin, request, reading)
            if idx == 5 or idx not in self.fallback.base.bank[1][0]:
                raise ValueError("Excluded motion selected")
        return idx
