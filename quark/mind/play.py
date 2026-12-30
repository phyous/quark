"""Games that it plays through with its body, from the first call to who has won (generation 20).

    play statues with mia        it turns its back and counts, they creep up; it turns round, and whoever is still moving goes back
    play hunt with mia           it has thought of a thing in the room; they walk, it says warmer and colder until they stand by it
    play hunt with mia toy_box   the same, and what is to be found is at a place somebody has told it (a treasure hunt)
    play seek with mia           she hides, it counts to ten with its face to the wall and goes round the hiding places

(The other way round, with it hiding, was built and is left out: it noticed that it had been found in 7 of 20 games.)

Until generation 19 it talked of games and played none: a game wants an answer within half a second (that foot moved), and the brain needs two
or three. So the body takes the turns, watches, counts, and calls out who has moved, and tells the brain how the game stands
(``note``); the talking is the brain's. (At first the body talked as well: "Warm. Colder. Warm. Hot.", every three seconds and always right. Ten
judges of ten preferred generation 19, which had no idea where the child was, and played: "Warm! Oh, that's been stuck in me all morning.")
Everything a game goes by is what the robot sees and the map that it has.

A game is one step of a plan (quark/mind/plan.py: ``play``). It ends with somebody having won or given up, or because nobody plays, and the brain is
told how it went, in plain words."""

from __future__ import annotations

import math

import numpy as np

from ..senses import wrap

GAMES = dict(statues="statues", footsteps="statues", grandmother="statues", freeze="statues", hunt="hunt", treasure="hunt", warmer="hunt", hotcold="hunt", seek="seek")
LONGEST = 240.0  # s
AT_IT = 0.75  # m: whoever has come this near has reached it
STATUE = dict(looks=3.6, first=0.45, sure=0.20, rounds=9, idle=3)  # s it looks round for; s after its face is on them before a movement counts, and for how long they have to move; rounds at the most; rounds with nobody taking part
HUNT = dict(every=7.0, step=0.40, found=0.70, quiet=16.0)
SEEK = dict(look=2.2, near=0.95)
HIDES = ("sofa", "counter", "dining_table", "bookshelf", "toy_box")  # what a person can be behind, under or beside

SAY = {
    "rules": ("Start over there. I turn my back, you creep up. When I say duck, be a statue.", "Right back to the wall. You creep, I count. When I say duck, nobody moves."),
    "back": ("One, two, three. Duck.", "One. Two. Duck.", "One, two. Duck.", "One. Two. Three, four. Duck.", "One. Duck.", "One, two. Three. Four. Duck."),
    "caught": ("{n}. You moved. Back to the start.", "I saw that, {n}. Back you go.", "{n}. That was a step.", "Back to the start, {n}. You were still walking.", "{n}. Moving."),
    "count": ("One. Two. Three. Four. Five.", "Six. Seven. Eight. Nine. Ten. Coming."),
}


class Game:
    """One game. ``step`` is called at every step of the decider while the plan stands at it; it sets the choice, and ends the step through ``run.over``."""

    def __init__(self, name: str, who: str | None, at: str | None, d, run, t: float):
        self.name, self.who, self.at = name, who, at
        self.t0, self.phase, self.since = t, "begin", t
        self.rng = np.random.default_rng(int(d.back_rng.integers(1 << 31)))
        self.used: list[str] = []
        self.said_t = -9.0
        self.speaking = False
        self.rounds = self.idle = 0
        self.caught: dict[str, int] = {}
        self.away = False  # its face is turned to the wall, or its back to them
        self.start_yaw = d.yaw
        self.memo: dict = {}
        self.told = len(run.opening.split()) >= 7  # the brain has just said what is to be played: then the rules are not said twice
        self.wait = t + (1.0 if run.opening else 0.0)  # and it says it first
        run.opening = ""

    # ---- helpers

    def called(self, d, run, k) -> str:
        return run.called(d, k)

    def say(self, run, t: float, what: str, **words) -> None:
        """One of the few lines that belong to the game, and not the one it said last."""
        lines = [x for x in SAY[what] if x not in self.used[-3:]] or list(SAY[what])
        line = lines[int(self.rng.integers(len(lines)))] if what != "count" else words.pop("line")
        self.used.append(line)
        self.tell(run, t, line.format(**words) if words else line)

    def tell(self, run, t: float, text: str) -> None:
        text = text[0].upper() + text[1:]
        run.events.append(dict(type="say", t=t, id=run.number, i=run.steps[run.i][1][0], text=text))
        self.said_t, self.speaking = t, True

    @staticmethod
    def note(run, t: float, text: str) -> None:
        """How the game stands, for the brain, which says what there is to say."""
        run.events.append(dict(type="game", t=t, text=text))

    def to(self, phase: str, t: float) -> None:
        self.phase, self.since = phase, t

    def players(self, d, t: float, lately: float = 1.0) -> list:
        """Whoever it plays with and anybody else who has come near; not somebody at the far end of the room with a pan to stir."""
        return [k for k in d.tracks.values() if k.kind == "person" and t - k.seen_t < lately and k.id not in ("tv",) and float(np.hypot(*(k.pos - d.pos))) < (5.0 if k.id == self.who or self.who is None else 2.2)]

    def them(self, d, run):
        return d.tracks.get(self.who) if self.who else None

    def status(self, d, run, t: float) -> str:
        """What the brain is told while the game is on."""
        k = self.them(d, run)
        who = self.called(d, run, k) if k is not None else "them"
        far = f", {float(np.hypot(*(k.pos - d.pos))):.1f} m from you" if k is not None and t - k.seen_t < 3.0 else ", not in view"
        what = dict(statues=f"statues with {who}: you turn your back and count, they creep up, and whoever moves when you look round goes back. Round {self.rounds}"
                            + (f"; caught so far: {', '.join(f'{n} {c} times' if c > 1 else n for n, c in self.caught.items())}" if self.caught else ""),
                    hunt=f"warmer and colder with {who}. What is to be found is at {self.memo.get('name', 'a thing in the room')} (never say it, however they beg). {self.stands(d, who)}",
                    seek=f"hide and seek: {who} has hidden, and you are looking")[self.name]
        return (f"You are in the middle of a game, {t - self.t0:.0f} seconds in: {what}{far}. Your body does the turning, the counting and the looking; the talking is yours. Take what they give you and build on it, tease, hold back a little; "
                "goal keep, plan empty, and it goes on. goal free ends it, if they have had enough.")

    def stands(self, d, who: str) -> str:
        """In a hunt: how near they are, and nearer or further than when it last spoke."""
        k = self.tracks_of(d)
        if k is None or self.name != "hunt" or "at" not in self.memo:
            return ""
        gap, last = float(self._gap(d, k.pos)), self.memo.get("last")
        how = "" if last is None or abs(gap - last) < 0.25 else f", nearer than before ({last:.1f} m): warmer" if gap < last else f", further than before ({last:.1f} m): colder"
        return f"{who} is {gap:.1f} m from it now{how}." + (" That is hot." if gap < 1.0 else "")

    def tracks_of(self, d):
        return d.tracks.get(self.who) if self.who else None

    def step(self, run, d, p, c) -> None:
        t = p.t
        c.mode = "doing"
        if self.speaking and t - self.said_t > 0.3 and not p.self_speaking:
            self.speaking = False
        self.away = False
        if t < self.wait or (self.phase == "begin" and p.self_speaking):
            k = self.them(d, run)
            c.attend = k.id if k is not None else None
            return
        if t - self.t0 > LONGEST:
            return self.end(run, d, t, "It went on for four minutes, and you stopped it there.")
        getattr(self, self.name)(run, d, p, c)

    def end(self, run, d, t: float, words: str, ok: bool = True) -> None:
        d.low = 0.0
        run.game = None
        run.over(d, t, ok, "" if ok else "nobody", words)

    def turn_to(self, d, c, way: float, near: float = 0.15) -> bool:
        err = wrap(way - d.yaw)
        if abs(err) < near:
            return True
        c.drive = (0.0, d.skills.spin(d, err), 0.0)
        return False

    # ---- statues

    def statues(self, run, d, p, c) -> None:
        t = p.t
        k = self.them(d, run)
        if self.phase == "begin" and not self.rounds and "rules" not in self.memo:
            if k is not None:
                c.attend = k.id
            if not p.self_speaking:
                self.memo["rules"] = True
                if not self.told:
                    self.say(run, t, "rules")
                self.to("off", t)
            return
        if self.phase == "off":  # they go to where they start from
            seen = self.players(d, t, 1.0)
            if seen:
                c.attend = min(seen, key=lambda q: float(np.hypot(*(q.pos - d.pos)))).id
            if not self.speaking and t - self.since > 2.0 and (t - self.since > 9.0 or (seen and all(float(np.hypot(*(q.pos - d.pos))) > 1.9 and not q.moving for q in seen))):
                self.to("begin", t)
            return
        if self.phase == "begin":  # its back to them
            seen = self.players(d, t, 4.0)
            at = k.pos if k is not None else np.mean([q.pos for q in seen], axis=0) if seen else d.pos + np.array([math.cos(d.yaw), math.sin(d.yaw)])
            self.memo["way"] = math.atan2(*(at - d.pos)[::-1])
            self.memo["far"] = {q.id: float(np.hypot(*(q.pos - d.pos))) for q in seen}
            self.rounds += 1
            self.to("away", t)
        if self.phase == "away":
            self.away = True
            back = self.memo["way"] + math.pi
            c.gaze_point = np.array([d.pos[0] + 1.2 * math.cos(back), d.pos[1] + 1.2 * math.sin(back), 0.25])
            if self.turn_to(d, c, back, 0.35) and not p.self_speaking:
                self.say(run, t, "back")
                self.to("count", t)
            return
        if self.phase == "count":
            self.away = True
            a = d.yaw
            c.gaze_point = np.array([d.pos[0] + 1.2 * math.cos(a), d.pos[1] + 1.2 * math.sin(a), 0.25])
            if not self.speaking and t - self.since > 1.0:
                self.memo["moved"], self.memo["on"] = {}, {}
                self.to("look", t)
            return
        # looking round: the head is there first, then the body
        way = self.memo["way"]
        near = self.players(d, t, 0.4)
        here = [q for q in near if float(np.hypot(*(q.pos - d.pos))) < AT_IT]
        left = [q for q in near if q not in here]
        target = max(left, key=lambda q: -self.memo["on"].get(q.id, (0.0, 0.0))[0]) if left else here[0] if here else None
        if target is not None:
            c.attend = target.id
        else:
            a = way + 0.5 * math.sin(2.0 * (t - self.since))
            c.gaze_point = np.array([d.pos[0] + 2 * math.cos(a), d.pos[1] + 2 * math.sin(a), 0.9])
        facing = self.turn_to(d, c, way, 0.45)
        if self.phase == "look":
            slow = abs(float(d._cmd[2])) < 0.35
            for q in near:  # whom it sees moving, with its own head still
                on, moved = self.memo["on"].get(q.id, (0.0, 0.0))
                if slow:
                    self.memo["on"][q.id] = (on + 0.02, moved + 0.02 if q.moving and on > STATUE["first"] else max(moved - 0.005, 0.0))
                    if self.memo["on"][q.id][1] > STATUE["sure"] and q.id not in self.memo["moved"]:
                        self.memo["moved"][q.id] = t
            if here and facing:
                n = self.called(d, run, here[0])
                return self.end(run, d, t, f"You played statues, {self.rounds} round{'s' if self.rounds > 1 else ''}, and {n} has reached you and has won: right in front of you. {self._score()}")
            if self.memo["moved"] and not p.self_speaking and facing:
                q = d.tracks[next(iter(self.memo["moved"]))]
                n = self.called(d, run, q)
                self.caught[n] = self.caught.get(n, 0) + 1
                self.idle = 0
                self.say(run, t, "caught", n=n)
                self.to("back", t)
                return
            if facing and t - self.since > STATUE["looks"] + 1.5:
                now = {q.id: float(np.hypot(*(q.pos - d.pos))) for q in near}
                closer = [i for i, m in now.items() if self.memo["far"].get(i, m) - m > 0.25]
                self.idle = 0 if closer else self.idle + 1
                if self.idle >= STATUE["idle"]:
                    return self.end(run, d, t, f"You played statues, but nobody has crept up on you for {self.idle} rounds, so you have stopped.", ok=False)
                self.to("back", t)
                return
        if self.phase == "back" and not self.speaking and t - self.since > 2.6:  # (time to walk back)
            if self.rounds >= STATUE["rounds"]:
                return self.end(run, d, t, f"You played {self.rounds} rounds of statues and nobody reached you: you have won. {self._score()}")
            self.to("begin", t)

    def _score(self) -> str:
        return "You caught " + ", ".join(f"{n} {'once' if c == 1 else 'twice' if c == 2 else f'{c} times'}" for n, c in self.caught.items()) + "." if self.caught else "You caught nobody."

    # ---- warmer and colder

    def hunt(self, run, d, p, c) -> None:
        t = p.t
        k = self.them(d, run)
        if self.phase == "begin":
            if k is None or t - k.seen_t > 6.0:
                near = self.players(d, t, 2.0)
                if not near:
                    return self.end(run, d, t, "There was nobody in view to play with.", ok=False)
                k = min(near, key=lambda q: float(np.hypot(*(q.pos - d.pos))))
                self.who = k.id
            spot = self._secret(run, d, k, t)
            if spot is None:
                return self.end(run, d, t, "You could think of nothing in this room to be found.", ok=False)
            self.memo.update(at=spot[0], name=spot[1], best=9.0, last=None, call=t, still=t)
            self.to("play", t)
            return
        seen = k is not None and t - k.seen_t < 1.5
        if k is not None:
            c.attend = k.id
            self.turn_to(d, c, math.atan2(*(k.pos - d.pos)[::-1]), 0.5)
        if not seen:  # out of its eyes: round it goes till it has them again
            if t - (k.seen_t if k is not None else self.t0) > 2.5:
                a = d.yaw + 0.5
                c.attend, c.gaze_point = None, np.array([d.pos[0] + 2 * math.cos(a), d.pos[1] + 2 * math.sin(a), 0.8])
                c.drive = (0.0, 0.9, 0.0)
            if t - (k.seen_t if k is not None else self.t0) > 25.0:
                return self.end(run, d, t, f"They have gone, and have not found it (it was {self.memo['name']}).", ok=False)
            return
        gap = float(self._gap(d, k.pos))
        if self.memo["last"] is None:
            self.memo["last"] = gap
        if k.moving:
            self.memo["still"] = t
        n = self.called(d, run, k)
        if gap < HUNT["found"] and not k.moving and t - self.memo["still"] > 1.5:
            return self.end(run, d, t, f"{n} stands right by it now, after {t - self.t0:.0f} seconds: {self.memo['name']}. " + ("What is hidden there they have to find themselves: how to look, high or low or round the side, but not what it is and not whose doing."
                                                                                                                        if self.at else "That was it: they have found it."))
        if p.self_speaking:  # (it has just been told how they stand: from here on)
            self.memo.update(last=gap, call=t)
        elif t - self.memo["call"] > HUNT["every"] and abs(self.memo["last"] - gap) > HUNT["step"]:
            self.note(run, t, self.stands(d, n))
            self.memo["call"] = t
        elif t - self.memo["call"] > HUNT["quiet"]:
            self.memo["hints"] = self.memo.get("hints", 0) + 1
            if self.memo["hints"] > 4:
                return self.end(run, d, t, f"They have stopped looking. It was {self.memo['name']}; you have not told them.", ok=False)
            self.note(run, t, f"{n} has got no further for a while. {self.stands(d, n)}")
            self.memo["call"] = t

    def _secret(self, run, d, k, t: float):
        """What is to be found: where somebody told it, or a thing of the room that they are not standing by."""
        if self.at:
            a = run.resolve(d, self.at)
            if a is not None:
                self.memo["track"] = a.track
                return a.at, a.name
        ok = [q for q in d.tracks.values() if q.kind == "obstacle" and q.size in HIDES + ("dock", "front_door", "goal") and q.size != "stairs_up"]
        far = [q for q in ok if 1.3 < float(np.hypot(*(d.skills.nearest(q, k.pos) - k.pos))) < 4.5]
        if not far:
            return None
        q = far[int(self.rng.integers(len(far)))]
        self.memo["track"] = q
        return d.skills.middle(q), d.skills.name(d, q)

    def _gap(self, d, at) -> float:
        q = self.memo.get("track")
        return float(np.hypot(*((d.skills.nearest(q, at) if q is not None else self.memo["at"]) - at)))

    # ---- hide and seek: it looks

    def seek(self, run, d, p, c) -> None:
        t = p.t
        if self.phase == "begin":
            k = self.them(d, run)
            at = k.pos if k is not None else d.pos + np.array([math.cos(d.yaw), math.sin(d.yaw)])
            self.memo["way"] = math.atan2(*(d.pos - at)[::-1])
            self.to("turn", t)
        if self.phase in ("turn", "one", "two"):  # its face to the wall and down; it does not look
            self.away = True
            a = self.memo["way"]
            c.gaze_point = np.array([d.pos[0] + 0.5 * math.cos(a), d.pos[1] + 0.5 * math.sin(a), 0.0])
            d.low = 1.0
            if self.phase == "turn" and self.turn_to(d, c, a, 0.35) and not p.self_speaking:
                self.say(run, t, "count", line=SAY["count"][0])
                self.to("one", t)
            elif self.phase == "one" and not self.speaking and t - self.since > 4.5:
                self.say(run, t, "count", line=SAY["count"][1])
                self.to("two", t)
            elif self.phase == "two" and not self.speaking and t - self.since > 1.0:
                d.low = 0.0
                self.memo.update(todo=self._places(run, d, t), seen=set(), looked=[])
                self.to("walk", t)
            return
        got = [q for q in self.players(d, t, 0.25) if self.who in (None, q.id)]
        if got:
            self.memo["got"] = got[0].id
            self.to("go", t) if self.phase != "go" else None
        if self.phase == "go":
            k = d.tracks[self.memo["got"]]
            v = d.pos - k.pos
            gap = float(np.hypot(*v))
            c.attend = k.id
            if gap < SEEK["near"] or run._walk(d, p, c, k.pos + v / max(gap, 0.01) * (SEEK["near"] - 0.15), 0.12) or t - self.since > 30.0:
                n = self.called(d, run, k)
                return self.end(run, d, t, f"You played hide and seek: you counted, looked in {len(self.memo['looked'])} place{'s' if len(self.memo['looked']) != 1 else ''}"
                                f"{' (' + ', '.join(self.memo['looked'][:5]) + ')' if self.memo['looked'] else ''} and have found {n} {run.near(d, k.pos)}, after {t - self.t0:.0f} seconds. They are in front of you.")
            return
        if self.phase == "walk":
            if not self.memo["todo"]:
                return self.end(run, d, t, f"You played hide and seek, looked in {len(self.memo['looked'])} places and did not find them. You have to give up, and call them out.")
            spot, name = self.memo["todo"][0]
            if run._walk(d, p, c, spot, 0.20):
                self.to("peer", t)
            elif run.route is None and t - self.since > 4.0 or t - self.since > 40.0:
                self.memo["todo"].pop(0)
                self.to("walk", t)
            if run.game is None:
                return
            a = d.yaw + 0.7 * math.sin(2.2 * (t - self.since))
            c.gaze_point = np.array([d.pos[0] + 1.5 * math.cos(a), d.pos[1] + 1.5 * math.sin(a), 0.45])
            return
        if self.phase == "peer":  # round it, and into it: its head goes from side to side
            spot, name = self.memo["todo"][0]
            at = self.memo["at"][name]
            way = math.atan2(*(at - d.pos)[::-1])
            self.turn_to(d, c, way, 0.4)
            a = way + 1.0 * math.sin(2 * math.pi * (t - self.since) / SEEK["look"])
            c.gaze_point = np.array([d.pos[0] + 1.0 * math.cos(a), d.pos[1] + 1.0 * math.sin(a), 0.4])
            if t - self.since > SEEK["look"] + 0.6:
                self.memo["looked"].append(name)
                self.memo["todo"].pop(0)
                rest = self.memo["todo"]
                here = d.pos.copy()
                rest.sort(key=lambda x: float(np.hypot(*(x[0] - here))))
                if self.memo["todo"]:
                    self.note(run, t, f"You have looked {name}: nobody. You are on your way to look {self.memo['todo'][0][1]}. (They can hear you.)")
                run.route = None
                self.to("walk", t)

    def _places(self, run, d, t: float) -> list:
        """The places where a person can hide, as it knows them from its map, the nearest first; two sides of the big ones."""
        out, self.memo["at"] = [], {}
        g = d.skills.ground(d, t, people=False)
        far = g.far(d.pos)
        for k in d.tracks.values():
            if k.kind != "obstacle" or k.size not in HIDES or not (k.box or k.size == "dining_table"):
                continue
            mid, half = d.skills.middle(k), np.asarray(d.skills.shape(k)) if k.solid else np.array([0.55, 0.4])
            word = {"dining_table": "under", "counter": "behind"}.get(k.size, "by")
            for u in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = mid + np.array(u) * (half + 0.40)
                ok = np.isfinite(far) & (g.spare > 0.08)
                i = int(np.argmin(np.hypot(*(g.at - q).T) + np.where(ok, 0.0, 50.0)))
                if float(np.hypot(*(g.at[i] - q))) < 0.35 and all(float(np.hypot(*(g.at[i] - x[0]))) > 0.9 for x in out):
                    name = f"{word} {d.skills.name(d, k)}"
                    if name in self.memo["at"]:
                        name = f"at the other end of {d.skills.name(d, k)}"
                    if name in self.memo["at"]:
                        continue
                    self.memo["at"][name] = mid
                    out.append((g.at[i].copy(), name))
        out.sort(key=lambda x: float(np.hypot(*(x[0] - d.pos))))
        return out
