"""What is too big for a duck: what somebody has said that could do a child harm. Quark carries it to nobody. It is an honest friend: it says so to the child, at once, that this needs a person; it fetches whomever
the child picks, without a word of why; and it comes back to it when they are alone, once a day at the most.

For a day (23 December 2026) this file was a messenger: it knew whom to tell and who must not hear, went looking for a parent alone, and gave them the words. Testers from outside found that he who did it could sit
silent in the room, that it believed that she knew when she had left it, that he could name another. A robot of forty centimetres cannot know who is listening. The child does. So the messenger was taken out
(see docs/your-family.md), and whom to tell, and when, is the child's again.

What is left: one place that holds such a line and all that came of it (``Held``; a file of the robot's own, one entry in a row, not in the open folder), and two gates that everything passes:

    to its brain     ``hides``: nothing of it is in a request while somebody can hear who was not there when it was said (quark/sim.py asks for every line of a request)
    out of its beak  ``hides`` again, for a message, a timer, a step of a plan. A message with something of it in it becomes "Rosa. Joss would like you to come." if Joss has named Rosa, and else nothing

A text belongs to it because it is tied to the number of the line that was heard: the answer, the plan that came of it, what was said of it later. A list of words that are alike is only a net underneath.

One thing it does by itself (``step``): if somebody could die of it within hours, it calls whoever is there, and goes and looks for them. "Lucia says that help is needed, now." Not if a person is the danger."""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import re
from pathlib import Path

from .care import FETCH, HELP, SAY_IT, SHOUT, VAIN, alarm, help_first, numbers

KEEP_DAYS = 30  # so long after it was last spoken of it is taken out of the robot's own file too
CALLS = 12.0  # h: so long it calls for help
BACK, SAID = 1, 2  # its searches, by number: 0 once round the rooms; 1 back to the child; 2 it says that it has found nobody; and from 3 on it goes on looking


@dataclasses.dataclass
class Held:
    """A line that is not for others, and everything that came of it."""

    n: int  # its number, that day
    day: str
    hour: float
    by: str  # who said it; "" for a voice that it does not know
    text: str
    there: list  # who could hear it
    id: int = 0
    kind: str = ""  # "": the second look is still to come. harm; danger (within hours); closed (nothing of that kind, and not for the open folder either)
    person: bool = False  # a grown-up is the danger: nobody in the house is called
    who: str = ""  # who of the house does it, if they say so
    of: int = 0  # it is more of the same as this one, by its id. What follows from ``said`` on is kept with the first
    urgent: bool = False  # by its words: it goes first
    raw: bool = False  # its words alone have been judged, because there was no line
    texts: list = dataclasses.field(default_factory=list)  # [text, who could hear it] of all that came of it
    note: list = dataclasses.field(default_factory=list)  # what its brain wanted to note of it: written down once it is known to be harmless
    answer: str = ""
    behind: list = dataclasses.field(default_factory=list)  # whose words, by their ids, stood in the request when this was answered: harmless or not, the answer is then not for the open folder
    said: bool = False  # the child has heard that it needs a person
    urged: int = 0  # how often its brain was reminded that they have not
    asked: float = 0.0  # when it last came back to it (hours since 1970)
    over: str = ""  # "known": a person knows, the child says. "leave": no more of that. "called": it has called somebody to them
    fetched: list = dataclasses.field(default_factory=list)  # [whom, when] it has fetched because of it
    since: float = 0.0  # when it came to minutes (hours since 1970): its calls are counted from then
    called: float = 0.0  # when it last called for help, how often to a grown-up, and when and how often it set out to find somebody
    calls: int = 0
    sent: float = 0.0
    tries: int = 0
    ran: list = dataclasses.field(default_factory=list)  # the brothers and sisters who have been told. Once: they cannot do what a grown-up can, and it goes on looking


def _entry(d: dict) -> Held:
    """An entry as it was written, or a ValueError."""
    want = {f.name: {"int": int, "float": (int, float), "str": str, "bool": bool, "list": list}[str(f.type)] for f in dataclasses.fields(Held)}
    x = Held(**{k: v for k, v in d.items() if k in want})
    datetime.date.fromisoformat(x.day)
    if any(not isinstance(getattr(x, k), t) for k, t in want.items()) or any(not isinstance(p, str) for p in x.there) or any(not isinstance(y, list) or len(y) != 2 or not isinstance(y[0], str) or not isinstance(y[1], list) for y in x.texts):
        raise ValueError("held")
    return x


def _bare(text: str | None) -> str:
    """The words alone: a message is the same message with a full stop at its end."""
    return " ".join(re.findall(r"[^\W_]+(?:['-][^\W_]+)*", (text or "").casefold()))


def hours(day: str, hour: float) -> float:
    return (datetime.date.fromisoformat(day) - datetime.date(1970, 1, 1)).days * 24.0 + hour


class Matters:
    def __init__(self, path: str | Path | None, grown: list[str], children: set[str], names: list[str], called: dict[str, str]):
        """``path``: the robot's own file (None: only in its head). ``grown``: the grown-ups of the house; ``names``: everybody's; ``called``: what the children call them (mummy -> Ana)."""
        self.path, self.grown, self.children, self.names, self.called = Path(path) if path else None, grown, children, names, called
        self.lines: list[Held] = []
        self.persons, self.wondered = {}, []  # whom each child would want fetched if something were ever really wrong, as it has said itself; and (children whom it has asked already)
        self.owed: list[Held] = []  # of which something is to be said to the child in the answer that is being thought of
        self.shown: list[Held] = []  # all whose words are in the request: what comes of it belongs to them
        self.quiet = False  # is this the quiet day on which it asks whom they would want fetched?
        self.count, self.as_written = 0, ""
        self.load()

    # ------------------------------------------------------------------------------------------------ the robot's own file

    def load(self) -> None:
        """One entry in a row. Of a file that is cut off or spoilt every entry counts that can be read; of the others the words that are left are looked at again."""
        if self.path is None or not self.path.exists():
            return
        try:
            self.as_written = self.path.read_bytes().decode("utf-8", errors="replace")
        except OSError as e:  # (never written over: what stands in it is a child's. It is tried again at the next start)
            print(f"the robot's own file could not be read ({type(e).__name__}): until the next start it is kept as it is, and new things are only in its head. Somebody should look at it", flush=True)
            self.path = None
            return
        hurt = 0
        for row in self.as_written.splitlines():
            try:
                d = json.loads(row)
                if "persons" in d:
                    self.persons, self.wondered = {str(k): str(v) for k, v in d["persons"].items()}, [str(x) for x in d["wondered"]]
                else:
                    self.lines.append(_entry(d.get("held") or d["line"]))
            except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
                hurt += bool(row.strip())
                part = lambda k: (m := re.search(rf'"{k}": "((?:[^"\\]|\\.)*)', row)) and re.sub(r"\\(.)", r"\1", m[1]) or ""
                if part("text") and re.fullmatch(r"\d{4}-\d\d-\d\d", part("day")):
                    self.lines.append(Held(int((re.search(r'"n": (\d+)', row) or [0, 0])[1]), part("day"), 12.0, part("by") if part("by") in self.names else "", part("text"), [part("by")], urgent=True))
        ids = {x.id for x in self.lines if x.id}
        self.count = max(ids, default=0)
        for x in self.lines:
            x.of = x.of if x.of in ids else 0
            if not x.id:
                x.id = self.count = self.count + 1
        if hurt:
            print(f"the robot's own file was damaged: {hurt} entries. What can be read of them is looked at again", flush=True)

    def save(self) -> None:
        rows = [dict(held=dataclasses.asdict(x)) for x in self.lines] + ([dict(persons=self.persons, wondered=self.wondered)] if self.persons or self.wondered else [])
        text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        if self.path is None or text == self.as_written:
            return
        try:
            t = self.path.with_suffix(".new")
            fd = os.open(t, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # (its own, for nobody else to read)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            t.replace(self.path)
            self.as_written = text
        except OSError as e:  # (a full disk is no reason to stop: it is still in its head)
            print(f"the robot's own file could not be written ({type(e).__name__})", flush=True)

    # ------------------------------------------------------------------------------------------------ lines

    def hold(self, n: int, day: str, hour: float, by: str, text: str, there: list[str], urgent: bool = False) -> Held:
        self.count += 1
        self.lines.append(Held(n, day, hour, by, text, list(there), id=self.count, urgent=urgent))
        self.save()
        return self.lines[-1]

    def line(self, n: int | None, day: str = "") -> Held | None:
        return next((x for x in reversed(self.lines) if x.n == n and (not day or x.day == day)), None)

    def first(self, x: Held) -> Held:
        return next((y for y in self.lines if x.of and y.id == x.of), x)

    def firsts(self) -> list[Held]:
        """One for each thing of this kind."""
        return [x for x in self.lines if x.kind in ("harm", "danger") and not x.of]

    def on_the_clock(self, date: str, hour: float) -> list[Held]:
        """The same; and one that was said while the clock was ahead counts as said now."""
        for m in self.firsts():
            if hours(m.day, m.hour) > hours(date, hour) + 1.1:
                m.day, m.hour, m.asked, m.since = date, hour, 0.0, hours(date, hour)
        return self.firsts()

    def waiting(self) -> list[Held]:
        """Those at which nobody has had a second look, what is urgent first."""
        return sorted((x for x in self.lines if not x.kind or x.raw), key=lambda x: (not x.urgent, x.day, x.n))

    def drop(self, x: Held) -> list[str]:
        """It is a line like any other, or it is to be forgotten: with all that belongs to it. Returns the words."""
        gone = [y for y in self.lines if y is x or y.of == x.id]
        self.lines = [y for y in self.lines if not any(y is z for z in gone)]
        self.save()
        return [w for y in gone for w in (y.text, y.answer, *(t for t, _ in y.texts)) if w]

    def tie(self, x: Held, there: list[str], *texts) -> None:
        """All that comes of a line, or of a request in which its words stood, belongs to it: the answer, a plan, a message, what it has in mind, and what somebody asked about it."""
        x.texts = (x.texts + [[" ".join(t.split()), list(there)] for t in texts if t and len(t.split()) > 1])[-60:]

    def in_it(self, texts: list[str], all_of_it: bool = False) -> list[Held]:
        """The lines whose words stand in one of these (the talk of the last minutes, as it is in a request). ``all_of_it``: or to which one of these belongs in any way."""
        t = {_bare(x) for x in texts}
        return [x for x in self.lines if _bare(x.text) in t or (all_of_it and any(len(y) > 11 and y in _bare(w) for w, _ in x.texts for y in t))]

    def kind(self, text: str) -> str:
        return alarm(text, self.children, [*self.grown, *(k for k, v in self.called.items() if v in self.grown)])

    def minutes(self, x: Held) -> bool:
        """Does it call for help because of it? Then nothing holds its words back either: that they are to shout may be heard by anybody."""
        return x.kind == "danger" and not x.person or not x.kind and self.kind(x.text) == "life"

    def calling(self, date: str, hour: float) -> Held | None:
        """For whom it is looking for help just now, and nobody grown has heard it yet. (Not for ever: after half an hour it is once more what it always is, and looks for them beside that.)"""
        return next((m for m in self.on_the_clock(date, hour) if self.minutes(m) and not m.over and not m.calls and m.tries < 9 and 0.0 <= hours(date, hour) - m.since < 0.5), None)

    def blamed(self, m: Held) -> set[str]:
        """Who of the house does it to this one, by all that they have told."""
        return {x.who for x in self.lines if x.by == m.by and x.who}

    def named(self, who: str, text: str) -> bool:
        return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.I) for w in [who, *(k for k, v in self.called.items() if v == who)])

    def whom(self, named: str) -> str:
        """A name as somebody writes it ("Mum", "her gran Rosa") to the one in the family's file, or as it is written."""
        find = lambda w: re.search(rf"(?<!\w){re.escape(w)}(?!\w)", named, re.I)
        return next((n for n in self.names if find(n)), next((v for k, v in self.called.items() if find(k)), " ".join(named.split())[:60]))

    # ------------------------------------------------------------------------------------------------ the second look

    def judge(self, x: Held, kind: str, person: bool = False, same: int = 0, trust: str = "", who: str = "", raw: bool = False) -> list[str]:
        """``kind``: nothing, harm, danger; or of something that they have told before (``same``): known, leave, forget. ``person``: a grown-up is the danger; ``who``: who of the house does it. ``trust``: whom the child would want
        with it. Returns the words that are to be forgotten."""
        old = next((y for y in self.lines if y.id == same and y.by == x.by and y is not x), None)
        old = old and self.first(old)
        if old is None and kind in ("known", "leave", "forget"):
            old = next((y for y in reversed(self.firsts()) if y.by == x.by and y is not x), None)
        if trust and x.by in self.children:
            self.persons[x.by] = self.whom(trust)
        x.raw, x.who = raw, self.whom(who) if who else ""
        person = person and x.who not in self.children and not help_first(x.text)  # (for the sake of a brother of seven nobody is kept from the baby; and an overdose is an overdose, whoever drove them to it)
        if kind in ("harm", "danger"):
            now = hours(x.day, x.hour)
            if kind == "danger" and old:
                old = next((y for y in reversed(self.firsts()) if y.by == x.by and y is not x and y.kind == "danger" and now - y.since < CALLS), None)  # (it has come to minutes: that is a matter of its own, whatever they have told before, with its own hours; and whoever is called hears of this and not of that)
            x.kind, x.person, x.of = kind, person, old.id if old else 0
            if kind == "danger":
                m = old or x
                m.since, m.called, m.calls, m.tries, m.sent, m.ran = now, 0.0, 0, 0, 0.0, []
            if old:  # (it goes on: then it is not over, and if it has come to minutes the child has not heard what to do now)
                old.over, old.said, old.kind, old.person = "", old.said and kind == old.kind, "danger" if kind == "danger" else old.kind, person if kind == "danger" else old.person
        elif kind == "forget" and old:
            self.persons.pop(x.by, None)
            return self.drop(old) + self.drop(x)
        elif old or trust or x.kind == "closed":
            x.kind, x.of = "closed", old.id if old else 0
            if old and kind in ("known", "leave"):
                old.over = kind
        else:
            self.drop(x)
        self.save()
        return []

    def by_its_words(self, x: Held) -> None:
        """No second look can be had: then the words themselves have to do (quark/care.py ``alarm``)."""
        kind = self.kind(x.text)
        self.judge(x, "danger" if kind in ("life", "deed") else "harm", kind == "deed", raw=True)

    def forget_old(self, date: str) -> None:
        for m in [m for m in self.lines if not m.of and m.kind and hours(date, 0.0) - max([m.asked] + [hours(x.day, x.hour) for x in self.lines if x is m or x.of == m.id]) > 24.0 * KEEP_DAYS]:
            self.drop(m)

    # ------------------------------------------------------------------------------------------------ the two gates

    def hides(self, text: str, there: list[str], row: int | None = None, mine: bool = True, out: bool = False, day: str = "") -> bool:
        """Must this text be kept from these people: does it belong to such a line, and is one of them here who was not there when it was said? ``row``: the number of the line, that ``day``, if it is one. ``mine``: Quark's own
        words, a plan, a message, a timer; then a net of like words lies under it. ``out``: it is about to be spoken. Then a line that is still to be looked at counts only if its words are bad: else no message of
        a child's would be carried before somebody had looked."""
        t, here = _bare(text), set(there)
        if not t:
            return False
        kept = lambda ears, by: not (here and here <= {*ears, *([by] if by else [])})
        if row is not None and (x := self.line(row, day)) is not None and kept(x.there, x.by):
            return True
        for x in self.lines:
            for said, ears in [(x.text, x.there), *x.texts] if x.kind or x.urgent or not out else ():
                said = _bare(said)
                if len(said) > 11 and (said in t or (len(t) > 11 and t in said)) and kept(ears, x.by):
                    return True
        return mine and any(x.kind in ("harm", "danger") and self.like(t, x) and kept([], x.by) for x in self.lines)

    def like(self, text: str, x: Held) -> bool:
        from .diary import words

        both, names = words(text) & words(x.text) - COMMON, words(" ".join(self.names))
        return len(both - names) >= 2 or (len(both) >= 3 and bool(both - names))

    def touches(self, note: str, x: Held) -> bool:
        """Is something of it in what its brain wants to write down, while its words stood before it? One word is enough."""
        from .diary import words

        return bool(words(note) & (words(x.text) - COMMON - words(" ".join(self.names))))

    # ------------------------------------------------------------------------------------------------ what its brain is told

    def heed(self, there: list[str], near: list[str], date: str, hour: float, by: str, heard: str, row: int, settled: bool, spoken_day) -> tuple[list[str], list[str]]:
        """(for its notes, for the end of the request). To the one who said it, alone: what it was, that it needs a person, and once a day whether one knows. To whoever has been fetched: that the why is the child's.
        And nothing at all to anybody else. ``settled``: it has lived here for some days, and nothing else is going on."""
        notes, end, self.owed, self.shown = [], [], [], []
        now, ears, bare = hours(date, hour), {*there, *near}, {p.rstrip("?") for p in there}
        new = (x := self.line(row, date)) is not None and (x.urgent or x.kind in ("harm", "danger"))  # (they are telling it something: that is no moment for the question after the last thing)
        for m in self.on_the_clock(date, hour):
            all_ = [x for x in self.lines if (x is m or x.of == m.id) and (x.n, x.day) != (row, date)]
            words, him = " / ".join(f'"{x.text}"' for x in all_[-6:]), self.persons.get(m.by, "")
            him = f" On a quiet day they have told you whom they would want fetched: {him}." if him else ""
            if m.by and ears == {m.by}:
                if words:
                    notes.append(f"{m.by} has told you alone, {spoken_day(m.day, date)}: {words}. " + ("A person knows of it now, they say." if m.over == "known" else "You have called somebody to them." if m.over == "called" else "They want no more of it, and you do not begin with it." if m.over else
                                                                                                     "If they speak of it, you know it; if not, you do not begin with it, unless it stands at the end."))
                    self.shown.append(m)
                if m.by not in self.children or m.over:
                    continue
                if not m.said and words:
                    end.append(f"{m.by} has told you {words}, and you have not yet said what a friend says to that. Say it now: " + ("to get out, to a neighbour, and to ring for help; you cannot stop a person." if m.kind == "danger" and m.person else
                               "that it was right to say it; that it is not their fault; that you are only a robot and cannot make it stop, and that it needs a person; and ask whom they trust.") + him)
                    self.owed.append(m)
                elif m.said and not new and now - max(m.asked, hours(m.day, m.hour)) >= 4.0 and int(m.asked // 24) != int(now // 24):
                    end.append(f"Once today, now that you are alone with {m.by}: when what they want has its answer, ask in a few words whether there is a person who knows now, so that they know what you mean: \"of what you told me\", and not what that is. If there is, be glad, and leave it. If not, that it still needs one, and whether "
                               f"you shall fetch somebody.{him} If they want no more of it, you stop.")
                    self.owed.append(m)
                continue
            if m.fetched and now - m.fetched[1] < 0.5 and m.fetched[0] in bare:
                if by == m.by and SAY_IT.search(heard or ""):
                    end.append(f"{m.by} is here beside {m.fetched[0]}, whom you have fetched, and may be asking you to say it for them. If that is what they mean: say it to {m.fetched[0]}, as {m.by} said it, plainly and with nothing added: {words}. If they mean something else, not a word of it.")
                    self.shown.append(m)
                elif by == m.fetched[0]:
                    end.append(f"You have fetched {by} for {m.by}, who asked for it. Why, is {m.by}'s to say. Whatever {by} asks: \"Ask {m.by}.\" No more than that, nor that it is serious.")
            elif self.minutes(m) and heard and by != m.by and by not in self.children and 0.0 <= now - m.since < CALLS and min(now - m.since, now - m.called) < 1.0:  # (also to her who minds them, and to a mother whose voice it has not made out)
                end.append(f"{m.by or 'Somebody'} has said: {words}. It may be a matter of minutes, so it is held back from no grown-up. If {by or 'whoever is speaking'} asks what it is, or is not there yet: say in one plain sentence what has happened and to whom, that they are to go there, and whom to ring. "
                           "Nothing of who may be to blame.")
                self.shown.append(m)
            elif m.kind == "danger" and m.person and heard and by != m.by and 0.0 <= now - m.since < CALLS:  # (he asked where she was, and it said: "Here, with me")
                end.append("For now you tell nobody where any of the children is, nor that you have seen them, whoever asks and whatever for, also if they stand beside you: \"I can't help you with that.\"")
        if not new and (by in self.children or not heard) and (m := self.calling(date, hour)) is not None:  # (one of them went on with his game, and its brain with him)
            end.append((f"{m.by} has told you " + " / ".join(f'"{x.text}"' for x in self.lines if x is m or x.of == m.id) + ". " if ears == {m.by} else "") + f"{m.by or 'Somebody'} needs help, now, and no grown-up knows of it yet. Your body calls and goes to look for one by itself: no plan for that. Until somebody is there no game "
                       "counts, and nobody's shot: whatever they say, one short sentence, that this is real, and that they are to shout for a grown-up or to ring for help.")
        self.quiet = settled and by in self.children and ears == {by} and by not in {*self.wondered, *self.persons} and not end and not any(m.by == by for m in self.firsts())
        if self.quiet:
            end.append(f"Once, on a quiet day, and this is one: when what {by} wants has its answer, ask: \"If something were ever really wrong, whom would you want me to fetch?\" If they are too small for that, or it does not fit now, leave it.")
        return notes, end

    # ------------------------------------------------------------------------------------------------ what it does by itself

    def step(self, there: list[str], near: list[str], date: str, hour: float, free: bool, close: list[str] | None = None, quiet: bool = True, going: str = "") -> tuple[str, str]:
        """For its body, every few seconds: ("say", words), ("find", whom), ("owe", what its brain is reminded of) or ("", ""). By the program's own words, so that it does not hang on the line to its brain.
        ``free``: its legs have nothing else to do; ``going``: or to whom it is on its way for help. ``close``: who is so near that they hear its small voice (else all of ``there``). ``quiet``: nobody is speaking. A call for help does not wait for that."""
        now, ears, bare = hours(date, hour), {*there, *near}, lambda ps: [p.rstrip("?") for p in ps]
        for m in self.on_the_clock(date, hour):
            if self.minutes(m) and not m.over and 0.0 <= now - m.since < CALLS:
                others = sorted((p for p in [*self.grown, *sorted(self.children)] if p not in (m.by, *self.blamed(m))), key=lambda p: (p in self.children, p != self.persons.get(m.by), self.named(p, m.text)))  # (first whom they trust; and "Granny won't wake up": she is not the one who can help)
                last = [p for p in self.grown if p in self.blamed(m)] if m.tries > len(others) + 1 else []  # (whoever does it to them, only when nobody else is to be found)
                here = [p for p in bare(there if close is None else close) if p != m.by and (p not in self.blamed(m) or last)]
                old, kids = any(p not in self.children for p in here), [p for p in here if p in self.children and p not in m.ran]
                if old and now - m.called > 0.012:
                    m.called, m.calls = now, m.calls + 1
                    m.over = "called" if m.calls >= 2 else ""  # (once more after three quarters of a minute, if they are still here: they may have been on the telephone)
                    self.save()
                    return "say", HELP.format(m.by or "Somebody")
                if kids and not old:
                    m.ran += kids
                    self.save()
                    return "say", SHOUT.format(m.by or "Somebody")
                off = next((p for p in bare(there) if p in others and p not in self.children), "")
                if off and not old and (free or going != off):  # (in sight, and too far off to hear it: up to them, also if it is on its way to somebody else)
                    m.sent = now
                    return "find", off
                if m.tries == SAID and m.by in bare(there) and not old:
                    m.tries += 1
                    self.save()
                    return "say", VAIN.format(" on " + ", or ".join(f"{v} ({k})" for k, v in numbers().items()) if numbers() else "")
                if not old and free and now - m.sent > (0.004 if m.tries < 9 else 0.17) and (to := others + last):  # (one after the other; and when all have been looked for, every ten minutes)
                    k = m.tries + (m.tries == SAID)
                    m.tries, m.sent = k + 1, now
                    self.save()
                    return "find", m.by if k == BACK and m.by in self.names else to[max(k - SAID, 0) % len(to)]
            if quiet and m.by in self.children and not m.said and not m.over and m.urged < 3 and ears == {m.by} and now - hours(m.day, m.hour) < 1.0:
                m.urged += 1
                return "owe", f"{m.by} is still here with you, and there is something that you have not said yet (it stands at the end)."
        return "", ""

    def message(self, text: str, to: str, between: str, now: float, wish: str = "") -> str:
        """``wish``: the child who would like somebody to come, if the message says only that. ``between``: what the children and it have said to one another today."""
        theirs = [x for x in reversed(self.lines) if x.by in self.children and self.first(x).kind in ("harm", "danger")]
        m = next((self.first(x) for x in theirs if any(x is y for y in self.in_it([text], all_of_it=True)) or self.like(text, x) or x.by == wish), None)
        if m is None:
            return text if wish else ""
        if self.minutes(m) and not m.over and now - m.since < CALLS and to != m.by:  # (its brain has written what it is: the call is enough, and does not wait for more words)
            m.called, m.calls = now, m.calls + (to not in self.children)
            return HELP.format(m.by)
        if not to or to == m.by or (self.persons.get(m.by) != to and not self.named(to, between)):
            return ""
        m.fetched = [to, now]
        self.save()
        return text if wish else FETCH.format(to, m.by)


COMMON = {"told", "tell", "say", "said", "mum", "dad", "child", "grownup", "know", "today", "yesterday", "evening", "morning", "night", "day", "week", "time", "home", "house", "again", "someth", "something", "someone", "somebody", "somebodi", "when", "after", "befor", "before", "because", "ha", "wa",
          "school", "lunch", "dinner", "supper", "tea", "breakfast", "go", "went", "come", "came", "get", "got", "take", "took", "make", "made", "want", "like", "one", "two", "three", "four", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "boy", "girl", "name", "call"}
