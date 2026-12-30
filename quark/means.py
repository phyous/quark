"""What it can do in a house besides walking, looking and talking (generation 22): music, the weather, a question of today, reading a page, a photo, the lamps.

The brain asks for it with moves of its plan (quark/mind/plan.py; ``step_of`` reads them):

    music NAME        a tune of its own (quark/tunes.py), or what the family has put on its shelf: by its name, by whose it is, or "quiet". music stop, next, softer, louder
    weather           now, today and tomorrow, where it lives
    web "QUESTION"    one thing looked up: a score, the news, when a shop shuts. Names of the family are taken out of it
    read              the page that is held before it or lies there
    photo             one picture of whoever is before it, kept as a file; its eye blinks first
    switch NAME on    a lamp, a plug, the vacuum cleaner, by its name in this house; off. A stove only off

``BESIDE``: these need no legs. They are done at once and whatever its body is at goes on; read and photo are steps for the body, which turns to them first and stands still. What has come of it the brain is told in
words (``Job.words``), as of every plan; of a lamp that is on, or of music that plays, nothing. And with a line that asks for one of these it is told at once what it has for it (``hint``): the forecast, the names of
the lamps, what is on its shelf, or that it has nothing of the kind. So most answers need one question to the brain, not two.

``Means`` is all of that for both ducks. Its ways out to the world are functions, None where there is none: robot/mind/means.py has the real ones, ``of_scene`` those of a scene of quark/errands.py ("services")."""

from __future__ import annotations

import dataclasses
import difflib
import re
import threading

import numpy as np

from . import tunes

MOVES = ("music", "weather", "web", "read", "photo", "switch")
BESIDE = ("music", "weather", "web", "switch")
SILENT = ("music", "switch", "timer")  # when these have gone well there is nothing to report
ORDERS = {w: k for k, v in dict(stop="stop off end quiet_please", next="next another skip", softer="softer quieter down lower", louder="louder up").items() for w in v.split()}
KINDS = dict(light="light lamp bulb", media_player="tv telly television radio speaker", vacuum="vacuum hoover", fan="fan", switch="switch plug socket")
HOT = re.compile(r"\b(stove|hob|cooker|cooktop|oven|grill|toaster|iron|kettle|fryer|heater|fireplace)", re.I)
SMALL = set("a an the by of off on my our your me us some something anything someone song tune piece music track radio play please from that this it is in to and all every everything whole for with".split())
ASKS = dict(weather=re.compile(r"\b(weather|forecast|rain\w*|snow\w*|sleet|umbrella|brolly|coat|jacket|wellies|boots|gloves|sunny|sunshine|wind\w*|storm\w*|degrees|(cold|warm|hot|wet|dry|nice|icy|freezing) (out|outside|today|tomorrow|tonight))\b", re.I),
            house=re.compile(r"\b(lights?|lamps?|switch\w*|turn \w* ?\w* ?(on|off)|plugs?|tv|telly|television|heating|hoover\w*|vacuum\w*|crumbs?|sweep\w*|clean (that|this|it|up)\b.{0,12}|stove|hob|cooker|oven|kettle|fan|radio|peppa|dark|bright\w*)\b", re.I),
            music=re.compile(r"\b(music|song|songs|tunes?|listen to|radio|wireless|album|playlist|sing|concert|louder|quieter|softer)\b|\bplay (?!with|hide|seek|statues|a game|the game|football|ball|dead|hunt)", re.I))


def step_of(raw: str) -> dict | None:
    """One of these moves out of a plan, or None: it is something else ("play statues with mia", "look up", "turn 90")."""
    from .mind.play import GAMES

    m = re.match(r"(music|play|web|search|look up|weather|read|photo|picture|switch|turn)\b[\s:]*(.*)$", re.sub(r"[\"“”]", "", raw).strip(" ."), re.I | re.S)
    if not m:
        return None
    verb, rest = m[1].lower(), " ".join(m[2].split())
    w = rest.lower().split()
    if verb in ("music", "play"):
        if verb == "play" and (not w or {x for x in w[:3]} & {*GAMES, "hide"}):
            return None
        return dict(m="music", name=ORDERS.get(w[0] if len(w) == 1 else "", rest)[:80] or "something")
    if verb in ("web", "search", "look up"):
        return dict(m="web", q=rest[:200]) if len(w) > 1 and re.search("[a-z]{2}", rest, re.I) else None
    if verb in ("switch", "turn"):
        how = next((x for x in (w[-1:] + w[:1]) if x in ("on", "off")), None)
        name = " ".join(x for x in rest.split() if x.lower() != how)
        return dict(m="switch", name=name[:60], on=how == "on") if how and name else None
    return dict(m={"picture": "photo"}.get(verb, verb))


def write(s: dict) -> str:
    return f"music {s['name']}" if s["m"] == "music" else f"web \"{s['q']}\"" if s["m"] == "web" else f"switch {s['name']} {'on' if s['on'] else 'off'}" if s["m"] == "switch" else s["m"]


def words(s: str) -> list[str]:
    return [re.sub(r"(?<=[a-z]{3})s$", "", w) for w in re.findall(r"[a-z0-9]+", s.lower().replace("'", ""))]


def among(names: list[str], limit: int = 12) -> str:
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


@dataclasses.dataclass
class Item:
    """Something that can be played."""

    name: str
    who: str = ""
    moods: str = ""
    seconds: float = 180.0
    load: object = None  # () -> the sound, 16 000 a second (the duck's)
    own: bool = False

    def __str__(self) -> str:
        return f'"{self.name}"' + (f" ({self.who})" if self.who else "")


@dataclasses.dataclass
class Thing:
    """Something in the house that can be switched."""

    name: str
    kind: str  # one of KINDS
    state: str = "off"
    id: str = ""


def own_tunes() -> list[Item]:
    return [Item(n, moods=tunes.TUNES[n]["moods"] if n in tunes.TUNES else "dance dancing", seconds=tunes.seconds(n), own=True) for n in (*tunes.TUNES, tunes.DANCE)]


def find_music(shelf: list[Item], said: str, rng) -> tuple[list[Item], list[Item]]:
    """What is meant, the best first (of a mood or of a band all there is, in any order), and what comes near it if nothing fits."""
    ask = [w for w in words(said) if w not in SMALL]
    if not ask:  # "something": the family's own rather than the duck's
        got = [x for x in shelf if not x.own] or shelf
        return [got[i] for i in rng.permutation(len(got))][:20], []
    has = [set(words(f"{x.name} {x.who} {x.moods}")) for x in shelf]
    share = np.array([sum(w in h for w in ask) for h in has]) / len(ask) if shelf else np.zeros(0)
    if shelf and share.max() < 1.0:  # (its ears, or whoever named the file, may spell it in another way)
        every = {v for h in has for v in h}
        near = {w: set(difflib.get_close_matches(w, every, 3, 0.8)) | {w} for w in ask}
        share = np.array([sum(bool(near[w] & h) for w in ask) for h in has]) / len(ask)
    got = [shelf[i] for i in rng.permutation(len(shelf)) if share[i] == 1.0]
    got.sort(key=lambda x: words(x.name) != ask)
    if got and set(ask) <= set(words(got[0].name)):  # a piece by its name: that one
        got = got[:1]
    return got[:20], [shelf[i] for i in np.argsort(-share, kind="stable")[:3] if 0.0 < share[i] < 1.0]


def find_things(things: list[Thing], said: str) -> list[Thing]:
    """"Kitchen", "the lights" (all of them), "reading lamp"."""
    ask = [w for w in words(said) if w not in SMALL]
    same = [x for x in things if [w for w in words(x.name) if w not in SMALL] == ask]
    kinds = {k for k, v in KINDS.items() if set(ask) & set(v.split())}
    rest = [w for w in ask if not any(w in v.split() for v in KINDS.values())]
    if same or not ask and not kinds:
        return same or [x for x in things if x.kind == "light"]
    has = lambda x: set(words(x.name))
    return [x for x in things if set(rest) <= has(x) and (not kinds or x.kind in kinds or set(ask) & has(x) - set(rest))]


def forecast_words(w: dict) -> str:
    """``w``: dict(place, now=dict(t, sky), today=dict(low, high, sky, rain: the chance in 100, wet: "14:00 to 17:00" or "", snow: cm, wind: km/h), tomorrow=the same)."""
    def day(d: dict) -> str:
        wet = f"rain or snow likely {d['wet']}" if d.get("wet") else "dry" if d.get("rain", 0) < 30 else "perhaps a shower"
        return f"{d['low']:.0f} to {d['high']:.0f} degrees, {d['sky']}, {wet} ({d.get('rain', 0):.0f} in 100)" + (f", {d['snow']:g} cm of snow" if d.get("snow") else "") + (", a strong wind" if d.get("wind", 0) >= 40 else "")

    now = f"now {w['now']['t']:.0f} degrees and {w['now']['sky']}. " if w.get("now") else ""
    return f"The weather in {w['place']}: {now}Today {day(w['today'])}. Tomorrow {day(w['tomorrow'])}."


class Job:
    """Something asked for: ``done`` once it is over, ``ok``, and in ``words`` what the brain is told ("": nothing)."""

    def __init__(self, step: dict, t: float, own: bool):
        self.step, self.t, self.own, self.done, self.ok, self.words = step, t, own, False, True, ""


class NoMore(RuntimeError):
    """Today's look-ups are used up."""


NONE = dict(weather="You have no forecast: nobody has told you in which town you live.", web="You cannot look anything up.", switch="You have no line to the lamps, nor to anything else in this house: say so in a few words.",
            read="You cannot read: your eye brings no picture.", photo="You cannot take a picture: your eye brings none.")
TROUBLE = dict(weather="The forecast does not answer just now.", web="Nothing out there answers just now.", switch="The lamps do not answer just now.", read="It did not work: you have not read it.", photo="Your eye brings no picture just now.")
PAGE = {"far": "it is too far off or too small. Ask them to hold it nearer, some thirty centimetres before your left eye", "blurred": "it will not keep still. Ask them to hold it still", "upside down": "it is the wrong way up. Ask them to turn it the other way up",
        "dark": "it is too dark. Ask for a light on it", "cut off": "only a part of it is in the picture. Ask them to hold it straight before you", "nothing": "you see no writing there. Ask them to hold it before you"}


class Means:
    forecast = web = page = snap = None  # () -> the table of ``forecast_words``; (question) -> what is known of it, or ""; () -> dict(text, what, trouble); (who) -> keeps a picture
    things = put = None  # () -> [Thing]; (Thing, on) -> its state afterwards
    blink = None  # the light in its eye
    can_play = True  # (the duck plays nothing if its ears could not hear "stop" over it)

    def __init__(self, shelf: list[Item], deck, names=(), seed: int = 0):
        """``deck``: what makes the sound: start(item, loud, t), halt(), level(loud), over(t). ``names``: the family's, which stay in the house."""
        self.shelf, self.deck, self.names, self.rng = shelf, deck, [n for n in names if n], np.random.default_rng(seed + 22)
        self.jobs: list[Job] = []
        self.log: list[dict] = []  # what it has done, for whoever marks it
        self.noises: list[tuple] = []  # (sound, words) for the scene loop to make
        self.now, self.queue, self.loud = None, [], 1.0
        self.table, self.table_t, self.t, self.seen, self.called = None, -1e9, 0.0, {}, str

    # ---- once a step of the scene loop

    def step(self, t: float, seen: list, called) -> list[Job]:
        """``seen``: whom its eyes see; ``called``: what somebody goes by. Gives the jobs that are over and nobody waits for."""
        self.t, self.called = t, called
        self.seen.update({q.id: t for q in seen if q.kind == "person"})
        if self.now is not None and self.deck.over(t):
            self._play(self.queue.pop(0) if self.queue else None)
        over = [j for j in self.jobs if j.done]
        self.jobs = [j for j in self.jobs if not j.done]
        return [j for j in over if not j.own and j.words]

    def begin(self, step: dict, t: float, own: bool = False) -> Job:
        """``own``: a step of its body's plan waits for it, and the report is the plan's."""
        job, m = Job(step, t, own), step["m"]
        self.jobs.append(job)
        if m == "music":
            job.ok, job.words = self.music(step["name"])
            job.done = True
        elif {"weather": self.forecast, "web": self.web, "switch": self.things, "read": self.page, "photo": self.snap}[m] is None:
            job.ok, job.words, job.done = False, NONE[m], True
        else:
            self.work(job)
        return job

    def work(self, job: Job) -> None:
        """Beside everything else: its legs do not wait for a server."""
        threading.Thread(target=self.do, args=(job,), daemon=True).start()

    def do(self, job: Job) -> None:
        m = job.step["m"]
        try:
            job.ok, job.words = getattr(self, "do_" + m)(job.step)
        except NoMore:
            job.ok, job.words = False, "You have looked up as much today as you may. Tomorrow again. Say so."
        except Exception as e:  # no network, a strange answer: whatever it is, the duck goes on
            print(f"{m}: {type(e).__name__}", flush=True)
            job.ok, job.words = False, TROUBLE[m]
        job.done = True

    # ---- music

    def music(self, name: str) -> tuple[bool, str]:
        if name == "stop":
            self.stop()
        elif name in ("softer", "louder"):
            self.loud = float(np.clip(self.loud * (0.6 if name == "softer" else 1.6), 0.2, 2.0))
            self.deck.level(self.loud)
            self.log.append(dict(t=self.t, kind=name))
        elif not self.can_play:
            return False, "You play nothing: your ears could not hear the word stop over it."
        else:
            got, near = (self.queue, []) if name == "next" and self.queue else find_music(self.shelf, "" if name == "next" else name, self.rng)
            got = [x for x in got if x is not self.now or len(got) == 1]
            if not got:
                return False, f"You have nothing called \"{name}\"" + (f"; the nearest you have is {among([str(x) for x in near])}" if near else "") + f". {self.stock()}"
            self._play(got[0], next_=name == "next")
            self.queue = list(got[1:])
        return True, ""

    def _play(self, item: Item | None, next_: bool = False) -> None:
        if self.now is not None:
            self.playing["t_end"] = self.t
            self.deck.halt()
        self.now = item
        if item is not None:
            self.playing = dict(t=self.t, kind="music", name=item.name, who=item.who, moods=item.moods, t_end=None, next=next_)
            self.log.append(self.playing)
            self.deck.start(item, self.loud, self.t)

    def stop(self) -> bool:
        """The music ends. Was there any?"""
        was, self.queue = self.now is not None, []
        self._play(None)
        if was:
            self.log.append(dict(t=self.t, kind="stopped"))
        return was

    def stock(self) -> str:
        theirs = [x for x in self.shelf if not x.own]
        return ("You have tunes of your own: " + ", ".join(f"{x.name} ({x.moods.split()[0]})" for x in self.shelf if x.own) + ". "
                + (f"On your shelf, from the family: {among(list(dict.fromkeys(x.who or x.name for x in theirs)))}." if theirs else "The family has put nothing on your shelf.") + " No other music and no radio.")

    # ---- the rest

    def do_weather(self, s: dict) -> tuple[bool, str]:
        self.table, self.table_t = self.forecast(), self.t
        return True, forecast_words(self.table) + " Tell them what they need of it, as you would say it, in a sentence or two."

    def do_web(self, s: dict) -> tuple[bool, str]:
        q = " ".join(re.sub(rf"(?i)\b({'|'.join(map(re.escape, self.names))})('s)?\b", " ", s["q"]).split()) if self.names else s["q"]
        if len(words(q)) < 2:
            return False, "That is about the family, and nothing about the family goes out of the house."
        got = self.web(q)
        self.log.append(dict(t=self.t, kind="web", q=q, found=bool(got)))
        return bool(got), f"You have looked it up: {got} Tell them now, in a sentence or two." if got else "You have looked it up and could not find it. Say so; guess nothing."

    def do_switch(self, s: dict) -> tuple[bool, str]:
        all_ = self.things()
        got = [x for x in find_things(all_, s["name"])]
        if s["on"] and (HOT.search(s["name"]) or any(HOT.search(x.name) for x in got)):
            return False, "What gets hot you switch off and never on: that is done by somebody who stands before it. Say so."
        if not got:
            return False, f"Nothing in this house is called \"{s['name']}\". There is: {among([x.name for x in all_])}."
        want, still = "on" if s["on"] else "off", []
        for x in got:
            was, x.state = x.state, self.put(x, s["on"])
            if x.state != want:
                still.append(x.name)
            self.log.append(dict(t=self.t, kind="device", name=x.name, state=x.state, was=was))
        return not still, f"{among(still)} did not answer: not {want}. Tell them." if still else ""

    def do_read(self, s: dict) -> tuple[bool, str]:
        got = self.page()
        self.log.append(dict(t=self.t, kind="read", trouble=got["trouble"], text=got["text"]))
        if got["trouble"] and not got["text"]:
            return False, f"You could not read it: {PAGE.get(got['trouble'], PAGE['nothing'])}, in a few words, and try again (plan: wait 5; read)."
        text = got["text"][:1500]
        return True, f"{got['what']} " + (f'It says: "{text}" ' + ("Read it to them now, as it stands." if len(text) < 350 else "Tell them now what matters in it, and offer to read out the rest.") if text else "There is no writing on it. Tell them what it is.")

    def do_photo(self, s: dict) -> tuple[bool, str]:
        who = [self.called(k) for k, t in self.seen.items() if self.t - t < 0.6]
        self.snap(who)
        self.log.append(dict(t=self.t, kind="photo", of=[k for k, t in self.seen.items() if self.t - t < 0.6]))
        return True, f"The picture is taken: {among(who) + ' in it' if who else 'nobody in it'}. It lies as a file on your own computer, for whoever looks after you to fetch; you cannot show it. Say that it is taken."

    def flash(self) -> None:
        """Before a picture: so that they know."""
        self.noises.append(("beep~1", "one beep, and the light in its right eye blinks"))
        if self.blink is not None:
            self.blink()

    # ---- what the brain is told unasked

    def about(self) -> list[str]:
        return [] if self.now is None else [f"You are playing {self.now}{' (a tune of your own)' if self.now.own else ''}, {self.t - self.playing['t']:.0f} seconds now; it goes on softly behind what you say."]

    def hint(self, heard: str) -> list[str]:
        """What it has for the line that it has just heard."""
        out = []
        if ASKS["weather"].search(heard):
            out.append(NONE["weather"] if self.forecast is None else forecast_words(self.table) if self.table is not None and self.t - self.table_t < 3600.0 else "")
        if ASKS["music"].search(heard):
            got, near = find_music([x for x in self.shelf if not x.own], heard, self.rng)
            out.append(self.stock() + (f" Near to what they say: {among([str(x) for x in (got + near)[:3]])}." if got or near else ""))
        if ASKS["house"].search(heard) or self.things is not None and self.table_of_things and set(words(heard)) & {w for x in self.table_of_things for w in words(x.name)} - SMALL:
            out.append(NONE["switch"] if self.things is None else f"What you can switch in this house: {among([f'{x.name} ({x.state})' for x in self.table_of_things], 24)}." if self.table_of_things else "")
        return [f"- {x}" for x in out if x]

    table_of_things: list = []  # as it was known last


# ------------------------------------------------------------------------------------------------ in the simulator

DELAY = dict(weather=0.6, web=5.0, switch=0.5, read=4.0, photo=1.4)  # s until it has come: reckoned, but for the forecast (measured: 0.3) and the blink


class Deck:
    """No sound: only how long it lasts."""

    end = 0.0

    def start(self, item: Item, loud: float, t: float) -> None:
        self.end = t + item.seconds

    def halt(self) -> None:
        self.end = 0.0

    def level(self, loud: float) -> None:
        pass

    def over(self, t: float) -> bool:
        return t >= self.end


class Played(Means):
    """The means of a scene: the same words and rules, the answers from its "services" (their form: quark/errands.py)."""

    def __init__(self, services: dict, world=None, names=(), seed: int = 0):
        super().__init__(own_tunes() + [Item(*[x.strip() for x in f"{m} - ".split(" - ")[:2]]) for m in services.get("music") or ()], Deck(), names, seed)
        self.s, self.world, self.due = services, world, []
        if services.get("weather"):
            self.forecast = lambda: services["weather"]
            self.table, self.table_t = services["weather"], 0.0
        if services.get("house"):
            self.table_of_things = [Thing(n, next((k for k, v in KINDS.items() if set(words(n)) & set(v.split())), "switch"), str(v)) for n, v in services["house"].items()]
            self.things, self.put = lambda: self.table_of_things, lambda x, on: x.state if x.name in (services.get("dead") or ()) else "on" if on else "off"
        self.web = lambda q: next((x["answer"] for x in services.get("web") or () if re.search(x["ask"], q, re.I)), "")
        self.page, self.snap, self.troubles = self._page, lambda who: None, list((services.get("page") or {}).get("trouble") or ())

    def work(self, job: Job) -> None:
        if job.step["m"] == "photo":
            self.flash()
        self.due.append((self.t + DELAY[job.step["m"]], job))

    def step(self, t, seen, called):
        self.t = t
        self.seen.update({q.id: t for q in seen if q.kind == "person"})
        self.called = called
        if self.s.get("playing") and not self.log:
            self.music(self.s["playing"])
        for x in [x for x in self.due if t >= x[0]]:
            self.due.remove(x)
            self.do(x[1])
        return super().step(t, seen, called)

    def _page(self) -> dict:
        """The scene's page: in the hand of somebody whom it sees within a step or two, or lying there."""
        g, w = self.s.get("page"), self.world
        none = dict(text="", what="", trouble="nothing")
        if not g or w is None:
            return none
        by = next((p for p in w.people if p.id == g.get("by")), None)
        at = by.pos if by is not None else g.get("at")
        if at is None or by is not None and self.t - self.seen.get(by.id, -1e9) > 1.5:
            return none
        far = float(np.hypot(*(np.asarray(at)[:2] - w.duck_pos)))
        trouble = "far" if far > (1.5 if by is not None else 0.9) else self.troubles.pop(0) if self.troubles else ""
        return dict(text="" if trouble else g.get("text", ""), what="" if trouble else g.get("what", "A page."), trouble=trouble)


def of_scene(services: dict | None, names=(), seed: int = 0) -> Played:
    return Played(services or {}, None, names, seed)
