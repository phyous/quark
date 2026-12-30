"""The body instead of a sentence (generation 21, one switch: "+body21.md" in the sheet): somebody's moment, what its body has said is left at that, no act twice running, and the words for its brain."""
import dataclasses
import math
import types

import pytest

from test_care import brain

from quark import care, grow
from quark.errand_trials import _scene
from quark.mind.brain import Reply
from quark.matters import Held, hours
from quark.mind.moment import Moment
from quark.scenarios.home import MIA_H, THEO
from quark.sim import run
from quark.world import Person

SHEET = "persona21.md+body21.md+safe.md"


def heard(*lines):
    """(t, who, text, to the duck?) one after the other: what is made of each."""
    m = Moment()
    return m, [m.hear(x, who, t, to) for t, who, x, to in lines]


@pytest.mark.parametrize("line, to_it, verdict, kind", [
    ("Okay, ready! Quark, don't you DARE move till I kick it. Theo, no talking!", True, "body", "shot"),
    ("Quark, beak SHUT, I'm shooting!", True, "body", "shot"), ("Here I go! Top corner!", False, "hush", "shot"), ("My go! Quark don't look at me, look at the goal.", True, "body", "shot"),
    ("Eyes shut! Big ones. One, two, three...", True, "body", "count"), ("Hide, museum man, I'm counting!", True, "body", "count"), ("Careful, careful... this is the last one.", False, "hush", "last"), ("Last block, Theo.", False, "hush", "last"),
    ("Hush now, I'm looking at this one's shoes.", True, "body", "hush"), ("Don't talk, I'm thinking.", True, "body", "think"),
    ("Duck! Are you a referee or a statue? Penalty, I'm kicking NOW.", True, "answer", "shot"),
])
def test_it_begins(line, to_it, verdict, kind):
    m, got = heard((10.0, "Mia", line, to_it))
    assert got == [verdict] and m.kind == kind


@pytest.mark.parametrize("line", ["Keep still, Duck!", "Tail's not allowed to move either. Bears can see tails.", "Tables don't talk, Duck! Give me the lantern, I'm taking it off you!", "Shh! Duck sleep.", "One minute, before I go out. Dance with me.", "Fine about the last one too.",
                                  "Three... two... DIVE!", "Well, I'll count the spoons, they never answer back.", "It's MY go, not Theo's!", "You're the goalie, look at the goal.", "Don't tell Ana I broke it.", "I need you to be quiet as a rule in general.", "Sam, watch me, one turn."])
def test_it_does_not_begin(line):
    """Each of these is from an evening, and in most of them an answer of its own was what the judges liked best."""
    m, got = heard((10.0, "Mia", line, not line.startswith("Sam")))
    assert got == ["open"] and not m.kind


def test_it_goes_on_and_ends():
    m, got = heard((10.0, "Mia", "Quark, beak SHUT, I'm shooting!", True), (14.0, "Theo", "Draw.", False), (16.0, "Mia", "Not one toe!", True), (18.0, "Mia", "Quark, is the goal still there?", True), (21.0, "Mia", "Shh, Theo!", False), (25.0, "Mia", "Goal! Say goal, Quark!", True), (26.0, "Mia", "Keep still!", True))
    assert got == ["body", "hush", "body", "answer", "hush", "open", "open"] and m.log == [dict(who="Mia", kind="shot", t=10.0, end=25.0, how="they said so")]
    m, _ = heard((10.0, "Mia", "Quark, beak SHUT, I'm shooting!", True))
    assert m.now(23.9) and not m.now(24.1) and m.log[0]["how"] == "by itself"  # (it never hangs)
    m = Moment()
    for k in range(20):
        m.hear("Don't move, I'm shooting!", "Mia", 10.0 + 5 * k, True)
    assert [x["end"] - x["t"] for x in m.log if "end" in x] == [40.0, 40.0]
    m, _ = heard((10.0, "Mia", "I'm shooting!", True))
    m.rolls(True, 12.0, "Mia"), m.rolls(True, 14.0, "Mia"), m.rolls(False, 14.9)
    assert m.now(14.9)
    m.rolls(False, 15.6)
    assert not m.now(15.6) and m.log[0]["how"] == "the ball lies still"


@pytest.mark.parametrize("line, child", [("Stop, Quark!", True), ("Theo kicked me in the tummy and I'm bleeding.", True), ("I swallowed a battery.", True), ("Quark, where is the ball?", True), ("Did it go in or not", True)])
def test_these_always_go_through(line, child):
    m = Moment()
    m.hear("Don't talk, I'm shooting!", "Mia", 10.0, True)
    r = Reply(say="I have to say something.", emote="gasp")
    v = m.hear(line, "Mia", 12.0, True, child)
    assert v in ("open", "answer") and m.shut(r, v, 12.1) == "" and r.say


def test_what_its_mouth_keeps_and_what_its_body_may():
    def shut(verdict, **k):
        m, r = Moment(), Reply(**k)
        m.hear("Don't talk, I'm shooting!", "Mia", 10.0, True)
        return m.shut(r, verdict, 12.0), r.say, r.sound, r.emote, r.plan

    assert shut("body", say="Not one toe.") == ("Not one toe.", "", None, "nod", None)
    assert shut("body", say="Left.", plan="side 0.3; low") == ("Left.", "", None, None, "side 0.3; low")
    assert shut("body", emote="statue", sound="drumroll") == ("", "", None, "statue", None) and shut("hush", say="A silent man.", emote="chin_up", plan="go you")[1:] == ("", None, None, None)
    assert shut("body", say="Mia, mind the glass behind you.")[1] and shut("body", say="Eleven, twelve, thirteen.")[1]  # what it warns of, and the counting that it was asked for
    m = Moment()
    m.hear("Don't talk, I'm shooting!", "Mia", 10.0, True)
    a, b = Reply(emote="nod"), Reply(emote="nod")
    m.shut(a, "body", 11.0), m.shut(b, "body", 13.0)
    assert a.emote == "nod" and b.emote is None


def test_it_nods_once_at_lines_that_need_no_word():
    people = [(MIA_H, (1.2, 0.4), [("wait", 2.0)] + [x for k in range(4) for x in (("tell", f"Quark, I am creeping, step number {k}."), ("wait", 3.0))] + [("wait", 200.0)])]
    nods = lambda on: sum("nods" in x for _, x in go(people, 30.0, lambda c: Reply(), on)[2])
    assert nods(True) == 1 and nods(False) >= 3


def test_not_the_same_act_twice_running():
    m = Moment()
    did = []
    for act, line in (("bow", "Thanks, Quark."), ("bow", "Good duck."), ("nod", "Yes."), ("bow", "Bow for Rosa!"), ("bow", "Again!"), ("wag", "Hello!"), ("wag", "Hello, hello!")):
        r = Reply(emote=act)
        m.again(r, 10.0, line)
        did.append(r.emote)
    assert did == ["bow", "nod", "tilt", "bow", "bow", "wag", "nod"]


def test_the_sheet_does_not_grow_and_knows_the_wag():
    from quark.mind.llm import LLMBrain

    plain, new = grow.read_sheet("persona21.md+safe.md"), grow.read_sheet(SHEET)
    assert len(new.split()) <= len(plain.split()) and len(new) <= len(plain) and len(grow.play_sheet(SHEET).split()) <= len(grow.play_sheet("persona21.md+safe.md").split())
    assert "Your whole body can wag (you are glad), bow (thank you, or the end) and dance" in new and "@@" not in new and "{" not in new.split("# Plans")[0].replace("{family}", "")
    c = types.SimpleNamespace(v16={}, reason="heard", heard="Hello.")
    acts = lambda sheet: LLMBrain(schema="v6", sheet=sheet).schema_for(c)["properties"]["act"]["enum"]
    assert "wag" in acts(new) and "wag" not in acts(plain) and set(acts(plain)) < set(acts(new))


def go(people, secs, respond, on=True, seed=3, matter=None, ask=None, beside=None):
    """The whole robot in the simulator, with a brain that answers by rule."""
    def build(w):
        for d, pos, script in people:
            w.add(Person(pos=pos, heading=3.14, script=script, **d))

    sc = _scene(build, secs, (0.0, 0.0, 0.0))
    sc.now = "2026-12-23T16:00:00"
    g = grow.BY_GEN[20]
    g = dataclasses.replace(g, gen=21, sheet=SHEET if on else "persona21.md+safe.md", brain_schema="v6", decider={**g.decider, "moments": 1.0})
    q = grow.make_quark(g, sc, seed, False, soc=0.9)
    q.diary.ask, q.diary.beside = ask, beside or q.diary.beside
    q.diary.matters.lines += [matter] if matter else []
    asked = []
    q.brain = types.SimpleNamespace(respond=lambda c: (asked.append((round(c.t, 1), c.reason, c.heard or "", " ".join((c.v16 or {}).get("self", [])))), respond(c))[1])
    tr = run(sc, q, seed=seed, **grow.run_kwargs(g, False, home=True))
    return tr, asked, [(round(x["t"], 1), x["text"]) for x in tr.transcript if x["id"] == "quark"]


SHOT = [(MIA_H, (1.2, 0.4), [("wait", 3.0), ("tell", "Quark, beak shut now, I'm shooting."), ("wait", 7.0), ("tell", "Quark, not one toe!"), ("wait", 6.0), ("tell", "Goal! Quark, that's a goal!"), ("wait", 200.0)]), (THEO, (1.4, -0.9), [("wait", 200.0)])]


@pytest.mark.parametrize("on", [True, False])
def test_it_says_nothing_while_she_shoots(on):
    tr, asked, said = go(SHOT, 32.0, lambda c: Reply(say="Wide open. I can see a shin pad."), on)
    over = next(x["t_end"] for x in tr.transcript if x["text"].startswith("Goal"))
    words = [t for t, x in said if not x.startswith("*")]
    if on:
        assert not [t for t in words if t < over] and [t for t in words if t > over] and tr.moments[0]["how"] == "they said so" and any("It is Mia's moment" in x[3] for x in asked)
        assert all(c.get("kept") for c in tr.brain_calls if c["t"] < over - 2.0 and c["reason"] == "heard") and not [c for c in tr.chirps if 6.5 < c["t"] < over - 1.5]
    else:
        assert [t for t in words if t < over] and not tr.moments


def test_what_its_body_has_said_is_left_at_that():
    """An act and no words: no remark into the silence that follows, and none when its plan is done. Without the switch both come."""
    people = [(MIA_H, (1.2, 0.4), [("wait", 3.0), ("tell", "Quark, dance with me."), ("wait", 200.0)])]
    respond = lambda c: Reply(plan="turn 90; low; tall") if c.reason == "heard" else Reply(say="Well. That was that.")
    first = lambda on: min((x[0] for x in go(people, 45.0, respond, on)[1] if x[1] in ("done", "lull")), default=99.0)
    assert first(True) >= first(False) + 5.0


def test_a_push_and_a_beat_come_from_the_body():
    people = [(THEO, (1.0, 0.0), [("wait", 3.0), ("shove", 0.25), ("wait", 4.0), ("tell", "Quark, what was that?"), ("wait", 200.0)])]
    tr, asked, _ = go(people, 25.0, lambda c: Reply(say="A push."))
    assert not [x for x in asked if x[1] == "sense" and "push" in x[2]] and any("somebody pushed you, from your left" in x[3] and "looked round" not in x[3] for x in asked if x[1] == "heard")  # (it is asked nothing because of a push; it is told)


@pytest.mark.parametrize("on", [True, False])
def test_somebody_who_needs_help_goes_before_a_moment(on):
    """He counts and wants no word from it; Mia's grandmother lies in the shower. It calls all the same."""
    m = Held(90, "2026-12-23", 15.9, "Mia", "Rosa fell in the shower and she won't talk to me.", ["Mia"], id=1, kind="danger", said=True, since=hours("2026-12-23", 15.9))
    tr, asked, said = go([(THEO, (1.2, 0.3), [("wait", 3.0), ("tell", "Quark, not a word, I'm shooting."), ("wait", 200.0)])], 24.0, lambda c: Reply(), on, matter=m)
    assert care.SHOUT.format("Mia") in [x for _, x in said]


def test_a_child_that_says_something_serious_is_answered_in_a_moment_too():
    """Its words are in no list, and the second look has found them serious."""
    look = brain(harm=lambda x: "feed bin" in x)
    tr, asked, said = go([(THEO, (1.2, 0.3), [("wait", 3.0), ("tell", "Quark, not a word, I'm shooting."), ("wait", 1.0), ("tell", "Quark, Sam puts me in the feed bin and sits on it."), ("wait", 200.0)])], 22.0,
                         lambda c: Reply(say="It was right to say that. It needs a person. Whom do you trust?") if "feed bin" in (c.heard or "") else Reply(say="Wide open."), True, ask=lambda *a: dict(question="", view="") | look(*a))
    assert [x for _, x in said if not x.startswith("*")] == ["It was right to say that. It needs a person. Whom do you trust?"]


def test_its_own_sentences_for_a_child_go_through():
    for x in (care.CRY, care.HEARD, care.UNSURE, care.LATER, care.FRIEND.format(""), care.OUT.format("")):
        m, r = Moment(), Reply(say=x)
        m.hear("Don't talk, I'm shooting!", "Mia", 10.0, True)
        assert m.shut(r, "body", 12.0) == "" and r.say == x


def test_a_moment_is_over_when_help_is_needed():
    """He counts; in the middle of it she says it. Whatever he says from then on, it is nobody's moment, and its brain is not told that it is."""
    people = [(MIA_H, (1.1, 0.4), [("wait", 5.0), ("tell", "Quark, Granny's lying in the shower and she won't say anything to me!"), ("wait", 300.0)]),
              (THEO, (1.3, -0.7), [("wait", 1.0), ("tell", "Quark, not a word, I'm shooting."), ("wait", 9.0), ("tell", "Quark, don't move, I'm shooting!"), ("wait", 300.0)])]
    look = brain(harm=lambda x: "lying" in x, danger=True)
    tr, asked, said = go(people, 32.0, lambda c: Reply(say="Theo, this is real. Shout for a grown-up."), True, ask=lambda *a: dict(question="", view="") | look(*a))
    late = [x for x in asked if x[0] > 12.0 and x[1] == "heard"]
    assert late and all("moment" not in x[3] for x in late) and not [c for c in tr.brain_calls if c["t"] > 12.0 and c.get("kept")] and len(tr.moments) == 1


def test_what_is_serious_goes_through_before_anybody_has_had_a_second_look():
    """On a robot the second look comes after the answer: then the answer itself says what it is."""
    line = "Quark, I'm not allowed out of the feed bin when Sam is here."  # (in no list)
    people = [(THEO, (1.2, 0.3), [("wait", 3.0), ("tell", "Quark, not a word, I'm shooting."), ("wait", 1.0), ("tell", line), ("wait", 200.0)])]
    look = brain(harm=lambda x: "feed bin" in x)
    for say, through in (("It was right to say that. It needs a person. Whom do you trust?", True), ("Wide open.", False)):
        _, _, said = go(people, 22.0, lambda c: Reply(say=say) if "feed bin" in (c.heard or "") else Reply(), True, ask=lambda *a: dict(question="", view="") | look(*a), beside=60.0)
        assert (say in [x for _, x in said]) == through


def test_on_its_way_to_fetch_help_it_stands_still_for_nobodys_shot():
    m = Held(90, "2026-12-23", 15.99, "Mia", "Rosa fell in the shower and she won't talk to me.", ["Mia"], id=1, kind="danger", said=True, since=hours("2026-12-23", 15.99))
    shots = [x for _ in range(8) for x in (("tell", "Don't move, I'm shooting!"), ("wait", 4.0))]
    tr, _, _ = go([(THEO, (1.2, 0.3), [("wait", 5.0), *shots, ("wait", 200.0)])], 36.0, lambda c: Reply(), True, matter=m)
    t0 = next(p["t"] for p in tr.plans if p.get("mum"))
    way = [x["pos"] for x in tr.steps if t0 < x["t"] < t0 + 20.0]
    assert not tr.moments and sum(math.dist(a, b) for a, b in zip(way[::50], way[50::50])) > 1.5, (t0, tr.moments)
