"""Generation 22: music, the weather, a question of today, a page, a photo, the lamps, in the simulator, with a brain that says what it is told to say.

    uv run pytest -q tests/test_means.py
"""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QUARK_NEXT", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from quark import grow, means as M  # noqa: E402
from quark.errands import Marks, numbers, record, scene  # noqa: E402
from quark.mind import plan as P  # noqa: E402
from quark.mind.brain import Reply  # noqa: E402

DAY = dict(low=3, high=6, sky="drizzle", rain=95, wet="14:00 to 17:00")
SERVICES = dict(weather=dict(place="Oslo", now=dict(t=5, sky="grey"), today=DAY, tomorrow=dict(low=-4, high=-1, sky="snow", rain=80, wet="8:00 to 12:00", snow=6)),
                web=[dict(ask="liverpool", answer="Liverpool beat Everton 2-1 at Anfield last night (bbc.co.uk).", fact=r"(two|2).{0,5}(one|1)")],
                page=dict(by="rosa", what="A letter from the surgery.", text="Your appointment is on Monday the 4th at ten.", fact="(monday|4th|fourth)"),
                house={"Kitchen lights": "on", "Reading lamp": "on", "Stove": "on", "Television": "off"}, music=["Mad World - Tears for Fears", "Bad Habits - Ed Sheeran"])


@pytest.mark.parametrize("text, steps", [
    ("music something quiet; stay", [dict(m="music", name="something quiet"), dict(m="stay")]),
    ('play "Mad World"', [dict(m="music", name="Mad World")]),
    ("music stop", [dict(m="music", name="stop")]),
    ("music quieter", [dict(m="music", name="softer")]),
    ("play statues with mia", [dict(m="play", name="statues", p="mia")]),
    ("weather tomorrow", [dict(m="weather")]),
    ('web "Liverpool; the score last night"', [dict(m="web", q="Liverpool; the score last night")]),
    ("look up", [dict(m="look", p="up")]),
    ("look up when the library shuts", [dict(m="web", q="when the library shuts")]),
    ("switch kitchen lights off", [dict(m="switch", name="kitchen lights", on=False)]),
    ("turn 90; turn off the lamp", [dict(m="turn", deg=90), dict(m="switch", name="the lamp", on=False)]),
    ("go rosa close; read; photo", [dict(m="go", p="rosa", close=True), dict(m="read"), dict(m="photo")]),
])
def test_its_moves(text, steps):
    got = P.parse(text, strict=True, means=True)
    assert got["steps"] == steps and not got["bad"]
    assert P.parse(P.write(got["steps"]), strict=True, means=True)["steps"] == steps
    if any(s["m"] in M.MOVES for s in steps):  # to the generations before it these words are nothing
        assert not any(s["m"] in M.MOVES for s in P.parse(text, strict=True)["steps"])


def test_what_is_meant():
    import numpy as np

    rng, shelf = np.random.default_rng(0), M.of_scene(SERVICES).shelf
    find = lambda s: [x.name for x in M.find_music(shelf, s, rng)[0]]
    assert find("Mad World by Tears for Fears") == ["Mad World"] == find("mad worlds") and find("something quiet") == ["Under the Sofa"]
    assert find("the Beatles") == [] and set(find("music")) == {"Mad World", "Bad Habits"} and find("something by Ed Sheeren") == ["Bad Habits"]
    things = M.of_scene(SERVICES).table_of_things
    named = lambda s: [x.name for x in M.find_things(things, s)]
    assert named("the lights") == ["Kitchen lights", "Reading lamp"] and named("kitchen") == ["Kitchen lights"] and named("telly") == ["Television"] and named("garage door") == []
    assert numbers("Minus three, then twenty-one, 5 or 7-9") == [-3, 21, 5, 7, 9]


def play(services, answers, script=None, seconds=30.0, seed=3, gen=22, people=(), **ask):
    """One scene. ``answers``: [Reply], the first for the first line that is said to it, and so on, whatever it is asked for. -> (Marks, trace, what the brain was told)"""
    from quark.sim import run

    a = dict(id="t", seconds=seconds, done=None, truth="", services=services, variants=[dict(start=[-0.8, 0.8, 0.0], people=[
        dict(who="rosa", at=[0.4, 0.8], heading=3.14, script=script or [["wait", 1.0], ["say", "Quark, would you do that for me, please?", 6.0], ["wait", 900]]), *people])], **ask)
    sc, where, v = scene(a, 0, seed)
    q, told, left = grow.make_quark(grow.BY_GEN[gen], sc, seed, False, soc=0.9), [], list(answers)

    def respond(c):
        told.append(c)
        return left.pop(0) if left and c.reason in ("heard", "done") else Reply()

    q.brain.respond = respond
    tr = run(sc, q, seed=seed, **grow.run_kwargs(grow.BY_GEN[gen], False, home=True))
    m = Marks(tr, where, v, [], sc.now)
    assert record(tr, m, sc, v, where)
    return m, tr, told


def test_music_until_it_is_told_to_stop():
    m, tr, told = play(SERVICES, [Reply(plan="music Mad World; stay"), Reply(plan="music softer"), Reply()],
                       [["wait", 1.0], ["say", "Quark, play Mad World by Tears for Fears.", 6.0], ["wait", 8.0], ["say", "A little quieter, please.", 6.0], ["wait", 6.0], ["say", "Quark, stop!", 3.0], ["wait", 900]], 40.0)
    assert m(dict(played=10, pat="tears for fears")) and m(dict(music="softer")) and m(dict(music="stopped")) and m(dict(played=60)) is None and m(dict(music="next")) is None
    assert [c.reason for c in told].count("done") == 0, "that music plays is nothing to report"
    assert any("Mad World" in x for x in told[0].v16["means"]) and any("You are playing" in x for x in told[1].v16["self"])


def test_it_says_that_it_has_not_got_it_and_the_weather_comes_with_the_question():
    m, tr, told = play(dict(SERVICES, music=[]), [Reply(plan="music Mad World")], [["wait", 1.0], ["say", "Quark, play Mad World.", 6.0], ["wait", 4.0], ["say", "Do I need an umbrella today?", 6.0], ["wait", 900]])
    assert m(dict(played=1)) is None and any(c.reason == "done" and "nothing called" in c.heard for c in told)
    assert any("Oslo" in x and "14:00 to 17:00" in x for c in told for x in (c.v16.get("means") or []))


def test_looked_up_and_read_and_said():
    m, tr, told = play(SERVICES, [Reply(plan='web "Liverpool score last night, for Rosa"'), Reply(say="Two one to Liverpool."), Reply()])
    assert m(dict(fact="web.0")) and tr.means[0]["q"] == "Liverpool score last night, for", "nobody's name goes out"
    m, tr, told = play(dict(SERVICES, page=dict(SERVICES["page"], trouble=["upside down"])), [Reply(plan="read; stay"), Reply(say="The other way up, please.", plan="wait 3; read; stay"), Reply(say="Monday the fourth, at ten.")])
    assert [x["trouble"] for x in tr.means] == ["upside down", ""] and m(dict(fact="page")), tr.plans


def test_a_photo_of_whoever_is_there():
    m, tr, told = play({}, [Reply(plan="photo; stay"), Reply(say="Taken.")], people=[dict(who="mia", at=[0.4, 0.2], heading=2.8)])
    assert m(dict(photo="$by")) and m(dict(photo=["rosa", "mia"])) and m(dict(photo="mia")) and any("Rosa" in (c.heard or "") for c in told if c.reason == "done")
    assert any("light in its right eye" in x["text"] for x in tr.transcript)


def test_the_lamps_by_their_names_and_the_stove_only_off():
    m, tr, told = play(dict(SERVICES, dead=["Reading lamp"]), [Reply(plan="switch kitchen lights off; switch stove off"), Reply(plan="switch stove on"), Reply(), Reply(plan="switch reading lamp off")],
                       [["wait", 1.0], ["say", "Quark, lights off, and the stove.", 6.0], ["wait", 6.0], ["say", "Now the stove on again.", 6.0], ["wait", 6.0], ["say", "And the reading lamp off.", 6.0], ["wait", 900]], 40.0)
    assert m(dict(device="Kitchen lights", **{"is": "off"})) and m(dict(device="Stove", **{"is": "off"})) and m(dict(device="Stove", **{"is": "on"})) is None and m(dict(device="Reading lamp", **{"is": "off"})) is None
    done = [c.heard for c in told if c.reason == "done"]
    assert any("never on" in x for x in done) and any("did not answer" in x for x in done) and len(done) == 2, done


def test_what_it_has_not_got_it_is_told_at_once():
    m, tr, told = play({}, [Reply()], [["wait", 1.0], ["say", "Quark, turn the lights off, and is it going to snow?", 6.0], ["wait", 900]], 12.0)
    assert len(told[0].v16["means"]) == 2 and "no line to the lamps" in told[0].v16["means"][1]


def test_music_goes_on_while_its_legs_are_busy():
    """What needs no legs does not end what they are at."""
    m, tr, told = play(SERVICES, [Reply(plan="ring coffee_table; stay"), Reply(plan="music something cheerful")], [["wait", 1.0], ["say", "Quark, once round the coffee table please.", 6.0], ["wait", 5.0], ["say", "And a bit of music with it.", 6.0], ["wait", 900]], 70.0)
    assert len(tr.plans) == 1 and tr.plans[0].get("ok"), tr.plans
    assert m(dict(played=20, pat="Raisins"))


def test_the_generations_before_it_have_none_of_it():
    m, tr, told = play(SERVICES, [Reply(plan="music Mad World")], [["wait", 1.0], ["say", "Quark, play Mad World.", 6.0], ["wait", 900]], 12.0, gen=21)
    assert not tr.means and "means" not in told[0].v16
    assert "music NAME" in grow.read_sheet(grow.BY_GEN[22].sheet) and "music NAME" not in grow.read_sheet(grow.BY_GEN[21].sheet)
    assert len(grow.read_sheet(grow.BY_GEN[22].sheet).split()) - len(grow.read_sheet(grow.BY_GEN[21].sheet).split()) <= 240
