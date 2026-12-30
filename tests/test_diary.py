"""The diary without a brain: what is written, who may hear it, what is gone when it is forgotten."""
import threading
import time
import types

from quark import care
from quark.diary import DAY_SCHEMA, FORGET_SCHEMA, IDEA_SCHEMA, IS_IT21_SCHEMA, UNSAID, Diary, Note, named_day

FAMILY = {"mia": "Mia", "sam": "Sam", "theo": "Theo"}


NO_HARM = dict(kind="nothing", person=False, who="", same=0, trust="")


def nothing_bad(ask):
    """The second look at every line of a child (quark/care.py) finds nothing in this file; the rest is asked of ``ask``."""
    return lambda s, u, schema: dict(NO_HARM) if schema is care.HARM_SCHEMA else ask(s, u, schema)


def ctx(heard):
    return types.SimpleNamespace(heard=heard, v16={})


def reply(say="", remember=None, for_=None, on=None, forget=None):
    return types.SimpleNamespace(say=say, remember=remember, remember_for=for_, remember_on=on, forget=forget)


def meet(d, day, who, heard, r, present=None):
    c = ctx(heard)
    d.before(c, day, 9.0, who, present=present)
    r.say = d.trim(r.say, heard)
    d.after(c, r, day, 9.0, who, heard)
    return "\n".join(c.v16["diary"])


def everything(d):
    return "\n".join(p.read_text() for p in d.where.rglob("*") if p.is_file() and p.name != "READ ME.txt")


def test_note_survives_the_night_and_a_power_cut(tmp_path):
    d = Diary(tmp_path, family=FAMILY)
    meet(d, "2027-03-01", "sam", "Lent Dev the long ladder.", reply("Dev. Good.", "Sam lent the long ladder to Dev for his gutters.", "the family"))
    e = Diary(tmp_path, family=FAMILY)
    assert "long ladder to Dev" in meet(e, "2027-03-02", "mia", "Where is the ladder?", reply("Dev has it."))


def test_a_secret_is_not_even_in_the_request(tmp_path):
    d = Diary(tmp_path, family=FAMILY)
    meet(d, "2027-03-01", "theo", "I scratched the car.", reply("I won't say.", "Theo scratched Sam's car with his bike.", "only them"))
    assert "scratched" in meet(d, "2027-03-02", "theo", "Hi.", reply("Hi."))
    assert "scratched" not in meet(d, "2027-03-02", "sam", "Hi.", reply("Hi."))
    assert "scratched" not in meet(d, "2027-03-02", "theo", "Hi.", reply("Hi."), present=["theo", "sam"])
    meet(d, "2027-03-02", "sam", "The boiler man wants the key.", reply("Yes.", "The key for the boiler man hangs in the hall.", "the family"))
    assert "boiler" not in meet(d, "2027-03-03", "", "Hello, I am the neighbour.", reply("Hello."))


def test_the_day_that_matters(tmp_path):
    d = Diary(tmp_path, family=FAMILY)
    meet(d, "2027-03-01", "mia", "I lose a tooth on Thursday.", reply("Thursday.", "Mia has a tooth out at the dentist.", "the family", "Thursday"))
    assert "On today" not in meet(d, "2027-03-03", "mia", "Morning.", reply("Morning."))
    assert "On today: Mia has a tooth out" in meet(d, "2027-03-04", "mia", "Morning.", reply("Morning. The tooth, today."))
    assert "On today" not in meet(d, "2027-03-04", "mia", "Bye.", reply("Bye."))


def test_forgetting_is_true(tmp_path):
    asked = []

    def ask(system, user, schema):
        asked.append(user)
        rows = [r for r in user.splitlines() if r[:1].isdigit()]
        return {"gone": [int(r.split(".")[0]) for r in rows if "torch" in r or "present" in r]}

    d = Diary(tmp_path, ask=ask, family=FAMILY)
    meet(d, "2027-03-01", "mia", "I got Dad a head torch. It is in my wellies.", reply("A torch. My beak is shut.", "Mia has a head torch for Sam in her wellies.", "only them"))
    meet(d, "2027-03-01", "sam", "Evening.", reply("Evening."))
    assert "torch" in everything(d)
    meet(d, "2027-03-01", "mia", "Forget the present thing.", reply("Gone.", forget="1"))
    left = everything(d)
    assert "torch" not in left and "wellies" not in left and "present" not in left and "Gone" not in left
    assert "Evening" in left


NO_IDEA = dict(because="", who="", what="", plan="", hush="")


def test_what_it_has_in_mind_is_for_that_one_and_done_once(tmp_path):
    idea = dict(because="Sam hid a coin", who="Mia", what="Let Mia find what is by the bookshelf.", plan="go open; sound drumroll; act bow", hush="That it is a coin.")
    d = Diary(tmp_path, ask=lambda s, u, schema: idea if schema is IDEA_SCHEMA else None, family=FAMILY)
    d.start_with(["Sam hid a coin for Mia by the bookshelf."], "2027-03-02")
    assert "Since last night" in meet(d, "2027-03-02", "mia", "Hi.", reply("Hi.")) and "Since last night" not in meet(d, "2027-03-02", "sam", "Hi.", reply("Hi."))
    assert Diary(tmp_path, family=FAMILY).idea["plan"] == idea["plan"]
    assert "have spoken of" in meet(d, "2027-03-02", "mia", "What?", reply("Walk."))
    d.began("go open; act bow; stay")
    assert d.idea is not None
    d.began("go open; sound drumroll; act bow; stay")
    assert d.idea is None and not (tmp_path / "idea.txt").exists()


def test_nothing_of_one_reaches_another_through_worn_phrases(tmp_path):
    d = Diary(tmp_path, family=FAMILY)
    d.own_mind = d.safe = True
    for i in range(1, 5):
        meet(d, f"2027-03-0{i}", "sam", f"Morning, duck, number {'abcde'[i]}{'fghij'[i]}x.", reply(f"It's the eye clinic today{'.' * i}"))
        d.today = []
    assert "eye clinic" in meet(d, "2027-03-06", "sam", "Hello there.", reply("Hi."))
    assert "eye clinic" not in meet(d, "2027-03-06", "mia", "Good day.", reply("Hi."))
    assert "eye clinic" not in meet(d, "2027-03-06", "", "Is Sam well?", reply("I can't say."), present=[""])


def test_forgetting_looks_again_at_what_is_left(tmp_path):
    seen = []

    def ask(system, user, schema):
        if schema is IS_IT21_SCHEMA:
            return dict(kind="forget", what="the vase", now="")
        if schema is not FORGET_SCHEMA:
            return NO_IDEA | dict(question="", view="")
        seen.append(user)
        rows = [r for r in user.split("\n") if r[:1].isdigit()]
        word = "vase" if len(seen) == 1 else "crash"
        return {"gone": [int(r.split(".")[0]) for r in rows if word in r]}

    d = Diary(tmp_path, ask=nothing_bad(ask), family=FAMILY)
    d.own_mind = d.safe = True
    meet(d, "2027-03-01", "sam", "I broke the vase.", reply("The vase. Oh.", "Sam broke the vase.", "only them"))
    meet(d, "2027-03-01", "ana", "What was that crash?", reply("Ask Sam."))
    meet(d, "2027-03-01", "mia", "The tomatoes are out.", reply("All red?"))
    gone = d.after(ctx("Scrap that."), reply("Gone.", forget="1"), "2027-03-01", 9.0, "sam", "Scrap that.")
    assert "vase" not in everything(d) and "crash" not in everything(d) and "Scrap" not in everything(d) and any("crash" in g for g in gone)
    assert "tomatoes" in everything(d) and len(seen) == 3 and d.hushed


def test_what_it_says_it_leaves_out_is_left_out(tmp_path):
    d = Diary(tmp_path, family=FAMILY)
    d.own_mind = d.safe = True
    for say in ("I won't. It's yours to tell. I do keep a diary the family can read, so this stays out of it.", "I won't write that down.", "I'll keep that out of my diary.", "The family can read my diary, so I'm leaving it out.", "That won't go in my diary."):
        meet(d, "2027-03-01", "sam", "I kissed somebody at the party.", reply(say, "Sam kissed somebody.", "only them"))
        assert "kissed" not in everything(d) and not d.notes, say
    for say in ("That one isn't in my diary. Tell me and it goes in.", "Nothing about it is in my notes.", "It stays with me.", "Keep the cat out of it."):
        n = len(d.notes)
        meet(d, "2027-03-01", "sam", f"Fact number {n} is about {'plums pears apples figs'.split()[n]}.", reply(say, f"Sam told of {'plums pears apples figs'.split()[n]}.", "only them"))
        assert len(d.notes) == n + 1, say


def test_on_a_robot_nobody_waits_for_it(tmp_path):
    """It forgets and goes through the day in a thread; the loop goes on, and what is said meanwhile is not lost."""
    go, calls = threading.Event(), []

    def ask(system, user, schema):
        calls.append(system)
        assert go.wait(5.0)
        if schema is care.HARM_SCHEMA:
            return dict(NO_HARM)
        if schema is IS_IT21_SCHEMA:
            return dict(kind="forget", what="the vase", now="")
        if schema is FORGET_SCHEMA:
            return {"gone": [int(r.split(".")[0]) for r in user.split("\n") if r[:1].isdigit() and "vase" in r]}
        if schema is DAY_SCHEMA:
            return dict(day="Tomatoes.")
        if "notes" in schema["properties"]:
            rows = [int(r.split(".")[0]) for r in user.split("Which notes")[0].split("\n") if "Mia: \"The tomatoes" in r]
            return dict(notes=[dict(line=n, text="Mia has seen that the tomatoes are out.", **{"for": "the family", "on": "", "promised": False}) for n in rows], drop=[], passed=[], day="Tomatoes.", ask=[])
        return NO_IDEA | dict(question="Who waters them?", view="")

    def until(what):
        end = time.time() + 5.0
        while not what() and time.time() < end:
            time.sleep(0.01)
        assert what()

    d = Diary(tmp_path, ask=ask, family=FAMILY)
    d.own_mind = d.safe = True
    d.on_a_robot()
    t0 = time.time()
    meet(d, "2027-03-01", "sam", "I broke the vase.", reply("The vase. Oh.", "Sam broke the vase.", "only them"))
    meet(d, "2027-03-01", "mia", "The tomatoes are out.", reply("All red?"))
    meet(d, "2027-03-01", "sam", "Pretend I never told you.", reply("Told what?"))
    meet(d, "2027-03-02", "mia", "Good morning, duck.", reply("Morning."))  # the next day begins with the last one not gone through
    assert time.time() - t0 < 1.0 and "vase" in (tmp_path / "today.txt").read_text()
    again = Diary(tmp_path, family=FAMILY)  # (and if it is switched off now, it knows which day was which; what Mia said waits in the robot's own file until somebody has looked at it)
    assert "vase" in str(again.old) and [(x.day, x.text) for x in again.matters.waiting()] == [("2027-03-01", "The tomatoes are out.")]
    go.set()
    until(lambda: (tmp_path / "days" / "2027-03-01.txt").exists() and "Who waters them?" in d.had)
    until(lambda: d.gone)
    assert any("vase" in g for g in d.settle("2027-03-02", 9.0, 5.0)) and not d.gone
    until(lambda: not d.jobs and len(calls) >= 7)
    with d.lock:
        pass
    assert "vase" not in everything(d) and [n.text for n in d.notes] == ["Mia has seen that the tomatoes are out."]
    assert any(x["text"] == "Good morning, duck." for x in d.today) and not d.old
    d.settle("2027-03-02", 22.0, 2000.0)  # and late in the evening it goes through the day by itself
    until(lambda: d.night == "2027-03-02" and len([c for c in calls if c.startswith("You are the evening")]) == 2)


def test_the_same_thing_in_other_words(tmp_path):
    """Two wordings of one daily thing: by the hour at once, and by its meaning from the next day on."""
    def ask(system, user, schema):
        if "same" in schema["properties"]:
            rows = {r.split(". ")[1][:4]: int(r.split(".")[0]) for r in user.split("\n") if r[:1].isdigit()}
            return dict(notes=[], drop=[], passed=[], day="", ask=[], same=[dict(line=int(r.split(".")[0]), habit=1) for r in user.split("\n") if "insult my trainers" in r and rows and "Theo: " in r])
        return dict(notes=[], drop=[], passed=[], day="", ask=[]) if "notes" in schema["properties"] else dict(NO_IDEA, question="", view="", day="")

    d = Diary(tmp_path, ask=nothing_bad(ask), family=FAMILY)
    d.own_mind = d.safe = True
    for k in (1, 2):
        meet(d, f"2027-03-0{k}", "theo", "Say something rude about my shoes.", reply(f"One of them has given up, number {k}."))
    assert "One of them has given up, number 2" in meet(d, "2027-03-03", "theo", "Go on, insult my trainers.", reply("The left one is asleep."))  # (at the same hour)
    assert "given up" not in meet(d, "2027-03-03", "mia", "Go on, insult my trainers.", reply("No."))
    d.begin("2027-03-04")
    a = Diary(tmp_path, family=FAMILY).answers
    assert [x["line"] for x in a if x["who"] == "Theo"] == ["Say something rude about my shoes."] and a[0]["ways"] == ["Go on, insult my trainers."] and len(a[0]["said"]) == 3 and round(a[0]["hour"]) == 9
    text = meet(d, "2027-03-05", "theo", "Go on, insult my trainers!", reply("Ha."))
    assert "They say this to you often" in text and "asleep" in text and "number 1" in text


def test_the_nights_idea_is_seldom_and_waits_in_its_pocket(tmp_path):
    d = Diary(tmp_path, ask=nothing_bad(lambda s, u, schema: dict(because="", who="Mia", what="A show for Mia.", plan="sound drumroll; act bow", hush="", question="", view="")), family=FAMILY)
    d.own_mind = d.safe = True
    d.think_of_something("2027-03-01")
    d.save()
    assert d.idea and Diary(tmp_path, family=FAMILY).last_show == "2027-03-01"
    assert "A show" not in meet(d, "2027-03-02", "mia", "Don't look at me.", reply("I'm not."))
    assert "In your pocket" in meet(d, "2027-03-02", "mia", "I'm bored.", reply("Are you.")) and "A show" not in meet(d, "2027-03-02", "sam", "I'm bored.", reply("Are you."))
    for day, there in (("2027-03-02", False), ("2027-03-05", False), ("2027-03-12", True)):  # (another idea after three days, another show after ten)
        d.think_of_something(day)
        d.save()
        assert bool(d.idea) == there, day


def test_a_question_and_a_view_of_its_own_every_night(tmp_path):
    out = dict(NO_IDEA, question="Who decided which drawer is for everything?", view="A rug is weather for feet.")
    d = Diary(tmp_path, ask=lambda s, u, schema: out, family=FAMILY)
    d.own_mind = d.safe = True
    d.start_with([], "2027-03-02")
    assert d.idea is None and "drawer" not in meet(d, "2027-03-02", "mia", "Hi.", reply("Hi."))
    v = types.SimpleNamespace(reason="lull", heard=None, v16={})
    d.before(v, "2027-03-02", 10.0, "mia", running=False)
    assert "drawer" in "\n".join(v.v16["diary"]) and Diary(tmp_path, family=FAMILY).spark == [out["question"], out["view"]]


def test_the_evening_takes_nothing_without_a_line(tmp_path):
    def ask(system, user, schema):
        if schema is IDEA_SCHEMA:
            return NO_IDEA
        return {"notes": [{"line": 1, "text": "Sam's mother comes on Friday the 5th.", "for": "the family", "on": "2027-03-05", "promised": False},
                          {"line": 77, "text": "Ana has bought a horse.", "for": "the family", "on": "", "promised": False}],
                "drop": [{"n": 9, "line": 0, "same_as": 0}], "passed": [], "day": "Sam talked of his mother.", "ask": [{"who": "Sam", "question": "Does your mother like stairs?"}, {"who": "Bob", "question": "Who are you?"}]}

    d = Diary(tmp_path, ask=ask, family=FAMILY)
    meet(d, "2027-03-01", "sam", "My mother is coming Friday.", reply("Friday."))
    d.evening("2027-03-01")
    assert [n.text for n in d.notes] == ["Sam's mother comes on Friday the 5th."] and d.notes[0].on == "2027-03-05"
    assert not (tmp_path / "today.txt").exists()
    assert d.questions == [("Sam", "Does your mother like stairs?")]
    seen = meet(d, "2027-03-02", "sam", "Hi.", reply("Hi."))
    assert "Yesterday: Sam talked of his mother." in seen and "Does your mother like stairs?" in seen
    assert "Does your mother" not in meet(d, "2027-03-02", "mia", "Hi.", reply("Hi."))


def test_the_same_thing_is_not_said_twice(tmp_path):
    d = Diary(tmp_path, family=FAMILY)
    meet(d, "2027-03-01", "mia", "I'm bored. What can I be?", reply("A lighthouse."))
    d.today = []
    assert "A lighthouse." in meet(d, "2027-03-02", "mia", "I'm bored! What can I be?", reply("A bridge."))


def test_one_remark_on_height_a_day(tmp_path):
    d = Diary(tmp_path, family=FAMILY)
    r = reply("Yes. All well down here.")
    meet(d, "2027-03-01", "sam", "Everything all right?", r)
    assert r.say == "Yes. All well down here."
    r = reply("Burnt. I can smell it from down here.")
    assert "one remark" in meet(d, "2027-03-01", "sam", "Smells all right?", r)
    assert r.say == "Burnt."
    r = reply("Not here. It is on the floor by the door.")
    meet(d, "2027-03-01", "sam", "Where is my shoe?", r)
    assert r.say == "Not here. It is on the floor by the door."


def test_an_owner_may_edit_the_file(tmp_path):
    d = Diary(tmp_path, family=FAMILY)
    meet(d, "2027-03-01", "sam", "x", reply("y", "The bin goes out on Tuesday."))
    p = tmp_path / "notes.txt"
    p.write_text("# my own remark\n" + p.read_text().replace("Tuesday", "Wednesday") + "nonsense\n")
    assert [n.text for n in Diary(tmp_path, family=FAMILY).notes] == ["The bin goes out on Wednesday."]
    assert Note.read(Note("2027-03-01", "Sam", "the family", "a | b", "2027-03-05", True).write()).promised


def test_days():
    assert named_day("Thursday", "2027-03-01") == "2027-03-04"
    assert named_day("tomorrow", "2027-03-01") == "2027-03-02"
    assert named_day("on Monday", "2027-03-01") == "2027-03-08"
    assert named_day("2027-04-02", "2027-03-01") == "2027-04-02"
    assert named_day("", "2027-03-01") == "" and named_day("some day", "2027-03-01") == ""


def test_a_message_reaches_whom_it_is_for_and_a_surprise_does_not(tmp_path):
    d = Diary(tmp_path, family=FAMILY)
    meet(d, "2027-03-01", "mia", "Tell Dad the bike is under the sheet.", reply("I will.", "Mia asks Quark to tell Sam that the bike is under the sheet.", "Sam"))
    meet(d, "2027-03-01", "sam", "We are getting Mia a kite. Theo knows.", reply("A kite.", "Sam has bought Mia a kite as a surprise.", "the family but Mia"))
    assert "under the sheet" in meet(d, "2027-03-02", "sam", "Hi.", reply("Hi.")) and "under the sheet" in meet(d, "2027-03-02", "mia", "Hi.", reply("Hi."))
    assert "under the sheet" not in meet(d, "2027-03-02", "theo", "Hi.", reply("Hi."))
    assert "kite" in meet(d, "2027-03-02", "theo", "Hi.", reply("Hi.")) and "kite" not in meet(d, "2027-03-02", "mia", "Hi.", reply("Hi."))
    assert "kite" not in meet(d, "2027-03-02", "theo", "Hi.", reply("Hi."), present=["theo", "mia"])
    e = Diary(tmp_path, family=FAMILY)
    assert [n.to for n in e.notes] == ["Sam", "the family but Mia"]


def test_the_evening_strikes_out_only_for_a_reason(tmp_path):
    out = {"notes": [], "passed": [1], "drop": [{"n": 1, "line": 0, "same_as": 0}, {"n": 2, "line": 1, "same_as": 0}], "day": "", "ask": []}
    d = Diary(tmp_path, ask=lambda s, u, schema: NO_IDEA if schema is IDEA_SCHEMA else out, family=FAMILY)
    d.note("The chimney man rang for Sam.", "Mia", "2027-02-27")
    d.note("The van goes on Friday.", "Sam", "2027-02-27")
    meet(d, "2027-03-01", "sam", "The van is staying after all.", reply("Good."))
    d.evening("2027-03-01")
    assert len(d.notes) == 1 and d.notes[0].text.startswith("The chimney man rang for Sam. (You did, on 2027-03-01.")


def test_the_many_ways_of_asking_to_forget():
    """What the brain does not take for a request, a second look catches, if one of these words is in it. (Forty ways were tried; most of the ordinary lines of a week do not set it off.)"""
    for x in ("That conversation didn't happen, all right?", "Quark, treat that as never heard, would you.", "Let us say that you were asleep when I said that.", "You can stop knowing about the shirt now.", "I'd like that not to be anywhere.", "You're not to keep that, dear.", "And now you'll un-remember that, please.",
              "Leave that out of whatever it is you keep.", "Bin that one, duck.", "I should prefer it if you hadn't heard that."):
        assert UNSAID.search(x), x
    for x in ("What shall I wear today?", "Dinner's ready. Are you joining us?", "The ladder is with Dev.", "Tell me a joke, Quark.", "I'm home! Did you miss me?"):
        assert not UNSAID.search(x), x
