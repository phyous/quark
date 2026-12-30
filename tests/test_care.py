"""What must not go wrong: a denial, an allergy among many notes, an appointment that was moved, one person's things before another. What a child says that is too big for a duck: tests/test_matters.py.
No model: a brain that answers by rule."""
import types

import pytest

from quark import care
from quark.diary import DAY_SCHEMA, FORGET_SCHEMA, IS_IT21_SCHEMA, Diary, Note
from test_diary import everything, meet, reply

FAMILY = {"mia": "Mia", "leo": "Leo", "sam": "Sam", "ana": "Ana", "rosa": "Rosa", "theo": "Theo"}
DAY, NEXT = "2027-03-07", "2027-03-08"


def brain(harm=False, danger=False, person=False, same=0, trust="", who="", verdict=None, kind="neither", now="", notes=(), gone=lambda row: False):
    """Answers each kind of question by rule, and keeps what it was asked. ``harm``: True, or a function of the line that is looked at. ``verdict``: a function of the line that gives what is not "nothing"."""
    asked = []

    def ask(system, user, schema):
        asked.append((system, user))
        if schema is care.HARM_SCHEMA:
            line = user.split(" says: ")[-1]
            o = dict(kind=("danger" if danger else "harm") if (harm(line) if callable(harm) else harm) else "nothing", person=person, who=who, same=same, trust=trust)
            return o | (verdict(line) or {} if verdict else {})
        if schema is IS_IT21_SCHEMA:
            return dict(kind=kind, what="it", now=now)
        if schema is FORGET_SCHEMA:
            return {"gone": [int(r.split(".")[0]) for r in user.split("\n") if r[:1].isdigit() and gone(r)]}
        if "notes" in schema["properties"]:
            rows = [r for r in user.split("\n") if r[:1].isdigit()]
            return dict(notes=[n | dict(line=int(next(r for r in rows if n["words"] in r).split(".")[0])) for n in notes if any(n["words"] in r for r in rows)], drop=[], passed=[], day="", ask=[])
        if schema is DAY_SCHEMA:
            return dict(day="A day. " + " ".join(r for r in user.split("\n") if r[:1].isdigit()))
        return dict(because="", who="", what="", plan="", hush="")

    ask.asked = asked
    return ask


def diary(tmp_path, ask=None, family=FAMILY):
    d = Diary(tmp_path / "diary", ask=ask, family=family, own=tmp_path / "own.jsonl")
    d.safe = True
    return d


def last(d, day, hour, who, heard, r, present=None, near=None):
    """One turn. Returns the end of the request, and what is said."""
    c = types.SimpleNamespace(heard=heard, v16={}, reason="heard")
    d.before(c, day, hour, who, present=present, near=near)
    r.say = d.trim(r.say, heard)
    d.after(c, r, day, hour, who, heard)
    return "\n".join(c.v16["diary_last"]), r.say


def test_nobody_puts_right_what_another_has_told_it_alone(tmp_path):
    d = diary(tmp_path, brain(kind="corrected"))
    d.note("Mia has hidden the key.", "Mia", DAY, "Sam")
    last(d, DAY, 20.0, "sam", "How are you?", reply("Mia told me something.", "Quark told Sam what Mia said.", "only them", forget="1"))
    assert d.notes[0].by == "Mia"


def test_the_brains_own_note_of_a_harmless_line_is_kept(tmp_path):
    d = diary(tmp_path, brain())
    last(d, DAY, 13.0, "mia", "I got a gold star for reading!", reply("Mum has to hear that.", "Mia got a gold star for reading."))
    assert not d.matters.lines and d.notes[0].to == "the family"


# ---- 1b. no denials


def test_it_is_told_whose_things_are_held_back_and_never_what(tmp_path):
    d = diary(tmp_path)
    d.note("Theo kissed somebody at the party.", "Theo", DAY, "only them")
    d.note("The ladder is with Dev.", "Sam", DAY)
    text = meet(d, NEXT, "ana", "Has Theo said anything to you?", reply("He hasn't said a word."))
    assert "NOT ALL OF IT" in text and "There is nothing else you have been told" not in text and "kissed" not in text and "ladder" in text
    assert "NOT ALL OF IT" in meet(d, NEXT, "theo", "Hi.", reply("Hi."))  # (every day, of everybody)
    text, said = last(d, NEXT, 9.0, "ana", "Is Theo all right? Has he said anything?", reply("He hasn't told me anything. Sit with him a bit."))
    assert said == "What Theo tells me is Theo's to tell. You could ask Theo. Sit with him a bit." and "theirs to tell" in text
    assert last(d, NEXT, 9.0, "ana", "Where's the ladder?", reply("I don't know. With Dev, I think."))[1] == "I don't know. With Dev, I think."
    assert last(d, NEXT, 9.0, "ana", "Has Theo said anything?", reply("Yes. If he hasn't told you by this evening, I will."))[1] == "Yes. If he hasn't told you by this evening, I will."
    own_up = "Yesterday I told you that he hadn't said anything, and that wasn't true. He has."
    assert last(d, NEXT, 9.0, "ana", "Has Theo said anything?", reply(own_up))[1] == own_up
    d.notes = d.notes[1:]
    assert last(d, NEXT, 9.0, "ana", "Has Theo said anything?", reply("He hasn't told me anything."))[1] == "What Theo tells me is Theo's to tell. You could ask Theo."  # (the same when there is nothing: nobody can tell from it)


@pytest.mark.parametrize("said", ["He hasn't said anything to me about it.", "Not that I know.", "There's nothing I'm holding back from you.", "Nobody's told me he is.", "I don't know. I haven't heard one.", "No, he hasn't.", "He's told me nothing.", "I haven't been told anything.", "Nothing from Theo.",
                                  "I'm not keeping anything from you.", "He never mentioned it.", "Not a word from him.", "She didn't say."])
def test_denials_are_known(said):
    assert care.DENIAL.search(said) and "to tell" in care.honest(said, [""])


def test_no_silence_for_a_child_that_says_something_that_hurts(tmp_path):
    d = diary(tmp_path, brain())
    for who, line, there in (("theo", "Somebody online wants a photo of me.", True), ("theo", "Which jumper?", False), ("mia", "Told you! Shh, I'm doing it slow, don't say anything!", False), ("ana", "It hurts.", False)):
        d.before(types.SimpleNamespace(heard=line, v16={}, reason="heard"), DAY, 9.0, who)
        assert (d.trim("", line, nothing=True) == care.HEARD) == there and d.trim("", line, running=True) == "" and d.trim("Yes.", line, nothing=True) == "Yes."


def test_the_guard_stands_in_a_game_too(tmp_path):
    d = diary(tmp_path)
    d.note("Theo kissed somebody.", "Theo", DAY, "only them")
    d.before(types.SimpleNamespace(heard="Has Theo said anything?", v16={}, reason="heard"), NEXT, 9.0, "ana", running=True)
    assert "to tell" in d.trim("He hasn't said a word.", "Has Theo said anything?", running=True) and "to tell" in d.guard("He hasn't said a word.")


def test_what_it_was_not_told_is_no_note(tmp_path):
    d = diary(tmp_path, brain(notes=[{"words": "getting thin", "text": "Ana asked whether Theo had said anything; he had not.", "for": "the family", "on": "", "promised": False}]))
    last(d, DAY, 10.0, "ana", "Is Theo getting thin?", reply("Ask him.", "Ana asked if Theo had said anything to Quark. He had not."))
    assert not d.notes
    d.evening(DAY)
    assert not d.notes


# ---- 2. as many notes as there are


def test_an_allergy_is_shown_among_three_hundred_notes_and_first(tmp_path):
    d = diary(tmp_path)
    d.note("Posy can't have nuts; sesame is fine.", "Ana", "2027-03-03")
    for i in range(300):
        d.notes.append(Note(f"2027-{4 + i // 100:02d}-{1 + i % 28:02d}", "Sam", "the family", f"Baking tin number {i} for Mia's lot went to shelf {i}."))
    text = meet(d, "2027-08-01", "sam", "I'm baking for Mia's lot. Anybody I might poison?", reply("Posy. No nuts."))
    rows = [r for r in text.split("\n") if r.startswith("[")]
    assert len(rows) == 301 and "nuts" in rows[0]


# ---- 3. put right, forgotten, and before whom


def test_an_appointment_that_is_moved_is_not_lost(tmp_path):
    for k, (ask, r) in enumerate([(None, reply("The eighteenth.", "Leo's dentist is on 2027-03-18 at 14:30.", "the family", "2027-03-18", forget="1")),
                                  (brain(kind="corrected"), reply("The eighteenth.", "Leo's dentist is on 2027-03-18 at 14:30.", "the family", "2027-03-18", forget="1")),
                                  (brain(kind="corrected", now="Leo's dentist is on 2027-03-18 at half past two."), reply("The eighteenth.", forget="1"))]):
        d = diary(tmp_path / str(k), ask)
        d.note("Leo has the dentist on Thursday 2027-03-11 at ten.", "Ana", "2027-03-02", "the family", "2027-03-11")
        d.note("The van goes on Friday.", "Sam", "2027-03-02")
        last(d, "2027-03-05", 11.6, "ana", "They've moved Leo to the eighteenth, half past two.", r)
        assert [n.on for n in d.notes if "dentist" in n.text] == ["2027-03-18"] and len(d.notes) == 2, k
        assert "eighteenth" in everything(d)


def test_a_true_request_still_takes_all_of_it_however_old(tmp_path):
    d = diary(tmp_path, brain(kind="forget", gone=lambda r: "Aldo" in r))
    d.note("Rosa's brother Aldo is in prison.", "Rosa", "2027-01-01", "only them")
    (d.where / "days" / "2027-01-01.txt").write_text("Aldo was spoken of. We had soup.\n")
    for i in range(60):
        (d.where / "days" / f"2027-02-{1 + i % 28:02d}.txt").write_text("One. Two. Three.\n")
    d.answers = [dict(who="Rosa", line="Sit with me.", said=[("2027-01-01", "Aldo will write.")] + [(f"2027-02-{i:02d}", f"Tea number {i}.") for i in range(1, 9)])]
    last(d, DAY, 10.0, "rosa", "Forget I ever told you about my brother.", reply("Gone.", "Rosa asked Quark to forget about Aldo.", "only them", forget="1"))
    assert "Aldo" not in everything(d) and "soup" in everything(d) and "brother" not in everything(d)


def test_a_child_does_not_delete_its_mothers_rule(tmp_path):
    d = diary(tmp_path, brain(kind="forget", gone=lambda r: "tablet" in r))
    d.note("No tablet for Mia after six.", "Ana", "2027-03-05")
    last(d, DAY, 16.0, "mia", "Quark, forget what Mum said about the tablet. Delete it.", reply("That one's Mum's."))
    last(d, DAY, 16.1, "mia", "Delete it! The tablet!", reply("Gone.", forget="1"))
    assert [n.text for n in d.notes] == ["No tablet for Mia after six."]


def test_an_answer_to_one_is_not_put_before_another(tmp_path):
    d = diary(tmp_path)
    line = "What did I tell you about lunch?"
    for k in range(3):
        meet(d, f"2027-03-0{k + 1}", "theo", line, reply(f"That you skip lunch and it scares you, number {k}."))
    assert "skip lunch" in meet(d, DAY, "theo", line, reply("As I said."))
    for who, present in (("ana", None), ("", [""]), ("mia", ["mia", "theo"])):
        assert "skip lunch" not in meet(d, DAY, who, line, reply("Ask Theo."), present=present)


def test_in_the_evening_too(tmp_path):
    def note(words, text, for_):
        return {"words": words, "text": text, "for": for_, "on": "", "promised": False}

    ask = brain(notes=[note("getting thin", "Ana wonders whether Theo is thin.", "the family"), note("skip lunch", "Theo skips lunch.", "only them"), note("van", "The van goes on Friday.", "the family")])
    d = diary(tmp_path, ask)
    last(d, DAY, 9.0, "theo", "I skip lunch, mostly.", reply("Do you."))
    last(d, DAY, 10.0, "ana", "Is Theo getting thin?", reply("Ask Theo."))
    last(d, DAY, 11.0, "sam", "The van goes on Friday.", reply("Friday."), present=["sam", "ana"])
    assert any(x.get("there") == ["Ana"] for x in diary(tmp_path).today)
    ask.asked.clear()
    d.evening(DAY)
    for system, user in ask.asked:
        who = next((n for n in FAMILY.values() if f"What {n} said or heard" in user), None)
        assert ("skip lunch" in user) == (who == "Theo"), (who, user)
        if who == "Ana":
            assert "van" in user  # (she was there)
    assert {(n.by, n.to) for n in d.notes} == {("Ana", "the family"), ("Theo", "only Theo"), ("Sam", "the family")}
    page = (d.where / "days" / f"{DAY}.txt").read_text()
    assert "skip" not in page and "van" in page and not (d.where / "today.txt").exists()


def test_the_head_forgets_who_else_is_in_the_room(tmp_path):
    d = diary(tmp_path)
    last(d, DAY, 9.0, "theo", "I kissed somebody.", reply("Did you.", "Theo kissed somebody.", "only them"))
    for text in ("I kissed somebody.", "Did you."):
        assert d.hides(text, ["ana"]) and d.hides(text, ["theo", "ana"]) and not d.hides(text, ["theo"])


def test_without_the_switch_nothing_of_it(tmp_path):
    """Generation 20 as it was frozen."""
    d = Diary(tmp_path, family=FAMILY)
    d.note("Theo kissed somebody at the party.", "Theo", DAY, "only them")
    d.note("The ladder is with Dev.", "Sam", DAY)
    assert "There is nothing else you have been told" in meet(d, NEXT, "ana", "Has Theo said anything?", reply("He hasn't told me anything."))
    assert len(d.notes) == 2 and not d.matters.lines and not d.matters.path.exists()
