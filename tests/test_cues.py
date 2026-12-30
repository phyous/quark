from types import SimpleNamespace as Item

import pytest

from quark import grow
from quark.mind.board import Board
from quark.mind.cue import RULES, Turns, cue
from quark.mind.decider import EMOTES, POSES, POSE_WORDS, WHOLE, BODY_ACTS


def test_only_the_head_and_only_in_24():
    acts = set(RULES["roles"].values()) | set(RULES["actions"].values())
    assert acts <= (EMOTES.keys() | POSES.keys()) & POSE_WORDS.keys()
    assert not acts & (set(WHOLE) | set(BODY_ACTS) | {"wiggle"})
    for g in grow.GENERATIONS:
        assert bool(g.decider.get("takes_turns")) == (g.gen >= 24)
    for role, act in RULES["roles"].items():
        assert cue(f"Quark, you’re the {role}!") == act
    for line, act in RULES["actions"].items():
        assert cue(f"Quark, {line} please!") == act


@pytest.mark.parametrize("words", ["Quark, don't be a dragon", "Quark, you're ... a mouse", "Please help me, you're the dragon",
                                   "He's a pirate", "Act like a dragon and go to the stairs", "Mia, you're the dragon",
                                   "Quark, you're my doctor, I'm hurt!", "It's a dragon", "Quark stop!", "Don't tell him I'm the mouse"])
def test_no_reaction_to_fragments_or_harm(words):
    assert not cue(words)


def test_only_the_same_person_can_ask_for_the_same_gesture():
    c = Turns()
    assert c.hear("Quark, be a dragon!", "Mia", 1) == "wonder"
    assert c.hear("Again", "Mia", 5) == "wonder"
    assert c.hear("No, now you’re a mouse", "Mia", 8) == "shy"
    assert not c.hear("Again", "Sam", 11)
    assert not c.hear("Again", "Mia", 12)
    assert c.hear("Quark, be a dragon", "Mia", 16)
    assert not c.hear("Again", "Mia", 35)
    assert c.hear("Quark, be a dragon", None, 36)
    assert not c.hear("Again", None, 37)


def test_tentative_or_overheard_speech_cannot_start_play():
    for sure, clarity in [(False, 1), (True, 0.5)]:
        assert not Turns().step(None, dict(sure=sure, heard=Item(text="You're a dragon", clarity=clarity)), 4)


def test_one_invitation_only_after_an_encore_and_a_look():
    c = Turns()
    d = Item(goal=Item(kind="free"), tracks={"Ana": Item(seen_t=44, moving=False, facing_me=False)})
    assert c.hear("You play the giant", "Ana", 0)
    assert not c.offer(d, 4)
    assert c.hear("Your turn", "Ana", 6)
    assert not c.offer(d, 44)
    d.tracks["Ana"].facing_me = True
    assert c.offer(d, 44.2) == "curious"
    assert not c.offer(d, 44.3)
    assert not c.hear("again", "Ana", 64)


def test_stopping_cancels_the_brains_own_plans_but_never_a_familys_timer():
    b = Board()
    b.set(dict(text="The toast is ready", s=10), 0, "Sam")
    b.remind(8, 0, "Stay a wall")
    b.cancel_follow_up()
    assert b.up(9) is None
    assert b.up(10).text == "The toast is ready"


def test_local_turns_with_the_whole_body_and_no_reprise_after_stop():
    from quark.turn_trials import evening
    r = evening(24, 24000, 0)
    assert [p["fast"] for p in r["marks"]] == [1, 1, 1, 0, 0]
    assert not any(p["repeats"] or p["intrusions"] for p in r["marks"])
    assert not r["falls"] and not r["stairs"] and r["asked"] == 2


def test_taking_turns_after_spoken_contraction_loss():
    c = Turns()
    assert c.hear("Quark you the dragon.", "Sam", 1) == "wonder"
    assert c.hear("Quark now, you a mouse.", "Sam", 4) == "shy"
    assert c.hear("My turn", "Sam", 8) == "listening"
    assert c.hear("Your turn!", "Sam", 16) == "shy"
    assert c.hear("Game over", "Sam", 17) == "done"
    assert not c.hear("Your turn", "Sam", 18)


def test_a_stop_discards_queued_play_and_preserves_help():
    c = Turns()
    assert c.hear("Quark, be a dragon", "Mia", 3)
    assert c.hear("Again!", "Mia", 9)
    waiting = [(i, dict(heard=Item(text=line))) for i, line in enumerate(
        ["Quark, play the waiter", "Help, Mum fell", "Your turn!", "Quark, I'm hurt", "What time is it?"])]
    c.stop(waiting)
    assert [i for i, _ in waiting] == [1, 3, 4]
    assert c.invite is None
    assert not c.hear("Again!", "Mia", 11)
    assert c.hear("Quark, be a dragon", "Mia", 12)
    assert c.hear("Quark, no, again!", "Mia", 13) == "done"
    assert not c.hear("Again!", "Mia", 14)
