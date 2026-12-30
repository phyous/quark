"""Keep the standalone plan checker usable from a clean checkout."""

from quark.mind.plan import shared_cases


def test_playground_plans():
    count, mismatches = shared_cases()
    assert count > 0
    assert not mismatches, mismatches
