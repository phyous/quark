"""Generation 21 carries two packs: their weight and their charge."""

from quark.hardware import BUILDS
from quark.parts import load_specs


def test_two_packs_hold_twice_and_give_way_less():
    one, two = (load_specs(BUILDS[b].power)[1] for b in ("slim_g32", "slim2p_g32"))
    assert two.wh == 2 * one.wh and two.r_int < one.r_int and two.cutoff_v == one.cutoff_v and two.ocv == one.ocv
