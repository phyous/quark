"""Release checks for the motion models and the separate keyword detector."""

from examples.models import check_models


def test_bundled_models():
    assert check_models() == 13
