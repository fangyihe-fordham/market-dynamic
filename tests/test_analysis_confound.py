"""Phase 6 auction-confound helpers."""
from p116a.confound import agreement


def test_agreement_categories():
    assert agreement((-5, -8, -2), (-4, -7, -1)) == "agree: both significant"
    assert agreement((1, -2, 3), (2, -1, 4)) == "agree: neither significant"
    assert agreement((5, 1, 9), (-5, -9, -1)) == "disagree: opposite signs"
    assert agreement((5, -1, 9), (5, 1, 9)).startswith("disagree: only excl")
