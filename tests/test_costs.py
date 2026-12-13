import pytest

from src.routing.costs import transfer_cost


def test_first_boarding_is_free():
    assert transfer_cost(None, "R1", 300) == 0


def test_same_route_is_free():
    assert transfer_cost("R1", "R1", 300) == 0


def test_different_route_charges_penalty():
    assert transfer_cost("R1", "R2", 300) == 300


def test_custom_penalty_value():
    assert transfer_cost("R1", "R2", 45) == 45


def test_zero_penalty_makes_transfers_free():
    assert transfer_cost("R1", "R2", 0) == 0


def test_switching_back_also_charges_penalty():
    assert transfer_cost("R2", "R1", 300) == 300


def test_negative_penalty_raises_value_error():
    with pytest.raises(ValueError):
        transfer_cost("R1", "R2", -10)
