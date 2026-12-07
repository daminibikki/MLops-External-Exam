
import pytest

def validate_input(active_chargers, cooling_efficiency):

    if not 2 <= active_chargers <= 24:
        raise ValueError("Active chargers must be between 2 and 24")

    if not 45 <= cooling_efficiency <= 100:
        raise ValueError("Cooling efficiency must be between 45 and 100")

    return True


# Valid input tests

def test_valid_input():
    assert validate_input(10, 80) is True


def test_minimum_valid_input():
    assert validate_input(2, 45) is True


# Invalid input tests

def test_invalid_chargers_low():
    with pytest.raises(ValueError):
        validate_input(1, 80)


def test_invalid_chargers_high():
    with pytest.raises(ValueError):
        validate_input(25, 80)


def test_invalid_cooling_low():
    with pytest.raises(ValueError):
        validate_input(10, 44)


def test_invalid_cooling_high():
    with pytest.raises(ValueError):
        validate_input(10, 101)
