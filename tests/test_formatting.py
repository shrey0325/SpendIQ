import pytest

from spendiq.utils.formatting import format_money, format_percent


@pytest.mark.parametrize(
    "value, expected",
    [
        (1234.5, "₹1,234.50"),
        (-3260.95, "-₹3,260.95"),
        (0, "₹0.00"),
        (-0.001, "₹0.00"),
        (791172.94, "₹791,172.94"),
    ],
)
def test_format_money_values(value, expected):
    assert format_money(value) == expected


@pytest.mark.parametrize("value", [None, float("nan"), float("inf"), "abc"])
def test_format_money_missing_or_invalid(value):
    assert format_money(value) == "N/A"


@pytest.mark.parametrize(
    "value, expected",
    [(16.67, "+16.7%"), (-7.14, "-7.1%"), (0, "0.0%"), (-0.04, "0.0%")],
)
def test_format_percent_signed(value, expected):
    assert format_percent(value, signed=True) == expected


def test_format_percent_unsigned():
    assert format_percent(19.04) == "19.0%"
    assert format_percent(100) == "100.0%"


@pytest.mark.parametrize("value", [None, float("nan")])
def test_format_percent_missing(value):
    assert format_percent(value) == "N/A"