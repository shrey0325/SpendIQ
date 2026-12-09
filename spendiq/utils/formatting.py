"""Small display helpers shared by the Streamlit pages."""

import math

CURRENCY = "₹"
NOT_AVAILABLE = "N/A"


def _to_finite_float(value):
    """Return value as a float, or None if it is missing, not a number, NaN or inf."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def format_money(value) -> str:
    """Format an amount like ₹1,234.50. Negatives put the sign first: -₹3,260.95.

    Missing or invalid values show as "N/A".
    """
    number = _to_finite_float(value)
    if number is None:
        return NOT_AVAILABLE
    rounded = round(number, 2)
    if rounded == 0:  # avoids "-₹0.00"
        rounded = 0.0
    sign = "-" if rounded < 0 else ""
    return f"{sign}{CURRENCY}{abs(rounded):,.2f}"


def format_percent(value, signed: bool = False) -> str:
    """Format a percentage with one decimal, like 19.0% (or +16.7% when signed).

    Missing or invalid values show as "N/A".
    """
    number = _to_finite_float(value)
    if number is None:
        return NOT_AVAILABLE
    rounded = round(number, 1)
    if rounded == 0:  # avoids "-0.0%" and "+0.0%"
        return "0.0%"
    return f"{rounded:+.1f}%" if signed else f"{rounded:.1f}%"