"""
calculator.py
=============
The money part of the project: annual savings and payback period.

    Annual Savings (Rs/year) = Annual Generation (kWh) x Electricity Tariff (Rs/kWh)
    Payback Period (years)   = Installation Cost (Rs) / Annual Savings (Rs/year)

Assumptions (also shown in the app and the report):
    constant tariff, no panel degradation, no maintenance or financing cost,
    no change in electricity consumption, no subsidy unless the user deducts it
    from the installation cost.
"""


def _check_non_negative(value, name):
    """Helper: make sure a value is a non-negative finite number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if number != number or number in (float("inf"), float("-inf")):   # NaN / infinity
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if number < 0:
        raise ValueError(f"{name} cannot be negative, got {number}")
    return number


def calculate_annual_savings(annual_generation_kwh, tariff_per_kwh):
    """Annual Savings = Annual Generation x Tariff."""
    generation = _check_non_negative(annual_generation_kwh, "annual generation")
    tariff = _check_non_negative(tariff_per_kwh, "tariff")
    return generation * tariff


def calculate_payback_period(installation_cost, annual_savings):
    """
    Payback Period = Installation Cost / Annual Savings   (in years).

    Zero (or negative) savings can never repay the cost, so instead of dividing
    by zero this function returns None.  The app shows "Not recoverable" for None.
    """
    cost = _check_non_negative(installation_cost, "installation cost")
    try:
        savings = float(annual_savings)
    except (TypeError, ValueError):
        raise ValueError(f"annual savings must be a number, got {annual_savings!r}")
    if savings <= 0:
        return None
    return cost / savings


def payback_summary(annual_generation_kwh, tariff_per_kwh, installation_cost):
    """One call that returns everything the app needs as a dictionary."""
    savings = calculate_annual_savings(annual_generation_kwh, tariff_per_kwh)
    years = calculate_payback_period(installation_cost, savings)
    return {
        "annual_generation_kwh": float(annual_generation_kwh),
        "annual_savings": savings,
        "payback_years": years,          # None when savings are zero
        "installation_cost": float(installation_cost),
    }


def format_inr(amount):
    """
    Format a number in Indian style with the rupee sign, e.g. 350000 -> '₹3,50,000'.
    (Indian grouping: last three digits, then groups of two.)
    """
    amount = int(round(float(amount)))
    sign = "-" if amount < 0 else ""
    digits = str(abs(amount))
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join(groups + [tail])
    return f"₹{sign}{digits}"


def format_payback(years):
    """Readable text for a payback period; handles None (no savings)."""
    if years is None:
        return "Not recoverable"
    return f"{years:.1f} years"


def payback_in_years_and_months(years):
    """6.54 -> '6 years 6 months'.  Returns 'not recoverable' for None."""
    if years is None:
        return "not recoverable"
    total_months = int(round(years * 12))
    y, m = divmod(total_months, 12)
    return f"{y} years {m} months"
