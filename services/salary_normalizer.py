"""Salary normalisation to one currency and one period (annual). No LLM.

Adzuna gives salary_min / salary_max as numbers with no explicit period. We infer
the period from magnitude per currency (e.g. 15 GBP is hourly, 3,000 GBP is monthly)
and annualise with stated assumptions. Missing salaries are excluded, never zero.
Adzuna's *predicted* salaries are excluded because the employer did not disclose them.
"""
HOURS_PER_YEAR = 2080   # 40 h/week x 52 weeks
MONTHS_PER_YEAR = 12

# currency -> (max plausible hourly value, max plausible monthly value); above that = annual
PERIOD_THRESHOLDS = {
    "INR": (2_000, 100_000),
    "BRL": (300, 20_000), "MXN": (1_000, 60_000), "ZAR": (1_000, 60_000), "PLN": (300, 20_000),
}
DEFAULT_THRESHOLDS = (300, 10_000)   # GBP, USD, EUR, AUD, CAD, SGD, NZD, CHF

ASSUMPTION = (f"Salaries were annualised: values that look hourly x{HOURS_PER_YEAR} h/yr (40h x 52w), "
              f"monthly x{MONTHS_PER_YEAR}. Period is inferred from magnitude because Adzuna does not report it. "
              "Range midpoints are used per posting. Advertised pay is not the same as offered pay.")


def infer_period(value: float, currency: str | None) -> str:
    hourly_max, monthly_max = PERIOD_THRESHOLDS.get(currency or "", DEFAULT_THRESHOLDS)
    if value <= hourly_max:
        return "hourly"
    if value <= monthly_max:
        return "monthly"
    return "annual"


def annualise(value: float, period: str) -> float:
    return value * {"hourly": HOURS_PER_YEAR, "monthly": MONTHS_PER_YEAR}.get(period, 1)


def normalise_salary(posting: dict) -> dict | None:
    """Return {'annual', 'period', 'currency'} or None if no usable disclosed salary."""
    if posting.get("salary_is_predicted"):
        return None
    lo, hi = posting.get("salary_min"), posting.get("salary_max")
    vals = [float(v) for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return None
    mid = sum(vals) / len(vals)
    period = infer_period(mid, posting.get("salary_currency"))
    return {"annual": round(annualise(mid, period), 2), "period": period,
            "currency": posting.get("salary_currency")}


def percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 1]."""
    if not sorted_vals:
        raise ValueError("empty")
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)
