"""SafetyLayer — the last gate before any order (contract v2 section 8).

FAIL-CLOSED: any invalid, missing, or nonsensical input REJECTS the order.
There is no input for which "I can't tell" resolves to "trade anyway".
Only an explicit (True, "ok") allows execution; every rejection carries a
machine-readable reason for the decision log.
"""
import numpy as np


def _bad(v):
    """True when v is None, NaN, or otherwise not a finite number."""
    try:
        return v is None or not np.isfinite(float(v))
    except (TypeError, ValueError):
        return True


class SafetyLayer:
    def __init__(self, max_order_fraction=.25, max_daily_loss=.05):
        self.max_order_fraction = float(max_order_fraction)
        self.max_daily_loss = float(max_daily_loss)
        self.enabled = True

    def validate(self, portfolio_value, order_value, daily_return,
                 price_age_seconds, max_price_age=120):
        """Return (ok, reason). Any invalid input fails closed.

        - portfolio_value: must be a finite positive number
        - order_value: must be finite and >= 0 (negative is nonsensical);
          must respect the per-order fraction cap
        - daily_return: must be finite (None/NaN rejected — an unmeasurable
          day is not a safe day); bounded by the daily-loss limit
        - price_age_seconds: must be finite and >= 0; age above
          max_price_age means the market data is stale -> no new order
        """
        if not self.enabled:
            return False, "safety disabled"
        if _bad(portfolio_value) or float(portfolio_value) <= 0:
            return False, "invalid portfolio value"
        if _bad(order_value) or float(order_value) < 0:
            return False, "invalid order value"
        if _bad(daily_return):
            return False, "invalid daily return"
        if _bad(price_age_seconds) or float(price_age_seconds) < 0:
            return False, "invalid price age"
        if float(price_age_seconds) > max_price_age:
            return False, "stale market data"
        if float(order_value) > float(portfolio_value) * self.max_order_fraction:
            return False, "order too large"
        if float(daily_return) <= -self.max_daily_loss:
            return False, "daily loss limit"
        return True, "ok"

    def emergency_stop(self):
        self.enabled = False
