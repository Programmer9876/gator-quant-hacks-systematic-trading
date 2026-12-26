"""A series that has never moved gives no signal (src/lib/signals.py). Needs no trading calendar, so it runs everywhere."""
import numpy as np
import pandas as pd
import pytest

from src.lib import signals as sig


@pytest.mark.parametrize("past_only", [True, False])
@pytest.mark.parametrize("value", [0.1, 0.2, 0.07, 5.0, -0.3, 1e9 + 0.1, 0.0])
def test_expanding_z_of_a_value_that_never_changes_is_no_signal(value, past_only):
    """Rounding in the running sums must not turn "the same as ever" into z = -infinity and the largest position."""
    months = [f"{2001 + i // 12}-{i % 12 + 1:02d}" for i in range(40)]
    z = sig.expanding_z(pd.Series(value, index=months), past_only=past_only)
    assert z.isna().all() and (sig.size_from_z(z) == 0).all()
    # A history that has moved once counts again, and exactly as before.
    vals = np.full(40, value)
    vals[20:] += max(abs(value), 1.0) * np.random.default_rng(1).normal(size=20)
    z = sig.expanding_z(pd.Series(vals, index=months), past_only=past_only)
    assert z.iloc[:20].isna().all() and np.isfinite(z.iloc[22:]).all()
    k = 39 if past_only else 40
    assert z.iloc[39] == pytest.approx((vals[39] - vals[:k].mean()) / vals[:k].std(ddof=1), rel=1e-6)
