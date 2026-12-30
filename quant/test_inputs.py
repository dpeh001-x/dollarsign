"""Offline tests for the model's inputs (indicators.py, ml.make_features).

The app downloads four years up to the last close, so the first day of the
history moves every day. What the model is told about a day must not depend
on it.

Run:
    python test_inputs.py        (or: pytest test_inputs.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import indicators
import ml

# The regime columns are left out: regime.py sorts the days of a history into
# groups by comparing them with each other, so those do follow the history.
INPUTS = [c for c in ml.FEATURE_COLS if not c.startswith("regime_")]


def make_bars(n: int = 700, seed: int = 4) -> pd.DataFrame:
    """A drifting price with volume that is larger on some days than others."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, n)))
    return pd.DataFrame({
        "open": close * np.exp(rng.normal(0, 0.005, n)),
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": np.round(1e6 * np.exp(rng.normal(0, 0.4, n))),
    }, index=pd.date_range(end="2026-12-18", periods=n, freq="B", tz="UTC", name="date"))


def inputs(bars: pd.DataFrame) -> pd.DataFrame:
    return ml.make_features(indicators.attach_all(bars))[INPUTS]


def test_inputs_do_not_depend_on_the_day_the_history_starts():
    bars = make_bars()
    whole = inputs(bars).iloc[-100:]
    assert whole.notna().all(axis=None)
    for later in (1, 30, 250):
        shorter = inputs(bars.iloc[later:]).iloc[-100:]
        moved = ((shorter - whole).abs() / whole.std().replace(0, 1.0)).max()
        assert moved.max() < 1e-3, f"history starting {later} sessions later: {moved[moved >= 1e-3].round(3).to_dict()}"


def test_no_input_needs_more_history_than_the_52_week_high():
    """Days without every input are not trained on, so a longer window would cost some."""
    f = inputs(make_bars())
    assert f.notna().all(axis=1).idxmax() == f["hi52_dist"].first_valid_index() == f.index[251]


def test_obv_is_the_share_of_volume_on_rising_days():
    bars = pd.DataFrame({"close": [10.0, 11.0, 10.5, 10.5, 12.0], "volume": [900.0, 300.0, 100.0, 400.0, 200.0]})
    got = indicators.obv(bars, length=3)
    # The first bar has no day before it, so the first full window ends on the fourth.
    assert got.isna().tolist() == [True, True, True, False, False]
    assert np.isclose(got[3], (300 - 100 + 0) / 800) and np.isclose(got[4], (-100 + 0 + 200) / 700)
    rising = make_bars().assign(close=np.arange(1.0, 701.0))
    assert np.allclose(indicators.obv(rising).dropna(), 1.0)


def test_vwap_averages_the_window_or_the_day():
    hours = pd.DatetimeIndex(["2026-12-17 15:00", "2026-12-17 16:00", "2026-12-18 15:00", "2026-12-18 16:00"], tz="UTC")
    price = [10.0, 20.0, 30.0, 40.0]
    bars = pd.DataFrame({"high": price, "low": price, "close": price, "volume": [1.0, 3.0, 1.0, 1.0]}, index=hours)
    window = indicators.vwap(bars, length=2)
    assert np.isnan(window.iloc[0]) and np.allclose(window.iloc[1:], [17.5, 22.5, 35.0])
    assert np.allclose(indicators.vwap(bars, reset_daily=True), [10.0, 17.5, 30.0, 35.0])


def test_days_without_trading_do_not_blank_the_inputs():
    """A halted share has bars with no volume. A series with none at all (an
    index, a currency) has no such input, rather than an infinite one."""
    halted = make_bars()
    halted.iloc[-15:-5, halted.columns.get_loc("volume")] = 0.0
    assert np.isfinite(inputs(halted).iloc[-15:].to_numpy(dtype=float)).all()
    never = inputs(make_bars().assign(volume=0.0))
    assert never["obv_norm"].isna().all() and never["vwap_dist"].isna().all()


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok    {name}")
            except Exception as e:  # noqa: BLE001 - report every failure, then exit non-zero
                failed += 1
                print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{'all passed' if not failed else f'{failed} failed'}")
    sys.exit(1 if failed else 0)
