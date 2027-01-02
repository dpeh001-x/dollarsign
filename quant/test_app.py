"""Offline tests for app.py — the page follows its data, and the probability cone.

app.py is run headless through Streamlit's AppTest. Prices, the analyst view
and the slow models are replaced by fakes, so there is no network and each
page load takes well under a second.

Run:
    python test_app.py        (or: pytest test_app.py)
"""
from __future__ import annotations

import json
import logging
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import backtest
import forecast
import lowrisk
import ml
import regime
import signal_log
from data import analyst as analyst_src
from data import earnings as earnings_src
from data import macro as macro_src
from data import sessions
from data import sources

APP = Path(__file__).resolve().parent / "app.py"
RANGE_EXPANDER = "Typical price range over the next 30 {unit}"


# ─── Fakes ──────────────────────────────────────────────────────────────
def make_bars(n: int = 700, end: str = "2026-12-18", every_day: bool = False, seed: int = 3) -> pd.DataFrame:
    """OHLCV that hovers around 100 without drifting."""
    idx = pd.date_range(end=end, periods=n, freq="D" if every_day else "B", tz="UTC", name="date")
    rng = np.random.default_rng(seed)
    close = 100.0 * (1.0 + 0.004 * rng.standard_normal(n))
    return pd.DataFrame({
        "open": np.r_[close[0], close[:-1]],
        "high": close * 1.003,
        "low": close * 0.997,
        "close": close,
        "volume": 1_000_000.0 + 50_000.0 * rng.standard_normal(n),
    }, index=idx)


def next_day(bars: pd.DataFrame, close: float) -> pd.DataFrame:
    """The same history with one more session on the end."""
    day = bars.index[-1] + pd.offsets.BDay(1)
    row = pd.DataFrame(
        {"open": close, "high": close * 1.003, "low": close * 0.997, "close": close, "volume": 1_000_000.0},
        index=pd.DatetimeIndex([day], name="date"),
    )
    return pd.concat([bars, row])


def analyst_view(upside_pct: float = 20.0) -> analyst_src.AnalystView:
    target = 100.0 * (1 + upside_pct / 100)
    return analyst_src.AnalystView(
        mean_target=target, high_target=target * 1.2, low_target=target * 0.8, num_analysts=12,
        recommendation="buy", current_price=100.0, upside_pct=upside_pct,
        name="Test Corp", currency="USD", rec_mean=2.0,
    )


class FakePredictor:
    """Stands in for ml.EnsemblePredictor: answers with a set probability and counts fits."""
    proba = 0.5
    fits = 0

    def __init__(self, horizon: int = 10):
        self.horizon = horizon

    def fit(self, df, macro_df=None):
        type(self).fits += 1
        return self

    def predict_now(self, df, macro_df=None) -> dict:
        p = type(self).proba
        signal = "long" if p > 0.55 else "short" if p < 0.45 else "flat"
        return {"proba": p, "signal": signal, "confidence": abs(p - 0.5) * 2, "as_of": df.index[-1]}


class FakeWalkForward:
    """Stands in for ml.EnsembleWalkForward and counts runs; backtest.run is faked alongside.
    It is long on the bars listed in `long_at`, counted from the first."""
    runs = 0
    long_at: tuple[int, ...] = ()

    def __init__(self, **_):
        pass

    def positions(self, df, macro_df=None) -> pd.Series:
        type(self).runs += 1
        pos = pd.Series(0.0, index=df.index)
        pos.iloc[list(self.long_at)] = 1.0
        return pos


NO_EARNINGS = pd.DatetimeIndex([], tz="UTC")
PROVEN_EDGE = SimpleNamespace(metrics={"win_rate": 0.60, "sharpe": 1.0, "trades": 40, "total_return": 0.25})


def utc(day: int, hour: int, minute: int = 0) -> datetime:
    """A moment in December 2026, the month every fake bar here lives in."""
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc)


@contextmanager
def fake_world(bars: pd.DataFrame | None, proba: float = 0.5, analyst=analyst_view()):
    """Patch everything app.py reaches outside itself. Yields a dict whose
    "bars", "analyst", "earnings" and "now" entries can be swapped between page loads.

    With bars=None the real sources.get_bars is left in place, for tests that
    fake the download underneath it instead.
    """
    world = {"bars": bars, "analyst": analyst, "earnings": NO_EARNINGS,
             "now": utc(26, 12)}                                     # a Saturday after every fake bar
    FakePredictor.proba, FakePredictor.fits, FakeWalkForward.runs = proba, 0, 0
    st.cache_data.clear()
    with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
        patch = lambda obj, name, new: stack.enter_context(mock.patch.object(obj, name, new))
        patch(sessions, "now_utc", lambda: world["now"])
        if bars is not None:
            patch(sources, "get_bars", lambda *a, **k: world["bars"].copy())
        patch(macro_src, "get_vix", lambda *a, **k: pd.DataFrame(columns=["vix_level", "vix_change"]))
        # The trend classifier is not under test; a fixed calm regime keeps its veto out of the way.
        patch(regime, "label", lambda df: df.assign(regime="ranging"))
        patch(analyst_src, "get_analyst_view", lambda sym: world["analyst"])
        patch(earnings_src, "get_earnings_times", lambda sym: world["earnings"])
        patch(ml, "EnsemblePredictor", FakePredictor)
        patch(ml, "EnsembleWalkForward", FakeWalkForward)
        patch(backtest, "run", lambda *a, **k: PROVEN_EDGE)
        # An empty journal: the win rate comes from signal_log's built-in priors.
        patch(signal_log, "CALIBRATION_JSON", Path(tmp) / "calibration.json")
        patch(signal_log, "SIGNALS_CSV", Path(tmp) / "signals.csv")
        yield world


def load_page(symbol: str = "TEST") -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["sym_input"] = symbol
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def page_text(at: AppTest) -> str:
    return "\n".join(el.value for el in [*at.markdown, *at.caption])


def expander_labels(at: AppTest) -> list[str]:
    return [e.label for e in at.expander]


# ─── The page follows its data ──────────────────────────────────────────
def test_new_prices_replace_the_old_ones_and_are_rescored():
    """The bug this guards against: a symbol's first load used to be kept
    until the server restarted, however many days of prices arrived."""
    monday = make_bars()
    with fake_world(monday) as world:
        text = page_text(load_page())
        assert f"${monday['close'].iloc[-1]:,.2f}" in text
        assert "Close on Fri 18 Dec 2026" in text
        assert (FakePredictor.fits, FakeWalkForward.runs) == (3, 1)   # three horizons, one backtest

        load_page()                                                    # same data: nothing is recomputed
        assert (FakePredictor.fits, FakeWalkForward.runs) == (3, 1)

        world["bars"] = next_day(monday, close=123.45)
        text = page_text(load_page())
        assert "$123.45" in text and "Close on Mon 21 Dec 2026" in text
        assert (FakePredictor.fits, FakeWalkForward.runs) == (6, 2)   # new data: scored again


@contextmanager
def yahoo_serving(history: pd.DataFrame):
    """The real sources.get_bars over a temporary cache folder, with the
    download replaced by one that serves `history`. Yields the list of `end`
    dates it was asked for."""
    asked = []

    def download(symbol, start, end, timeframe="1Day"):
        asked.append(end)
        assert timeframe == "1Day"                      # the daily bars are complete: no hourly ones needed
        return history[history.index < pd.Timestamp(end, tz="UTC")].copy()   # Yahoo leaves the `end` day out

    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(sources, "CACHE_DIR", Path(tmp)), \
            mock.patch.object(sources, "SOURCE_ORDER_AUTO", ("yfinance",)), \
            mock.patch.object(sources, "_fetch_yfinance", download):
        yield asked


def test_hong_kong_close_shows_the_same_afternoon():
    """Wednesday 23 Dec in Hong Kong: Tuesday's close while the market is open,
    Wednesday's from 16:55, and the same page the next morning."""
    with fake_world(bars=None) as world, yahoo_serving(make_bars(end="2026-12-23")) as asked:
        world["now"] = utc(23, 3)                       # 11:00 in Hong Kong, market open
        assert "Close on Tue 22 Dec 2026" in page_text(load_page("0001.HK"))
        load_page("0001.HK")
        assert asked == ["2026-12-23"]                  # the second load read the file
        assert FakeWalkForward.runs == 1

        world["now"] = utc(23, 9)                       # 17:00 in Hong Kong, market shut
        assert "Close on Wed 23 Dec 2026" in page_text(load_page("0001.HK"))
        assert asked == ["2026-12-23", "2026-12-24"]
        assert FakeWalkForward.runs == 2                # the new close was scored

        world["now"] = utc(24, 0, 30)                   # 08:30 on Thursday, before the open
        assert "Close on Wed 23 Dec 2026" in page_text(load_page("0001.HK"))
        assert len(asked) == 2 and FakeWalkForward.runs == 2   # nothing new to fetch or score


def test_new_york_close_shows_that_evening():
    with fake_world(bars=None) as world, yahoo_serving(make_bars(end="2026-12-22")) as asked:
        world["now"] = utc(22, 21, 30)                  # 16:30 in New York: shut, but not settled
        assert "Close on Mon 21 Dec 2026" in page_text(load_page("TEST"))
        world["now"] = utc(22, 22, 5)                   # 17:05 in New York
        assert "Close on Tue 22 Dec 2026" in page_text(load_page("TEST"))
        assert asked == ["2026-12-22", "2026-12-23"]


def test_failed_analyst_lookup_is_tried_again_on_the_next_load():
    with fake_world(make_bars(), analyst=None) as world:
        text = page_text(load_page())
        assert "Could not load the analyst view" in text and "Test Corp" not in text

        world["analyst"] = analyst_view()
        text = page_text(load_page())
        assert "Wall Street Target (12-month)" in text and "Test Corp" in text


def test_empty_reply_from_yahoo_counts_as_a_failed_analyst_lookup():
    """Yahoo answers a refused request with an empty body, not an error."""
    with mock.patch("yfinance.Ticker", return_value=SimpleNamespace(info={})):
        assert analyst_src.get_analyst_view("AAPL") is None
    uncovered = {"shortName": "Bitcoin USD", "regularMarketPrice": 47983.5}
    with mock.patch("yfinance.Ticker", return_value=SimpleNamespace(info=uncovered)):
        view = analyst_src.get_analyst_view("BTC-USD")
    assert view is not None and view.mean_target is None and view.name == "Bitcoin USD"


def test_latest_row_without_prices_is_not_a_bar():
    """Yahoo lists the newest session before it has prices for it."""
    bars = make_bars(n=30)
    placeholder = next_day(bars, close=float("nan"))
    assert placeholder["close"].isna().iloc[-1]
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(sessions, "now_utc", lambda: utc(26, 12)), \
            mock.patch.object(sources, "CACHE_DIR", Path(tmp)), \
            mock.patch.object(sources, "_fetch_yfinance", lambda *a, **k: placeholder.copy()):
        fresh = sources.get_bars("0001.HK", "2026-01-01", "2026-12-22")
        assert fresh.index[-1] == bars.index[-1] and not fresh.isna().any().any()

        # A file saved before this rule existed still has the empty row in it.
        placeholder.to_parquet(sources._cache_path("0002.HK", "2026-01-01", "2026-12-22", "1Day"))
        cached = sources.get_bars("0002.HK", "2026-01-01", "2026-12-22")
        assert cached.index[-1] == bars.index[-1] and not cached.isna().any().any()


# ─── Probability cone ───────────────────────────────────────────────────
def test_buy_draws_the_cone_leaning_up():
    with fake_world(make_bars(), proba=0.8, analyst=analyst_view(+20.0)):
        at = load_page()
    text = page_text(at)
    assert '<div class="big-signal">BUY</div>' in text
    assert "Where the price could go: next 30 trading days" in text
    assert RANGE_EXPANDER.format(unit="trading days") not in expander_labels(at)   # shown outright
    assert "the paths lean up" in text and "After 10 trading days" in text
    assert "up predictions were right about 56% of the time (in back-tests; no live results" in text


def test_the_win_rate_is_the_same_however_confident_the_buy():
    """Confident calls were not right more often, so they must not lean the chart further."""
    tables = []
    for proba in (0.64, 0.95):
        with fake_world(make_bars(), proba=proba):
            text = page_text(load_page())
        assert '<div class="big-signal">BUY</div>' in text and "right about 56% of the time" in text
        tables.append(text.split("After 10 trading days")[1].split("</tr>")[0])
    assert tables[0] == tables[1]


def test_live_results_of_up_calls_update_the_win_rate():
    calls = pd.DataFrame({"run_date": "2026-11-02", "ticker": "TEST", "proba": 0.7, "conf": 0.4, "spot": 100.0,
                          "horizon_days": 10, "status": "scored", "outcome_return": 0.01, "scored_date": "2026-11-20",
                          "direction": ["long"] * 1000 + ["short"] * 500, "hit": [1.0] * 800 + [0.0] * 700})
    with fake_world(make_bars(), proba=0.8):
        calls.to_csv(signal_log.SIGNALS_CSV, index=False)
        text = page_text(load_page())
    # (0.56 * 2000 + 800) / (2000 + 1000); the 500 down calls say nothing about an up call
    assert "right about 64% of the time (the back-tested rate, updated with 1000 live results)" in text


def test_a_lean_down_is_a_hold_and_never_a_sell():
    """As strong a down call as there is: the model, analysts and past trades all agree."""
    with fake_world(make_bars(), proba=0.05, analyst=analyst_view(-20.0)):
        at = load_page()
    text = page_text(at)
    assert '<div class="big-signal">HOLD</div>' in text and '<div class="big-signal">SELL</div>' not in text
    assert "leans down, but that is not a reason to sell" in text
    assert "this is not a signal to sell" in text and "Stop loss" not in text
    assert RANGE_EXPANDER.format(unit="trading days") in expander_labels(at) and "No lean either way" in text


def test_buy_is_shown_next_to_how_often_the_stock_rises_anyway():
    """A steady climber with one dip: 100 of its last 200 bars are enough to count by hand."""
    bars = make_bars(n=700)
    path = np.r_[np.linspace(100, 150, 600), np.linspace(149, 130, 50), np.linspace(131, 160, 50)]
    bars[["open", "high", "low", "close"]] = np.c_[path, path * 1.001, path * 0.999, path]
    tested = path[500:]                                       # the first 500 only train the model
    rose = tested[10:] > tested[:-10]
    ups = (505, 510, 600, 695)                                # up, up, down, and one whose outcome is not known yet
    with fake_world(bars, proba=0.8), mock.patch.object(FakeWalkForward, "long_at", ups):
        text = page_text(load_page())
    assert '<div class="big-signal">BUY</div>' in text
    since = bars.index[500]
    assert f"On any day since {since:%B %Y}, TEST was higher 10 trading days later {rose.mean()*100:.0f}% of the time." in text
    assert "After the model leaned up: 67%." in text          # two of the three with a known outcome
    assert f"The stock rose {rose.mean()*100:.0f}% of the time anyway." in text          # under the chart too
    assert f"Simply holding it returned {(tested[-1] / tested[0] - 1)*100:+.1f}%" in text


def test_the_page_claims_no_proven_edge():
    for proba in (0.8, 0.5, 0.05):
        with fake_world(make_bars(), proba=proba):
            text = page_text(load_page()).lower()
        assert not [w for w in ("verified", "proven", "win rate") if w in text], proba


def test_hold_keeps_an_unleaning_range_in_an_expander():
    with fake_world(make_bars(), proba=0.5):
        at = load_page()
    text = page_text(at)
    assert '<div class="big-signal">HOLD</div>' in text
    assert RANGE_EXPANDER.format(unit="trading days") in expander_labels(at)
    assert "No lean either way" in text and "lean up" not in text and "lean down" not in text


def test_up_calls_are_counted_from_known_outcomes_only():
    close = pd.Series([1.0, 2.0, 3.0, 2.0, 1.0, 2.0])
    longs = lambda *at: pd.Series([1.0 if i in at else 0.0 for i in range(6)])
    # two bars later: up, equal, down, equal, then two not known yet
    assert backtest.rise_rates(close, longs(0, 2, 5), 2) == {"any_day": 0.25, "after_up": 0.5, "up_days": 2}
    assert backtest.rise_rates(close, -longs(0), 2)["after_up"] is None        # a down call is not an up call
    assert backtest.rise_rates(close.iloc[:2], longs(0), 2) == {"any_day": None, "after_up": None, "up_days": 0}


def test_symbols_that_trade_at_weekends_count_calendar_days():
    with fake_world(make_bars(every_day=True), proba=0.5):
        at = load_page("BTC-USD")
    assert RANGE_EXPANDER.format(unit="days") in expander_labels(at)
    assert "After 10 days" in page_text(at)


def test_cone_lean_matches_the_win_rate():
    """The share of simulated paths that are up after the edge horizon is the win rate."""
    spot, days = 100.0, forecast.EDGE_HORIZON_DAYS
    up = forecast.simulate_cone(spot, 0.015, 0.60, "long", days=days)
    down = forecast.simulate_cone(spot, 0.015, 0.60, "short", days=days)
    flat = forecast.simulate_cone(spot, 0.015, 0.60, "flat", days=days)
    assert up["p50"].iloc[-1] > spot > down["p50"].iloc[-1]
    assert abs(flat["p50"].iloc[-1] / spot - 1) < 0.002
    for cone in (up, down, flat):
        row = cone.iloc[-1]
        assert row["p5"] < row["p25"] < row["p50"] < row["p75"] < row["p95"]


def test_cone_width_does_not_shrink_after_one_calm_month():
    """A calm month says little about the next one: the width also counts the past quarter and year."""
    rng = np.random.default_rng(5)
    price = lambda moves: pd.Series(100.0 * np.exp(np.cumsum(moves)))
    usual, calm = rng.normal(0, 0.02, 280), rng.normal(0, 0.005, 20)
    before, after = forecast.daily_volatility(price(usual)), forecast.daily_volatility(price(np.r_[usual, calm]))
    assert 0.017 < before < 0.023
    assert 2 * 0.005 < after < before                                 # narrower, but far from the calm month's 0.005
    assert forecast.daily_volatility(price(usual[:40])) > 0.012       # a short history uses what there is
    assert np.isnan(forecast.daily_volatility(price(usual[:10])))     # too short: the page says so
    with_gap = price(usual); with_gap.iloc[100] = np.nan
    assert forecast.daily_volatility(with_gap) > 0


# ─── Earnings days in the cone ──────────────────────────────────────────
def reports(*days: str) -> pd.DatetimeIndex:
    """Announcements at 16:00 in New York, after the close: the next session moves."""
    return pd.DatetimeIndex([f"{d} 16:00" for d in days]).tz_localize("America/New_York").tz_convert("UTC")


PAST_REPORTS = ("2025-12-17", "2026-03-18", "2026-06-17", "2026-09-16", "2026-12-09")


def jumpy_bars(jump: float = 0.08) -> pd.DataFrame:
    """make_bars, with a move of `jump` up or down on the session after each of PAST_REPORTS."""
    bars = make_bars()
    for sign, day in zip((1, -1, 1, -1, 1), PAST_REPORTS):
        after = bars.index > pd.Timestamp(day, tz="UTC")
        bars.loc[after, ["open", "high", "low", "close"]] *= np.exp(sign * jump)
    return bars


def cone_chart_spec(at: AppTest) -> str:
    """The Vega-Lite text of the page's last chart, the cone."""
    return (at.get("vega_lite_chart") or at.get("arrow_vega_lite_chart"))[-1].proto.spec


def range_after_30(text: str) -> float:
    """Width of the 90% range after 30 sessions, in percent, from the table under the chart."""
    row = text.split("After 30 trading days")[1].split("</tr>")[0]
    low, high = row.split('class="lr-sub">')[3].split("</div>")[0].replace("%", "").split(" to ")
    return float(high) - float(low)


def test_the_range_widens_on_the_day_earnings_are_due():
    with fake_world(jumpy_bars()) as world:
        world["earnings"] = reports(*PAST_REPORTS, "2027-01-13")
        due = load_page()
        world["earnings"] = reports(*PAST_REPORTS)
        st.cache_data.clear()
        none_due = load_page()
    text, quiet = page_text(due), page_text(none_due)
    assert "Earnings are expected around Wed 13 Jan 2027." in text
    assert "a move of about 8.0% on the day (as this stock did on its last 5 earnings days)" in text
    assert "a day, leaving out earnings days)" in text
    marks = lambda at: [m for m in json.loads(cone_chart_spec(at))["layer"] if m["mark"].get("text") == "Earnings"]
    assert len(marks(due)) == 1 and marks(none_due) == []
    assert "No earnings date is listed for the next 30 trading days." in quiet
    assert range_after_30(text) > 1.5 * range_after_30(quiet) > 0


def test_without_earnings_dates_the_page_says_what_is_missing():
    with fake_world(jumpy_bars()) as world:
        world["earnings"] = None                                      # the lookup failed
        text = page_text(load_page())
        assert "Earnings dates could not be loaded just now" in text and "After 30 trading days" in text
        world["earnings"] = reports(*PAST_REPORTS, "2027-01-13")
        assert "Earnings are expected around" in page_text(load_page())       # the failure was not remembered
        world["earnings"] = NO_EARNINGS                               # a fund: nothing to say
        st.cache_data.clear()
        assert "arnings" not in page_text(load_page())


def test_a_stock_with_few_past_reports_gets_a_typical_earnings_day():
    with fake_world(make_bars()) as world:
        world["earnings"] = reports("2026-09-16", "2027-01-13")
        text = page_text(load_page())
    assert "a guess from other stocks, because too few of its past earnings days are known" in text


def test_past_earnings_days_size_the_next_one_and_not_the_ordinary_days():
    closes = jumpy_bars()["close"]
    past = earnings_src.past_sessions("TEST", reports(*PAST_REPORTS), closes.index)
    ordinary, jumps_in = forecast.daily_volatility(closes, past), forecast.daily_volatility(closes)
    assert np.isclose(ordinary, forecast.daily_volatility(make_bars()["close"], past), rtol=0.01)     # the jumps leave no trace
    assert jumps_in > 1.5 * ordinary
    size, seen = forecast.earnings_day_volatility(closes, past, ordinary)
    assert seen == 5 and 0.075 < size < 0.085
    assert forecast.earnings_day_volatility(closes, past[:3], ordinary) == (forecast.EARNINGS_DAY_MULTIPLE * ordinary, 0)


def test_an_earnings_day_widens_the_cone_from_that_day_and_keeps_the_lean():
    plain = forecast.simulate_cone(100.0, 0.01, 0.60, "long")
    due = forecast.simulate_cone(100.0, 0.01, 0.60, "long", day_vols={6: 0.05})
    width = lambda cone, day: np.log(cone["p95"] / cone["p5"]).iloc[day]
    assert width(due, 5) / width(plain, 5) < 1.05 and width(due, 6) / width(plain, 6) > 1.9
    # 6 of 10 paths are up at the horizon, whatever the days in it are like: 4 of 10 are below the last close.
    horizon = np.log(due.iloc[forecast.EDGE_HORIZON_DAYS] / 100.0)
    spread = np.sqrt(9 * 0.01 ** 2 + 0.05 ** 2)
    assert np.isclose(horizon["p50"], spread * 0.2533, atol=0.002)            # 0.2533: 60% of a normal curve lies below it


# ─── Streamlit's own API ────────────────────────────────────────────────
def low_risk_result() -> lowrisk.LowRiskScreen:
    """Two ranked stocks: enough to draw every part of the low-risk panel."""
    numbers = {col: 0.1 for col in lowrisk._NUMERIC_COLS} | {"price": 100.0, "pe": 15.0}
    row = numbers | {"name": "Steady Corp", "sector": "Utilities", "valuation": lowrisk.valuation_label(15.0),
                     "passes": True, "gate_note": "", "selloffs_seen": 1, "selloffs_beaten": 1}
    table = pd.DataFrame([row | {"risk_rank": 1}, row | {"risk_rank": 2}], index=["AAA", "BBB"])
    return lowrisk.LowRiskScreen(
        market="us", as_of="2026-12-18", table=table, benchmark=dict(numbers), median=dict(numbers),
        selloffs=[lowrisk.Selloff("2026-01-05", "2026-02-05", -0.10, None)], fair=["AAA", "BBB"],
    )


def test_the_page_uses_nothing_streamlit_is_about_to_remove():
    """Streamlit is not pinned, so an argument it has retired works, with a
    warning in the server log, until a rebuild installs the version without it
    and the page stops loading."""
    warnings: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: warnings.append(record.getMessage())
    log = logging.getLogger("streamlit.deprecation_util")
    log.addHandler(handler)
    try:
        with fake_world(make_bars(), proba=0.8), mock.patch.object(lowrisk, "screen", lambda *a, **k: low_risk_result()):
            at = AppTest.from_file(str(APP), default_timeout=60)
            at.session_state["sym_input"] = "TEST"
            at.session_state["lr_requested"] = {"us"}
            at.run()
    finally:
        log.removeHandler(handler)
    assert not at.exception and not at.error, [e.value for e in [*at.exception, *at.error]]
    # Every kind of element that takes a width was really drawn.
    keys = {b.key for b in at.button}
    assert {"lr_run", "lr_pick_us_AAA", "chip_SPY"} <= keys, keys
    assert len(at.dataframe) == 1 and len(at.get("vega_lite_chart") or at.get("arrow_vega_lite_chart")) == 2
    assert warnings == []
    # Buttons accept this one without a warning, so the log alone would miss it there.
    assert "use_container_width" not in APP.read_text(encoding="utf-8")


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
