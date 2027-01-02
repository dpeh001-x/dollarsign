"""Offline tests for signal_log.py's win rates and the daily report that shows them.

Run:
    python test_signal_log.py        (or: pytest test_signal_log.py)
"""
from __future__ import annotations

import json
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import daily_run
import forecast
import screener
import signal_log


@contextmanager
def journal(**calls: tuple[int, int]):
    """A journal of scored calls, e.g. long=(number, how many were right). Yields its folder."""
    rows = [
        {"run_date": "2026-11-02", "ticker": f"T{i}", "direction": direction, "proba": 0.7, "conf": 0.4, "spot": 100.0,
         "horizon_days": 10, "status": "scored", "outcome_return": 0.02 if i < right else -0.02,
         "hit": float(i < right), "scored_date": "2026-11-20"}
        for direction, (n, right) in calls.items() for i in range(n)
    ]
    with ExitStack() as stack, tempfile.TemporaryDirectory() as tmp:
        for name, file in (("SIGNALS_CSV", "signals.csv"), ("CALIBRATION_JSON", "calibration.json")):
            stack.enter_context(mock.patch.object(signal_log, name, Path(tmp) / file))
        if rows:
            pd.DataFrame(rows).to_csv(signal_log.SIGNALS_CSV, index=False)
        yield Path(tmp)


def test_without_live_results_the_rates_are_the_back_tested_ones():
    with journal():
        assert signal_log.get_calibrated_win("long") == 0.56 and signal_log.get_calibrated_win("short") == 0.49
        assert signal_log.win_rates()["long"]["live_n"] == 0


def test_up_and_down_calls_are_counted_apart():
    with journal(long=(1000, 700), short=(500, 100)):
        rates = signal_log.win_rates()
    assert rates["long"]["win"] == round((0.56 * 2000 + 700) / 3000, 4) and rates["long"]["live_win"] == 0.7
    assert rates["short"]["win"] == round((0.49 * 2000 + 100) / 2500, 4) and rates["short"]["live_n"] == 500


def test_one_lucky_month_hardly_moves_the_rate():
    with journal(long=(250, 215)):                                    # 86% right
        assert signal_log.get_calibrated_win("long") < 0.60


def test_rates_saved_by_an_earlier_version_are_not_used():
    with journal() as folder:
        old = {"bands": {"60%+": {"prior_win": 0.62, "posterior_win": 0.71}}}
        (folder / "calibration.json").write_text(json.dumps(old))
        assert signal_log.get_calibrated_win("long") == 0.56
        signal_log.calibrate()
        assert json.loads((folder / "calibration.json").read_text())["calls"]["long"]["win"] == 0.56


def test_the_daily_report_gives_each_call_the_rate_of_its_direction():
    call = lambda ticker, signal, proba: SimpleNamespace(
        ticker=ticker, signal=signal, proba=proba, confidence=abs(proba - 0.5) * 2, last_close=100.0, asset_class="equity")
    drawn = []

    def fake_cone(ticker, direction):
        drawn.append((ticker, direction))
        png = folder / "cone.png"
        png.write_bytes(b"png")
        return None, {"median_pct": 0.1, "p5_pct": -5.0, "p95_pct": 5.0}, png

    with journal() as folder, \
            mock.patch.object(screener, "screen", lambda **k: [call("UPP", "long", 0.9), call("DWN", "short", 0.1)]), \
            mock.patch.object(forecast, "forecast_ticker", fake_cone), \
            mock.patch.object(daily_run, "REPORTS_DIR", folder), mock.patch.object(sys, "argv", ["daily_run.py"]):
        assert daily_run.main() == 0
        page = (folder / "dashboard.html").read_text(encoding="utf-8")
    row = lambda ticker: page.split(f"<td>{ticker}</td>")[1].split("</tr>")[0]
    assert "<td>56.0%</td>" in row("UPP") and "<td>49.0%</td>" in row("DWN")       # the same 80% confidence
    assert sorted(drawn) == [("DWN", "short"), ("UPP", "long")]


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
