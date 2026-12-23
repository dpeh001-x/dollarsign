"""Offline tests for lowrisk.py — synthetic prices, no network.

Run:
    python test_lowrisk.py        (or: pytest test_lowrisk.py)
"""
from __future__ import annotations

import math
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lowrisk


# ─── Helpers ────────────────────────────────────────────────────────────
def _noise(rng: np.random.Generator, n: int, sd: float, block: int = 20) -> np.ndarray:
    """Zero-mean noise that returns to trend every `block` days, so a path can
    wobble but never wanders into a drawdown the test did not design."""
    x = rng.normal(0.0, sd, n)
    for i in range(0, n, block):
        x[i:i + block] -= x[i:i + block].mean()
    return x


def _synthetic_market(n_days: int = 1300, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A rising benchmark with two engineered sell-offs, plus stocks of known character."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-12-23", periods=n_days)
    rb = 0.0007 + _noise(rng, n_days, 0.008)
    rb[300:340] -= 0.006      # ~-19% slide, recovered about a year later
    rb[-40:-20] -= 0.007      # ~-12% slide near the end, not recovered
    cols = {"BENCH": rb}
    for i in range(N_CALM):   # steady, low-beta, positive drift
        cols[f"CALM{i}"] = 0.0005 + 0.25 * rb + _noise(rng, n_days, 0.004)
    for i in range(N_WILD):   # amplified market moves plus heavy noise
        cols[f"WILD{i}"] = 2.0 * rb + rng.normal(0.0, 0.02, n_days)
    adj = pd.DataFrame({k: 100 * np.exp(np.cumsum(v)) for k, v in cols.items()}, index=dates)
    adj["SHORT"] = adj["CALM0"].where(adj.index >= dates[-300])   # listed <3 years ago
    adj["GONE"] = adj["CALM1"].where(adj.index <= dates[-60])     # stopped trading
    div = pd.DataFrame(0.0, index=dates, columns=adj.columns)
    div.loc[dates[-100], "CALM0"] = 3.0
    return adj, adj.copy(), div


N_CALM, N_WILD = 8, 24   # 32 ranked stocks -> the safest quarter is exactly the 8 calm ones
CALM = [f"CALM{i}" for i in range(N_CALM)]
WILD = [f"WILD{i}" for i in range(N_WILD)]


@contextmanager
def _patched(**attrs):
    old = {k: getattr(lowrisk, k) for k in attrs}
    try:
        for k, v in attrs.items():
            setattr(lowrisk, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(lowrisk, k, v)


# ─── find_selloffs ──────────────────────────────────────────────────────
def test_find_selloffs_detects_recovered_ignores_small_and_keeps_open_fall():
    dates = pd.bdate_range("2024-01-01", periods=9)
    bench = pd.Series([100, 110, 99, 105, 111, 112, 106, 113, 90], index=dates, dtype=float)
    eps = lowrisk.find_selloffs(bench, threshold=0.08)
    assert len(eps) == 2
    first, second = eps
    assert (first.peak, first.trough, first.recovered) == tuple(d.date().isoformat() for d in dates[[1, 2, 4]])
    assert math.isclose(first.depth, 99 / 110 - 1)
    # the 112 -> 106 dip (-5.4%) is below the threshold and must not appear
    assert second.peak == dates[7].date().isoformat() and second.recovered is None
    assert math.isclose(second.depth, 90 / 113 - 1)


def test_find_selloffs_none_in_a_steady_climb():
    bench = pd.Series(np.linspace(100, 200, 50), index=pd.bdate_range("2024-01-01", periods=50))
    assert lowrisk.find_selloffs(bench, 0.08) == []


# ─── compute_metrics ────────────────────────────────────────────────────
def test_metrics_rank_calm_below_wild_and_drop_unusable_symbols():
    adj, close, div = _synthetic_market()
    m, selloffs = lowrisk.compute_metrics(adj, close, div, "BENCH", 0.08)

    assert "SHORT" not in m.index, "under three years of history must not be ranked"
    assert "GONE" not in m.index, "a symbol that stopped trading must not be ranked"
    assert len(selloffs) == 2, selloffs
    assert selloffs[0].recovered is not None and selloffs[1].recovered is None
    assert -0.25 < selloffs[0].depth < -0.15 and -0.16 < selloffs[1].depth < -0.08

    calm, wild = m.loc[CALM], m.loc[WILD]
    assert calm["risk_score"].max() < wild["risk_score"].min()
    assert calm["risk_rank"].max() < wild["risk_rank"].min()
    assert abs(calm["beta"].mean() - 0.25) < 0.1 and abs(wild["beta"].mean() - 2.0) < 0.25
    assert math.isclose(m.at["BENCH", "beta"], 1.0, abs_tol=1e-9)
    assert math.isnan(m.at["BENCH", "risk_score"]), "the benchmark is a yardstick, not a candidate"
    assert (m["worst_drop"] <= 0).all()

    # calm stocks fall less than the index in its sell-offs; wild ones fall more
    assert calm["avg_selloff"].mean() > m.at["BENCH", "avg_selloff"] > wild["avg_selloff"].mean()
    assert (calm["selloffs_beaten"] == calm["selloffs_seen"]).all()
    # trailing dividend yield = last-12-month dividends / price
    assert math.isclose(m.at["CALM0", "div_yield"], 3.0 / close["CALM0"].iloc[-1], rel_tol=1e-9)


def test_dividend_yield_counts_one_calendar_year_only():
    adj, close, div = _synthetic_market()
    last = adj.index[-1]
    div[:] = 0.0
    inside = adj.index[adj.index > last - pd.Timedelta(days=365)][0]      # first trading day in the window
    outside = adj.index[adj.index <= last - pd.Timedelta(days=365)][-1]   # last trading day before it
    div.loc[inside, "CALM2"] = 1.0
    div.loc[outside, "CALM2"] = 1.0    # last year's payment on almost the same date: must not be counted
    div.loc[last, "CALM2"] = 1.0
    m, _ = lowrisk.compute_metrics(adj, close, div, "BENCH", 0.08)
    assert math.isclose(m.at["CALM2", "div_yield"], 2.0 / close["CALM2"].iloc[-1], rel_tol=1e-9)
    assert m.at["CALM3", "div_yield"] == 0.0


def test_metrics_ignore_a_half_filled_latest_bar():
    adj, close, div = _synthetic_market()
    extra = adj.index[-1] + pd.offsets.BDay(1)
    adj.loc[extra] = np.nan
    adj.loc[extra, "CALM0"] = adj["CALM0"].iloc[-2] * 0.5   # stock printed, benchmark has not
    close.loc[extra], div.loc[extra] = adj.loc[extra], 0.0
    m, _ = lowrisk.compute_metrics(adj, close, div, "BENCH", 0.08)
    base, _ = lowrisk.compute_metrics(*_synthetic_market(), "BENCH", 0.08)
    assert math.isclose(m.at["CALM0", "worst_drop"], base.at["CALM0", "worst_drop"])
    assert math.isclose(m.at["CALM0", "price"], base.at["CALM0", "price"])


# ─── apply_gate ─────────────────────────────────────────────────────────
def _gate_frame() -> pd.DataFrame:
    base = dict(cagr3=0.10, cagr5=0.10, vs_ma200=0.02, selloffs_seen=5, selloffs_beaten=5)
    rows = {
        "GOOD": dict(base, risk_rank=1),
        "BLEED": dict(base, risk_rank=2, cagr5=0.01),
        "KNIFE": dict(base, risk_rank=3, vs_ma200=-0.12),
        "FOLLOWER": dict(base, risk_rank=4, selloffs_beaten=3),
        "NEW": dict(base, risk_rank=5, selloffs_seen=1, selloffs_beaten=1),
    }
    for i in range(6, 21):
        rows[f"RISKY{i}"] = dict(base, risk_rank=i)
    return pd.DataFrame.from_dict(rows, orient="index")


def test_gate_passes_only_safe_growing_uptrending_resilient_stocks():
    g = lowrisk.apply_gate(_gate_frame(), n_selloffs=5)
    assert g["passes"].sum() == 1 and bool(g.at["GOOD", "passes"])
    assert g.at["GOOD", "gate_note"] == ""
    assert g.at["BLEED", "gate_note"] == lowrisk.GATE_NOTES["return"]
    assert g.at["KNIFE", "gate_note"] == lowrisk.GATE_NOTES["trend"]
    assert g.at["FOLLOWER", "gate_note"] == lowrisk.GATE_NOTES["selloffs"]
    assert g.at["NEW", "gate_note"] == lowrisk.GATE_NOTES["selloffs"], "one sell-off seen out of five is too thin"
    assert g.at["RISKY6", "gate_note"] == lowrisk.GATE_NOTES["risk"], "20 stocks -> only ranks 1-5 are the safest quarter"


def test_gate_without_any_selloffs_does_not_block_on_them():
    g = lowrisk.apply_gate(_gate_frame().assign(selloffs_seen=0, selloffs_beaten=0), n_selloffs=0)
    assert bool(g.at["GOOD", "passes"]) and bool(g.at["FOLLOWER", "passes"])


# ─── Valuation ──────────────────────────────────────────────────────────
def test_valuation_uses_the_lower_pe_and_ignores_junk():
    assert lowrisk.valuation_pe(38.6, 22.6) == 22.6          # one-off charge inflating trailing
    assert lowrisk.valuation_pe(16.2, 25.6) == 16.2
    assert lowrisk.valuation_pe(float("nan"), 15.0) == 15.0
    assert lowrisk.valuation_pe(-4.0, 18.0) == 18.0          # negative earnings: not a usable P/E
    assert math.isnan(lowrisk.valuation_pe(None, float("nan")))
    assert lowrisk.valuation_label(22.6) == lowrisk.PRICEY
    assert lowrisk.valuation_label(lowrisk.PRICEY_PE) == lowrisk.PRICEY
    assert lowrisk.valuation_label(21.9) == lowrisk.FAIR
    assert lowrisk.valuation_label(float("nan")) == lowrisk.UNKNOWN


def test_shortlists_cap_sectors_and_leave_out_unpriced():
    F, P, U = lowrisk.FAIR, lowrisk.PRICEY, lowrisk.UNKNOWN
    rows = [  # (symbol, sector, valuation, passes)
        ("U1", "Utilities", F, True), ("S1", "Staples", P, True), ("U2", "Utilities", F, True),
        ("U3", "Utilities", F, True), ("U4", "Utilities", F, True), ("X1", "Health", U, True),
        ("F1", "Financials", F, True), ("N1", "Financials", F, False),
    ]
    t = pd.DataFrame(rows, columns=["symbol", "sector", "valuation", "passes"]).set_index("symbol")
    t["risk_rank"] = range(1, len(t) + 1)
    fair, pricey = lowrisk.build_shortlists(t)
    assert fair == ["U1", "U2", "U3", "F1"], "fourth utility is capped; unpriced and gate-failers are out"
    assert pricey == ["S1"]


def test_shortlists_fall_back_to_safest_when_no_valuation_at_all():
    t = pd.DataFrame({"sector": ["A", "A", "B"], "valuation": lowrisk.UNKNOWN, "passes": True,
                      "risk_rank": [1, 2, 3]}, index=["A1", "A2", "B1"])
    fair, pricey = lowrisk.build_shortlists(t)
    assert fair == ["A1", "A2", "B1"] and pricey == []


def test_fundamentals_retry_refused_lookups_and_omit_persistent_failures():
    calls: dict[str, int] = {}

    def fake(symbol: str):
        calls[symbol] = calls.get(symbol, 0) + 1
        if symbol == "DOWN" or (symbol == "FLAKY" and calls[symbol] == 1):
            return None                                       # request refused
        if symbol == "NOPE":
            return {"trailing_pe": np.nan, "forward_pe": np.nan}  # answered: no P/E exists
        return {"trailing_pe": 20.0, "forward_pe": 18.0}

    with _patched(_fetch_pe=fake):
        f = lowrisk.fetch_fundamentals(["OK", "FLAKY", "NOPE", "DOWN"], retry_waits=(0.0, 0.0))
    assert list(f.index) == ["OK", "FLAKY", "NOPE"]
    assert f.at["FLAKY", "forward_pe"] == 18.0 and calls["FLAKY"] == 2
    assert math.isnan(f.at["NOPE", "trailing_pe"]) and calls["NOPE"] == 1, "no P/E is an answer, not a failure"
    assert calls["DOWN"] == 3
    assert lowrisk.fetch_fundamentals([]).empty


# ─── screen(): cache + pending P/E ──────────────────────────────────────
def test_screen_caches_the_ranking_and_reprices_only_what_failed():
    adj, close, div = _synthetic_market()
    syms = [c for c in adj.columns if c != "BENCH"]
    universe = pd.DataFrame({"name": [f"{s} Corp" for s in syms],
                             "sector": ["Utilities" if s.startswith("CALM") else "Tech" for s in syms]},
                            index=pd.Index(syms, name="symbol"))
    market = lowrisk.Market("us", "Test", "unused.csv", "BENCH", "Bench", "$", 0.08)
    downloads, refuse = [], {"CALM0"}

    def fake_prices(symbols, **_):
        downloads.append(len(symbols))
        return adj, close, div

    def fake_pe(symbol):
        if symbol in refuse:
            return None
        return {"trailing_pe": 30.0, "forward_pe": 25.0} if symbol == "CALM1" else {"trailing_pe": 15.0, "forward_pe": 14.0}

    with tempfile.TemporaryDirectory() as tmp, _patched(
        CACHE_DIR=Path(tmp), MARKETS={"us": market}, load_universe=lambda _m: universe,
        fetch_prices=fake_prices, _fetch_pe=fake_pe,
        fetch_fundamentals=lambda s, **kw: _real_fundamentals(s, retry_waits=()),
    ):
        first = lowrisk.screen("us")
        passers = list(first.table[first.table["passes"]].index)
        assert sorted(passers) == CALM, f"exactly the calm stocks should pass the gate: {passers}"
        assert first.pending == ["CALM0"] and "CALM0" not in first.fair + first.pricey
        assert first.pricey == ["CALM1"]
        expected_fair = [s for s in passers if s not in ("CALM0", "CALM1")][:lowrisk.MAX_PER_SECTOR]
        assert first.fair == expected_fair, "safest first; every calm stock is a 'Utility' so the list is capped"
        assert len(list(Path(tmp).glob("lowrisk_us_*.json"))) == 1

        refuse.clear()                                   # Yahoo recovers
        second = lowrisk.screen("us")
        assert downloads == [len(syms) + 1], "prices must come from the day's cache, not a second download"
        assert second.pending == [] and second.table.at["CALM0", "valuation"] == lowrisk.FAIR
        assert "CALM0" in second.fair

        third = lowrisk.screen("us")                     # pure cache hit: identical result
        assert downloads == [len(syms) + 1]
        assert third.fair == second.fair and third.pricey == second.pricey and third.as_of == second.as_of
        cols = ["price", "risk_rank", "worst_drop", "avg_selloff", "pe", "valuation", "passes", "sector"]
        pd.testing.assert_frame_equal(third.table[cols], second.table[cols], check_dtype=False)
        assert [e.peak for e in third.selloffs] == [e.peak for e in second.selloffs]


_real_fundamentals = lowrisk.fetch_fundamentals


def test_universe_files_are_well_formed():
    for market in lowrisk.MARKETS.values():
        u = lowrisk.load_universe(market)
        assert len(u) > 50 and u.index.is_unique
        assert (u["name"].str.len() > 0).all() and (u["sector"].str.len() > 0).all()
        assert market.benchmark not in u.index
    assert lowrisk.load_universe(lowrisk.MARKETS["hk"]).index.str.fullmatch(r"\d{4,5}\.HK").all()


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
