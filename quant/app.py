"""Streamlit app: pick a stock, get a clean recommendation.

Design copies the patterns of the major finance sites:
  - Yahoo Finance: color-coded rating, analyst gauge, low/avg/high target range
  - Robinhood: minimalist cards, green/red price cues, zero clutter
  - Google Finance: one-tap popular tickers, instant results (no submit button)

Covers US stocks/ETFs, Hong Kong stocks (.HK — type "700" or "0700.HK"),
and crypto (BTC-USD).

Shows three things:
  1. Trend (regime classifier + 20-day slope)
  2. Buy / Hold (ML model, gated by its past trades + trend + analysts), next to
     how often the stock rises anyway. There is no Sell: see gated_signal.
  3. Target price (Wall Street analyst consensus with gauge)

Under the recommendation: a probability cone (forecast.py), a fan of simulated
price paths for the next 30 sessions, wider from the day earnings are due.

Plus a "Find low-risk stocks" panel (lowrisk.py): ranks the S&P 500 or the
Hang Seng by how steady each stock has been, and separates the safe names
that are fairly priced from the ones that are expensive right now.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import html
import sys
import warnings
from datetime import date, timedelta
from pathlib import Path

warnings.filterwarnings("ignore", message="X does not have valid feature names")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import altair as alt
import pandas as pd
import streamlit as st

from data import sources
from data import sessions
from data import macro as macro_src
from data import analyst as analyst_src
from data import earnings as earnings_src
import indicators
import regime
import ml
import backtest
import forecast
import lowrisk
import signal_log

st.set_page_config(page_title="Long or Short?", page_icon="$", layout="centered")

# ─── CSS: Robinhood-style minimal cards ───
st.markdown(
    """
    <style>
    .big-card {
        padding: 28px 24px;
        border-radius: 16px;
        margin: 10px 0;
        text-align: center;
    }
    .buy   { background: #052e1a; border: 2px solid #16a34a; color: #86efac; }
    .hold  { background: #1a1a1a; border: 2px solid #6b7280; color: #d1d5db; }
    .big-signal   { font-size: 52px; font-weight: 800; letter-spacing: 2px; }
    .big-caption  { font-size: 14px; opacity: 0.85; margin-top: 6px; }
    .stat-row { display: flex; justify-content: space-around; margin-top: 14px; }
    .stat-val { font-size: 20px; font-weight: 700; }
    .stat-lbl { font-size: 11px; opacity: 0.7; text-transform: uppercase; letter-spacing: 1px; }
    .price-up   { color: #4ade80; }
    .price-down { color: #f87171; }
    .gauge-wrap { margin: 14px 30px 4px 30px; }
    .gauge-bar {
        position: relative; height: 10px; border-radius: 5px;
        background: linear-gradient(90deg, #16a34a, #84cc16, #eab308, #f97316, #dc2626);
    }
    .gauge-dot {
        position: absolute; top: -5px; width: 6px; height: 20px;
        background: #fff; border-radius: 3px; box-shadow: 0 0 6px rgba(0,0,0,.6);
    }
    .gauge-labels {
        display: flex; justify-content: space-between;
        font-size: 10px; opacity: 0.6; margin-top: 6px;
        text-transform: uppercase; letter-spacing: 0.5px;
    }
    .lr-wrap { overflow-x: auto; margin: 2px 0 12px 0; }
    .lr-table { width: 100%; border-collapse: collapse; font-size: 14px; }
    .lr-table th, .lr-table td {
        border: none !important; border-bottom: 1px solid rgba(128,128,128,.22) !important;
        padding: 8px 8px; text-align: right; white-space: nowrap; vertical-align: top;
        font-variant-numeric: tabular-nums;
    }
    .lr-table th {
        font-size: 11px; font-weight: 600; opacity: 0.7;
        text-transform: uppercase; letter-spacing: 0.5px;
    }
    .lr-table th[title] { cursor: help; }
    .lr-table th:first-child, .lr-table td:first-child { text-align: left; white-space: normal; }
    .lr-sub { font-size: 12px; opacity: 0.65; }
    .lr-bench td { opacity: 0.7; border-bottom: none !important; padding-top: 6px; padding-bottom: 2px; }
    .cone-key { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 13px; opacity: 0.85; margin: 4px 0 2px 0; }
    .cone-key i { display: inline-block; vertical-align: middle; margin-right: 6px; }
    .cone-key .k-line { width: 18px; border-top: 2px solid; }
    .cone-key .k-dash { border-top-style: dashed; }
    .cone-key .k-box  { width: 14px; height: 10px; border-radius: 2px; }
    @media (max-width: 640px) {   /* phones: fit six columns without sideways scrolling */
        .lr-table { font-size: 12px; }
        .lr-table th, .lr-table td { padding: 6px 3px; }
        .lr-table th { font-size: 9px; letter-spacing: 0; white-space: normal; }
        .lr-sub { font-size: 11px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Long or Short?")
st.caption("US + Hong Kong stocks · ML signal + Wall Street consensus")


# ─── Symbol handling (HK-aware) ───
def normalize_symbol(raw: str) -> str:
    """'700' → '0700.HK' · '700.hk' → '0700.HK' · 'aapl' → 'AAPL'."""
    s = raw.strip().upper()
    if not s:
        return s
    if s.isdigit():  # bare number = Hong Kong convention
        return s.zfill(4) + ".HK"
    if s.endswith(".HK"):
        num = s.split(".")[0]
        if num.isdigit():
            return num.zfill(4) + ".HK"
    return s


def currency_prefix(sym: str, analyst: dict | None) -> str:
    cur = (analyst or {}).get("currency")
    if cur == "HKD" or sym.endswith(".HK"):
        return "HK$"
    if cur in (None, "USD"):
        return "$"
    return f"{cur} "


# ─── One-tap popular tickers (Google Finance pattern) ───
POPULAR = [
    ("SPY", "S&P 500"), ("AAPL", "Apple"), ("NVDA", "Nvidia"), ("TSLA", "Tesla"),
    ("0700.HK", "Tencent"), ("9988.HK", "Alibaba"), ("1299.HK", "AIA"),
    ("0005.HK", "HSBC"), ("3690.HK", "Meituan"), ("BTC-USD", "Bitcoin"),
]


def _pick(sym: str) -> None:
    st.session_state.sym_input = sym


st.text_input(
    "Search any US or HK stock",
    key="sym_input",
    placeholder="AAPL · NVDA · 0700.HK · or just 700 for Tencent",
)

chip_rows = [POPULAR[:5], POPULAR[5:]]
for row in chip_rows:
    cols = st.columns(len(row))
    for col, (sym, name) in zip(cols, row):
        col.button(name, key=f"chip_{sym}", on_click=_pick, args=(sym,), width="stretch")


# ─── Low-risk stock finder (steady names at a sensible price — no ML) ───
@st.cache_data(show_spinner=False, ttl=15 * 60)
def load_low_risk(market_key: str) -> lowrisk.LowRiskScreen:
    # lowrisk.screen keeps its own per-day disk cache, so after the first run
    # of the day this is a file read; the short TTL lets failed P/E lookups heal.
    return lowrisk.screen(market_key)


def _fmt_day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {d:%b %Y}"


def _low_risk_table(res: lowrisk.LowRiskScreen, symbols: list[str], with_comparison: bool) -> str:
    """Compact HTML table (ticker + name over sector, then the four numbers that
    matter). Company and sector text comes from a CSV, so it is escaped."""
    mk = lowrisk.MARKETS[res.market]
    n_sell = len(res.selloffs)
    pct = lambda v, fmt: "—" if v is None or pd.isna(v) else format(v * 100, fmt) + "%"
    tips = {
        "Worst drop": "Biggest fall from a high to the low that followed, in the last 5 years",
        "In sell-offs": f"Average move during the {n_sell} times the {mk.benchmark_name} fell "
                        f"{mk.selloff_threshold * 100:.0f}% or more from a record high",
        "P/E": f"Price ÷ yearly earnings per share (the lower of last year's and next year's forecast). "
               f"{lowrisk.PRICEY_PE:.0f} or more counts as pricey",
        "Yield": "Dividends paid over the last 12 months ÷ price (includes one-off special dividends)",
    }
    head = "<th>Stock</th><th>Price</th>" + "".join(
        f'<th title="{html.escape(tip)}">{label}</th>' for label, tip in tips.items()
    )
    rows = []
    for sym, r in res.table.loc[symbols].iterrows():
        pe = "—" if pd.isna(r["pe"]) else f"{r['pe']:.0f}"
        rows.append(
            f"<tr><td><b>{html.escape(str(sym))}</b> {html.escape(str(r['name']))}"
            f"<div class='lr-sub'>{html.escape(str(r['sector']))}</div></td>"
            f"<td>{mk.currency}{r['price']:,.2f}</td><td>{pct(r['worst_drop'], '.0f')}</td>"
            f"<td>{pct(r['avg_selloff'], '+.1f')}</td><td>{pe}</td><td>{pct(r['div_yield'], '.1f')}</td></tr>"
        )
    if with_comparison:
        for label, sub, d in (
            (mk.benchmark_name, "the index itself, for comparison", res.benchmark),
            ("Typical stock", "the median stock in the index", res.median),
        ):
            rows.append(
                f"<tr class='lr-bench'><td><b>{html.escape(label)}</b><div class='lr-sub'>{sub}</div></td>"
                f"<td>—</td><td>{pct(d.get('worst_drop'), '.0f')}</td><td>{pct(d.get('avg_selloff'), '+.1f')}</td>"
                f"<td>—</td><td>{pct(d.get('div_yield'), '.1f')}</td></tr>"
            )
    return (
        "<div class='lr-wrap'><table class='lr-table'>"
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def render_low_risk(res: lowrisk.LowRiskScreen) -> None:
    mk = lowrisk.MARKETS[res.market]
    t = res.table
    n_sell = len(res.selloffs)

    st.markdown(
        f"**{len(t)} stocks ranked** from safest to riskiest · prices as of {_fmt_day(res.as_of)} · "
        f"{int(t['passes'].sum())} pass every safety check"
    )
    if n_sell and res.selloffs[-1].recovered is None:
        last = res.selloffs[-1]
        st.warning(
            f"The {mk.benchmark_name} is in a sell-off right now: it fell {abs(last.depth) * 100:.0f}% "
            f"from its high on {_fmt_day(last.peak)} to its low on {_fmt_day(last.trough)} and has not recovered yet.",
            icon="⚠️",
        )

    tab_short, tab_all = st.tabs(["Short list", f"All {len(t)} ranked"])

    with tab_short:
        have_pe = bool(res.fair) and (t.loc[res.fair, "valuation"] != lowrisk.UNKNOWN).any()
        if not res.fair and not res.pricey:
            st.info("No stock passes every safety check right now. The full ranking is in the next tab.")
        if res.fair:
            if have_pe:
                st.markdown("##### Low risk at a fair price")
                st.caption(f"Safest first. At most {lowrisk.MAX_PER_SECTOR} per sector, so the list is not all utilities.")
            else:
                st.markdown("##### Lowest-risk stocks")
                st.caption("Valuation data is unavailable right now, so these are **not** checked for price. Try again in a few minutes.")
            st.markdown(_low_risk_table(res, res.fair, with_comparison=True), unsafe_allow_html=True)

            st.caption("Tap one for the full Long or Short? analysis:")
            picks = res.fair[:6]
            for col, sym in zip(st.columns(len(picks)), picks):
                col.button(sym, key=f"lr_pick_{res.market}_{sym}", on_click=_pick, args=(sym,), width="stretch")

        if res.pricey:
            st.markdown("##### Low risk, but pricey right now")
            st.caption(
                f"Just as steady, but trading at {lowrisk.PRICEY_PE:.0f}× earnings or more. "
                "You would be paying up for the safety, usually because other investors have already piled in."
            )
            st.markdown(_low_risk_table(res, res.pricey, with_comparison=not res.fair), unsafe_allow_html=True)

        missing = res.unpriced + res.pending
        if missing and have_pe:
            st.caption(f"Safe enough to list but no P/E available, so left out above: {', '.join(missing)}.")

        if res.fair or res.pricey:
            st.caption(
                "**Worst drop**: biggest fall from a high in 5 years · "
                f"**In sell-offs**: average move during the {n_sell} times the {mk.benchmark_name} fell "
                f"{mk.selloff_threshold * 100:.0f}%+ · "
                f"**P/E**: price ÷ yearly earnings ({lowrisk.PRICEY_PE:.0f}+ counts as pricey) · "
                "**Yield**: last 12 months' dividends ÷ price"
            )

    with tab_all:
        all_df = pd.DataFrame({
            "#": t["risk_rank"],
            "Stock": t.index,
            "Company": t["name"],
            "Sector": t["sector"],
            "Price": t["price"],
            "Swings": t["vol"] * 100,
            "Worst drop": t["worst_drop"] * 100,
            "In sell-offs": t["avg_selloff"] * 100,
            "5y return": t["cagr5"] * 100,
            "Yield": t["div_yield"] * 100,
            "Short-listed": t["gate_note"].where(~t["passes"], "✓ passes"),
        })
        st.dataframe(
            all_df, width="stretch", hide_index=True, height=420,
            column_config={
                "#": st.column_config.NumberColumn(help="Risk rank: 1 = steadiest stock in the index."),
                "Price": st.column_config.NumberColumn(format=f"{mk.currency}%.2f"),
                "Swings": st.column_config.NumberColumn(
                    format="%.0f%%", help="Volatility: how far the price typically moves in a year, up or down."),
                "Worst drop": st.column_config.NumberColumn(
                    format="%.0f%%", help="Biggest fall from a high to the low that followed, in the last 5 years."),
                "In sell-offs": st.column_config.NumberColumn(
                    format="%+.1f%%", help=f"Average move during the {n_sell} {mk.benchmark_name} sell-offs."),
                "5y return": st.column_config.NumberColumn(
                    format="%+.0f%%", help="Average yearly return over 5 years, dividends included."),
                "Yield": st.column_config.NumberColumn(
                    format="%.1f%%", help="Dividends paid over the last 12 months ÷ price."),
                "Short-listed": st.column_config.TextColumn(help="Passes every safety check, or the first one it fails."),
            },
        )

    if res.selloffs:
        eps = " · ".join(
            f"{_fmt_day(e.peak)} → {_fmt_day(e.trough)} ({e.depth * 100:.0f}%)" for e in res.selloffs
        )
        st.caption(f"Sell-offs measured ({mk.benchmark_name}, high to low): {eps}")
    st.caption(
        "How it works: each stock is ranked on price swings, sensitivity to the index, its worst drop and worst month. "
        f"To be short-listed it must be in the safest quarter, have returned at least {lowrisk.GATE_MIN_CAGR * 100:.0f}% a year "
        f"over 3 and 5 years, sit no more than {abs(lowrisk.GATE_MIN_VS_MA200) * 100:.0f}% below its 200-day average, and have "
        "fallen less than the index in most sell-offs. Even the steadiest stock here has had a double-digit fall, and past "
        "calm does not guarantee future calm — spread money across several stocks and sectors. Not financial advice."
    )


with st.expander("Find low-risk stocks", expanded=False):
    st.caption(
        "Ranks every stock in an index by how steady it has been over five years — price swings, biggest drops, "
        "and how it held up each time the market sold off — then checks you would not be overpaying. "
        "Price history only, no ML."
    )
    lr_c1, lr_c2 = st.columns([3, 2])
    lr_market = lr_c1.radio(
        "Market", options=list(lowrisk.MARKETS), format_func=lambda k: lowrisk.MARKETS[k].label,
        horizontal=True, label_visibility="collapsed", key="lr_market",
    )
    if lr_c2.button("Find low-risk stocks", key="lr_run", width="stretch"):
        st.session_state.setdefault("lr_requested", set()).add(lr_market)

    if lr_market in st.session_state.get("lr_requested", set()):
        with st.spinner(
            f"Ranking {lowrisk.MARKETS[lr_market].label} on five years of prices — "
            "about a minute the first time each day, instant after that..."
        ):
            try:
                lr_result = load_low_risk(lr_market)
            except Exception as e:
                lr_result = None
                st.error(f"Could not run the low-risk screen: {e}")
        if lr_result is not None:
            render_low_risk(lr_result)
    else:
        st.caption("Press the button to run it. The first run of the day downloads prices for the whole index and takes about a minute.")

symbol = normalize_symbol(st.session_state.get("sym_input", ""))
if not symbol:
    st.info("Pick a stock above or type a symbol — results appear instantly.")
    st.stop()

MIN_CONFIDENCE = 0.25

# BUY only fires if the walk-forward backtest on THIS symbol cleared these bars.
# They keep out symbols the model has done badly on. Clearing them is not proof
# of an edge, so the page does not say so: replayed over 23 US and Hong Kong
# stocks, 2019-2026, stocks did no better while their record cleared the bars
# than while it did not.
MIN_EDGE_WINRATE = 0.55
MIN_EDGE_TRADES = 15
MIN_EDGE_SHARPE = 0.3

# 4 years: ~1000 bars → 500 to train walk-forward + ~500 out-of-sample to verify.
HISTORY = timedelta(days=4 * 365)
TRAIN_SESSIONS = 500


def data_window(sym: str) -> tuple[str, str]:
    """(start, end) for this symbol's bars, `end` being left out.

    The window ends with the symbol's last finished session (data/sessions.py)
    and moves forward when the next one finishes: about 45 minutes after that
    market's close, not at midnight.
    """
    last = sessions.last_complete_session(sym)
    return (last - HISTORY).isoformat(), (last + timedelta(days=1)).isoformat()


# How long things are remembered between page loads:
#  - Prices and VIX are not held in Streamlit's cache at all. The data layer
#    keeps one file per symbol per session, so a rerun is a file read and the
#    first rerun after a session finishes downloads the new close.
#  - The analyst view and the earnings dates have no file behind them, so they
#    are re-asked this often. Earnings dates change a few times a quarter.
#  - Model results are keyed on the price data itself and recompute exactly
#    when the data changes; the limits below only evict results nobody needs.
ANALYST_TTL_SECONDS = 15 * 60
EARNINGS_TTL_SECONDS = 12 * 60 * 60
MODEL_CACHE_TTL_SECONDS = 24 * 60 * 60
CACHE_MAX_ENTRIES = 200


def load_bars(sym: str) -> pd.DataFrame:
    start, end = data_window(sym)
    df = sources.get_bars(sym, start, end, use_cache=True)
    df = indicators.attach_all(df)
    df = regime.label(df)
    return df


def load_macro(sym: str) -> pd.DataFrame | None:
    """VIX over the symbol's window, dated by when each of its bars could know it."""
    start, end = data_window(sym)
    try:
        return macro_src.vix_for(sym, start, end)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=ANALYST_TTL_SECONDS, max_entries=CACHE_MAX_ENTRIES)
def _fetch_analyst(sym: str) -> dict:
    """Raises when Yahoo cannot be reached, so that a failed lookup is not remembered."""
    view = analyst_src.get_analyst_view(sym)
    if view is None:
        raise RuntimeError(f"analyst lookup failed for {sym}")
    return {
        "mean_target": view.mean_target,
        "high_target": view.high_target,
        "low_target": view.low_target,
        "num_analysts": view.num_analysts,
        "recommendation": view.recommendation,
        "current_price": view.current_price,
        "upside_pct": view.upside_pct,
        "direction": view.direction,
        "is_high_conviction": view.is_high_conviction,
        "name": view.name,
        "currency": view.currency,
        "rec_mean": view.rec_mean,
    }


def load_analyst(sym: str) -> dict | None:
    """Analyst view, or None when the lookup failed (it is retried on the next load)."""
    try:
        return _fetch_analyst(sym)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=EARNINGS_TTL_SECONDS, max_entries=CACHE_MAX_ENTRIES)
def _fetch_earnings_times(sym: str) -> pd.DatetimeIndex:
    """Raises when the lookup failed, so that it is not remembered."""
    times = earnings_src.get_earnings_times(sym)
    if times is None:
        raise RuntimeError(f"earnings dates lookup failed for {sym}")
    return times


def load_earnings_times(sym: str) -> pd.DatetimeIndex | None:
    """Past and coming earnings announcements: empty for what reports none,
    None when the lookup failed (it is retried on the next load)."""
    if not earnings_src.reports_earnings(sym):
        return pd.DatetimeIndex([], tz="UTC")
    try:
        return _fetch_earnings_times(sym)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=MODEL_CACHE_TTL_SECONDS, max_entries=CACHE_MAX_ENTRIES)
def get_ml_signal(df: pd.DataFrame, macro_df: pd.DataFrame | None) -> dict:
    """Ensemble ML signal at multiple horizons; return the strongest signal.

    Cached on the contents of `df` and `macro_df`: same data, same answer.
    """
    signals: list[dict] = []
    for horizon in (5, 10, 20):
        try:
            predictor = ml.EnsemblePredictor(horizon=horizon).fit(df, macro_df=macro_df)
            sig = predictor.predict_now(df, macro_df=macro_df)
            sig["horizon"] = horizon
            signals.append(sig)
        except Exception:
            continue
    if not signals:
        return {"proba": float("nan"), "signal": "flat", "confidence": 0.0, "horizon": None}
    return max(signals, key=lambda s: s.get("confidence", 0.0))


@st.cache_data(show_spinner=False, ttl=MODEL_CACHE_TTL_SECONDS, max_entries=CACHE_MAX_ENTRIES)
def _walk_forward(df: pd.DataFrame, macro_df: pd.DataFrame | None) -> dict:
    """Cached on the contents of `df` and `macro_df`. Raises when it cannot run."""
    wf = ml.EnsembleWalkForward(train_size=TRAIN_SESSIONS, step_size=60)
    positions = wf.positions(df, macro_df=macro_df)
    result = backtest.run(df, positions, fee_bps=1.0, slippage_bps=1.0)
    m = result.metrics
    # What the page shows: the up predictions only, over the sessions the model was
    # tested on, next to the same stock without the model.
    tested = df.iloc[TRAIN_SESSIONS:]
    ups = positions.reindex(tested.index).fillna(0).clip(lower=0)
    return {
        "since": tested.index[0],
        **backtest.rise_rates(tested["close"], ups, forecast.EDGE_HORIZON_DAYS),
        "up_return": float(backtest.run(tested, ups, fee_bps=1.0, slippage_bps=1.0).metrics.get("total_return", 0.0)),
        "hold_return": float(tested["close"].iloc[-1] / tested["close"].iloc[0] - 1),
        "win_rate": float(m.get("win_rate", 0.0)),
        "sharpe": float(m.get("sharpe", 0.0)),
        "trades": int(m.get("trades", 0)),
        "total_return": float(m.get("total_return", 0.0)),
    }


def check_edge(df: pd.DataFrame, macro_df: pd.DataFrame | None) -> dict | None:
    """How the model has done on this exact symbol, on days it had not seen.
    None = can't tell = no BUY."""
    try:
        return _walk_forward(df, macro_df)
    except Exception:
        return None


def compute_trend(df: pd.DataFrame) -> tuple[str, str]:
    latest_regime = df["regime"].dropna().iloc[-1] if "regime" in df.columns and not df["regime"].dropna().empty else "ranging"
    ret_20 = df["ret_20"].iloc[-1] if "ret_20" in df.columns else 0
    ret_5 = df["ret_5"].iloc[-1] if "ret_5" in df.columns else 0

    if latest_regime == "trending_up" or (ret_20 > 0.03 and ret_5 > 0):
        return "STRONG UPTREND", "📈"
    if latest_regime == "trending_down" or (ret_20 < -0.03 and ret_5 < 0):
        return "STRONG DOWNTREND", "📉"
    if latest_regime == "volatile_crash":
        return "VOLATILE / CRASHING", "⚠️"
    if ret_20 > 0.005:
        return "MILD UPTREND", "↗"
    if ret_20 < -0.005:
        return "MILD DOWNTREND", "↘"
    return "SIDEWAYS", "→"


def gated_signal(
    ml_sig: dict,
    analyst: dict | None,
    edge: dict | None,
    trend_label: str,
) -> tuple[str, str, str]:
    """BUY when the model leans up and every gate passes: confidence, its past
    trades here, trend, analyst consensus. Otherwise HOLD.

    A lean down is a HOLD too. Replayed over 23 US and Hong Kong stocks,
    2019-2026, SELL calls that passed every gate were right 53.5% of the time
    after 10 sessions and 47.5% after 30, and lost money on average over both
    (0.1% and 1.7%): the falls were smaller than the rises.
    """
    ml_dir = ml_sig.get("signal", "flat")
    conf = ml_sig.get("confidence", 0.0)

    if ml_dir == "flat":
        return "HOLD", "hold", "The model does not lean either way right now"
    if ml_dir == "short":
        return "HOLD", "hold", (
            "The model leans down, but that is not a reason to sell: "
            "in testing, its down predictions were right less than half of the time"
        )

    if conf < MIN_CONFIDENCE:
        return "HOLD", "hold", (
            f"The model leans up, but only weakly ({conf*100:.0f}% confidence; a BUY needs {MIN_CONFIDENCE*100:.0f}%)"
        )

    if edge is None:
        return "HOLD", "hold", "The model leans up, but there is not enough price history to check how it has done here"
    if edge["trades"] < MIN_EDGE_TRADES:
        return "HOLD", "hold", f"The model leans up, but it has only {edge['trades']} past trades here, too few to judge it by"
    if edge["win_rate"] < MIN_EDGE_WINRATE or edge["sharpe"] < MIN_EDGE_SHARPE:
        return "HOLD", "hold", (
            f"The model leans up, but its past trades here did not pay enough for their risk "
            f"({edge['win_rate']*100:.0f}% made money, Sharpe {edge['sharpe']:.2f})"
        )

    if trend_label in ("STRONG DOWNTREND", "VOLATILE / CRASHING"):
        return "HOLD", "hold", "The model leans up, but the price is falling hard"

    rationale = f"The model leans up ({conf*100:.0f}% confidence)"
    if analyst is not None and analyst.get("num_analysts", 0) >= 5:
        an_dir = analyst.get("direction", "flat")
        if an_dir == "down":
            return "HOLD", "hold", "The model leans up, but analysts see downside"
        if an_dir == "up":
            rationale += f" · {analyst['num_analysts']} analysts also see upside"
    return "BUY", "buy", rationale


def compare_with_any_day(edge: dict, sym: str, unit: str) -> str:
    """How often the stock rises anyway, next to how often it rose after an up call."""
    text = (
        f"On any day since {edge['since']:%B %Y}, {sym} was higher {forecast.EDGE_HORIZON_DAYS} {unit} later "
        f"{edge['any_day']*100:.0f}% of the time. "
    )
    if edge["after_up"] is None:
        return text + "The model has not leaned up here in that time."
    return text + f"After the model leaned up: {edge['after_up']*100:.0f}%."


# ─── Probability cone: a fan of simulated price paths (forecast.py) ───
CONE_SESSIONS = 30
CONE_CHECKPOINTS = (10, 30)   # sessions ahead listed in the table under the chart
# One hue for everything simulated, grey for what actually happened. Both clear
# 3:1 contrast on Streamlit's light and dark backgrounds.
CONE_COLOR = "#2f86e8"
ACTUAL_COLOR = "#7d8590"
CONE_OUTER_OPACITY = 0.20     # the 90% band; the 50% band is drawn on top of it
CONE_INNER_OPACITY = 0.25


@st.cache_data(show_spinner=False, ttl=MODEL_CACHE_TTL_SECONDS, max_entries=CACHE_MAX_ENTRIES)
def simulate_cone(
    spot: float, daily_vol: float, win_prob: float, direction: str, day_vols: dict[int, float],
) -> pd.DataFrame:
    return forecast.simulate_cone(spot, daily_vol, win_prob, direction, days=CONE_SESSIONS, day_vols=day_vols)


def trades_at_weekends(index: pd.DatetimeIndex) -> bool:
    """True for symbols with weekend bars (crypto): their sessions are calendar days."""
    return bool((index[-30:].day_of_week >= 5).any())


def session_dates(index: pd.DatetimeIndex, n: int) -> pd.DatetimeIndex:
    """The last bar's date and the n sessions after it, as plain dates.

    Exchange holidays are not skipped, so the far end of the axis is approximate.
    """
    last = index[-1].tz_localize(None).normalize()
    return pd.date_range(last, periods=n + 1, freq="D" if trades_at_weekends(index) else "B")


def cone_chart(closes: pd.Series, cone: pd.DataFrame, cur: str, earnings_at: list[int]) -> alt.LayerChart:
    """Recent closes, then the simulated fan: 90% band, 50% band, median path.
    A labelled line marks each session in `earnings_at` (sessions ahead)."""
    money = lambda v: f"{cur}{v:,.2f}"
    actual = pd.DataFrame({
        "date": closes.index.tz_localize(None).normalize(),
        "price": closes.to_numpy(),
    })
    sim = cone.assign(date=session_dates(closes.index, len(cone) - 1))

    # One row per date for the hover read-out. The fan's first row is the last
    # close itself, so it is left to the actual-price rows.
    tips = pd.concat([
        pd.DataFrame({
            "date": actual["date"],
            "Price": [f"{money(v)} (actual close)" for v in actual["price"]],
            "Half of the paths": "—",
            "90% of the paths": "—",
        }),
        pd.DataFrame({
            "date": sim["date"],
            "Price": [f"{money(v)} (middle path)" for v in sim["p50"]],
            "Half of the paths": [f"{money(a)} to {money(b)}" for a, b in zip(sim["p25"], sim["p75"])],
            "90% of the paths": [f"{money(a)} to {money(b)}" for a, b in zip(sim["p5"], sim["p95"])],
        }).iloc[1:],
    ], ignore_index=True)

    x = alt.X("date:T", axis=alt.Axis(title=None, grid=False))
    y_scale = alt.Scale(zero=False)
    fan = alt.Chart(sim)
    outer = fan.mark_area(color=CONE_COLOR, opacity=CONE_OUTER_OPACITY).encode(
        x=x, y=alt.Y("p5:Q", scale=y_scale, axis=alt.Axis(title=None)), y2="p95:Q")
    inner = fan.mark_area(color=CONE_COLOR, opacity=CONE_INNER_OPACITY).encode(
        x=x, y=alt.Y("p25:Q", scale=y_scale), y2="p75:Q")
    median = fan.mark_line(color=CONE_COLOR, strokeWidth=2, strokeDash=[6, 4]).encode(
        x=x, y=alt.Y("p50:Q", scale=y_scale))
    history = alt.Chart(actual).mark_line(color=ACTUAL_COLOR, strokeWidth=2).encode(
        x=x, y=alt.Y("price:Q", scale=y_scale))

    # Hover: wide invisible rules catch the pointer anywhere in the plot and
    # carry the read-out; a hairline marks the date being read.
    nearest = alt.selection_point(fields=["date"], nearest=True, on="mouseover", clear="mouseout", empty=False)
    catcher = alt.Chart(tips).mark_rule(strokeWidth=8, opacity=0).encode(
        x=x,
        tooltip=[
            alt.Tooltip("date:T", title="Date", format="%a %d %b %Y"),
            alt.Tooltip("Price:N"),
            alt.Tooltip("Half of the paths:N"),
            alt.Tooltip("90% of the paths:N"),
        ],
    ).add_params(nearest)
    crosshair = alt.Chart(tips).mark_rule(color=ACTUAL_COLOR, strokeWidth=1).encode(x=x).transform_filter(nearest)

    layers = outer + inner + median + history
    for n in earnings_at:
        # The label sits on the side with more room: the fan's last third is
        # where its edge reaches the top of the plot.
        left = n > CONE_SESSIONS / 2
        mark = alt.Chart(sim.iloc[[n]])
        layers += mark.mark_rule(color=ACTUAL_COLOR, strokeWidth=1, strokeDash=[2, 3]).encode(x=x)
        layers += mark.mark_text(
            text="Earnings", color=ACTUAL_COLOR, fontSize=12, baseline="top",
            align="right" if left else "left", dx=-5 if left else 5,
        ).encode(x=x, y=alt.value(2))
    return (layers + crosshair + catcher).properties(height=240)


CONE_KEY_HTML = f"""
<div class="cone-key">
  <span><i class="k-line" style="border-color:{ACTUAL_COLOR};"></i>Actual price</span>
  <span><i class="k-line k-dash" style="border-color:{CONE_COLOR};"></i>Middle simulated path</span>
  <span><i class="k-box" style="background:{CONE_COLOR}; opacity:{1 - (1 - CONE_OUTER_OPACITY) * (1 - CONE_INNER_OPACITY):.2f};"></i>Half of the paths</span>
  <span><i class="k-box" style="background:{CONE_COLOR}; opacity:{CONE_OUTER_OPACITY:.2f};"></i>90% of the paths</span>
</div>
"""


def cone_table(cone: pd.DataFrame, spot: float, cur: str, unit: str) -> str:
    """The fan in numbers at a few checkpoints: the same values the chart draws.

    Returns an HTML table in the compact style of the low-risk lists.
    """
    cur = html.escape(cur)

    def cell(*levels: float) -> str:
        prices = " to ".join(f"{cur}{v:,.2f}" for v in levels)
        # "+ 0.0" turns a rounded -0.0 into 0.0, so a flat path never reads "-0.0%"
        moves = " to ".join(f"{round((v / spot - 1) * 100, 1) + 0.0:+.1f}%" for v in levels)
        return f'<td>{prices}<div class="lr-sub">{moves}</div></td>'

    rows = []
    for d in CONE_CHECKPOINTS:
        r = cone.iloc[min(d, len(cone) - 1)]
        rows.append(
            f"<tr><td>After {d} {unit}</td>{cell(r['p50'])}{cell(r['p25'], r['p75'])}{cell(r['p5'], r['p95'])}</tr>"
        )
    return (
        '<div class="lr-wrap"><table class="lr-table"><thead><tr>'
        "<th></th><th>Middle path</th><th>Half of the paths</th><th>90% of the paths</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def earnings_note(coming: dict[int, date], known: int, size: float, seen: int) -> str:
    """What the range assumes about earnings, in a sentence. `known` is how many
    announcements Yahoo lists, past or coming; `size` and `seen` are
    forecast.earnings_day_volatility's."""
    if not known:
        return ""
    if not coming:
        return f"No earnings date is listed for the next {CONE_SESSIONS} trading days. "
    days = " and ".join(f"{d:%a} {d.day} {d:%b %Y}" for d in coming.values())
    basis = (
        f"as this stock did on its last {seen} earnings days" if seen
        else "a guess from other stocks, because too few of its past earnings days are known"
    )
    return (
        f"Earnings are expected around {days}. The range widens there, allowing for a move of about "
        f"{size * 100:.1f}% on the day ({basis}). "
    )


def render_cone(
    df: pd.DataFrame, sym: str, signal: str, cur: str, unit: str, any_day: float | None,
) -> None:
    """Draw the fan. It leans only when there is a BUY to lean on. `any_day` is
    how often the stock rises over the same stretch without one."""
    closes = df["close"]
    spot = float(closes.iloc[-1])
    times = load_earnings_times(sym)
    if times is None:
        past, coming = None, {}
    else:
        past = earnings_src.past_sessions(sym, times, df.index)
        ahead = session_dates(df.index, CONE_SESSIONS)[1:].tz_localize("UTC")
        coming = earnings_src.coming_sessions(sym, times, df.index[-1], ahead)
    daily_vol = forecast.daily_volatility(closes, past)
    if not (daily_vol > 0):                                    # also catches NaN
        st.caption("Not enough recent price history to simulate a range.")
        return
    if times is None:
        on_earnings = (
            "Earnings dates could not be loaded just now, so the range does not allow for them: "
            "if earnings fall in this stretch, the price can move further than shown. "
        )
        day_vols = {}
    else:
        size, seen = forecast.earnings_day_volatility(closes, past, daily_vol)
        on_earnings = earnings_note(coming, len(times), size, seen)
        day_vols = {n: size for n in coming}

    direction = "long" if signal == "BUY" else "flat"
    if direction == "flat":
        win = 0.5
        lean = "No lean either way, because there is no BUY signal: this is only how far the price typically moves."
    else:
        rate = signal_log.win_rates()["long"]
        win, scored = rate["win"], rate["live_n"]
        source = (
            f"the back-tested rate, updated with {scored} live results" if scored
            else "in back-tests; no live results have been recorded here yet"
        )
        lean = (
            f"For the first {forecast.EDGE_HORIZON_DAYS} {unit} the paths lean up, because the model's up predictions "
            f"were right about {win * 100:.0f}% of the time ({source}), however confident they were. "
            + (f"The stock rose {any_day * 100:.0f}% of the time anyway. " if any_day is not None else "")
            + "After that there is no lean."
        )
    cone = simulate_cone(spot, daily_vol, win, direction, day_vols)

    st.markdown(CONE_KEY_HTML, unsafe_allow_html=True)
    st.altair_chart(cone_chart(closes.tail(60), cone, cur, list(coming)), width="stretch")
    st.markdown(cone_table(cone, spot, cur, unit), unsafe_allow_html=True)
    st.caption(
        f"10,000 simulated price paths from the last close, sized to its swings over the past month, quarter and year "
        f"(about {daily_vol * 100:.1f}% a day{', leaving out earnings days' if past is not None and len(past) else ''}). "
        f"{on_earnings}{lean} A range of possibilities, not a prediction."
    )


# ─── Load ───
with st.spinner(f"Loading {symbol}..."):
    try:
        df = load_bars(symbol)
    except Exception as e:
        st.error(f"Could not load **{symbol}**: {e}")
        st.stop()

if df.empty or len(df) < 60:
    st.error(f"Not enough data for {symbol}.")
    st.stop()

with st.spinner("Fetching Wall Street analyst consensus..."):
    analyst = load_analyst(symbol)

with st.spinner("Running ML ensemble..."):
    macro_df = load_macro(symbol)
    ml_sig = get_ml_signal(df, macro_df)

with st.spinner(f"Checking how the model has done on {symbol} (walk-forward backtest)..."):
    edge = check_edge(df, macro_df)

# ─── Compute ───
trend_label, trend_emoji = compute_trend(df)
signal, css, rationale = gated_signal(ml_sig, analyst, edge, trend_label)
current_price = float(df["close"].iloc[-1])
prev_price = float(df["close"].iloc[-2])
day_chg = (current_price / prev_price - 1) * 100
last_bar = df.index[-1]
as_of = f"{last_bar:%a} {last_bar.day} {last_bar:%b %Y}"
cur = currency_prefix(symbol, analyst)
display_name = (analyst or {}).get("name") or symbol

# ─── Header: name, price, day change (Robinhood pattern) ───
chg_cls = "price-up" if day_chg >= 0 else "price-down"
st.markdown(
    f"""
    <h3 style="margin-bottom:0;">{display_name} <span style="opacity:.6; font-size:.7em;">{symbol}</span></h3>
    <div style="font-size:34px; font-weight:800;">
        {cur}{current_price:,.2f}
        <span class="{chg_cls}" style="font-size:20px;">{day_chg:+.2f}%</span>
    </div>
    <div style="font-size:13px; opacity:.65; margin-bottom:6px;">
        Close on {as_of} · daily prices, not a live quote
    </div>
    """,
    unsafe_allow_html=True,
)

# ─── Price chart (1y) with analyst target line ───
hist = df[["close"]].tail(252).reset_index()
hist.columns = ["date", "close"]
line_color = "#4ade80" if hist["close"].iloc[-1] >= hist["close"].iloc[0] else "#f87171"
chart = alt.Chart(hist).mark_line(color=line_color, strokeWidth=2).encode(
    x=alt.X("date:T", axis=alt.Axis(title=None, grid=False)),
    y=alt.Y("close:Q", scale=alt.Scale(zero=False), axis=alt.Axis(title=None)),
)
if analyst and analyst.get("mean_target"):
    target_rule = alt.Chart(pd.DataFrame({"y": [analyst["mean_target"]]})).mark_rule(
        strokeDash=[6, 4], color="#fbbf24", strokeWidth=2
    ).encode(y="y:Q")
    chart = chart + target_rule
st.altair_chart(chart.properties(height=220), width="stretch")
if analyst and analyst.get("mean_target"):
    st.caption(f"— price (1y)  · · · analyst consensus target {cur}{analyst['mean_target']:,.2f}")

# ─── 1. Trend ───
st.markdown(
    f"""
    <div class="big-card hold">
      <div class="stat-lbl">Trend</div>
      <div class="big-signal">{trend_emoji} {trend_label}</div>
      <div class="big-caption">Regime: {df['regime'].dropna().iloc[-1] if 'regime' in df.columns else '?'}
        · 20-day return: {df['ret_20'].iloc[-1]*100:+.1f}%</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─── 2. Buy / Hold with exit plan ───
cone_unit = "days" if trades_at_weekends(df.index) else "trading days"
versus = compare_with_any_day(edge, symbol, cone_unit) if edge is not None and edge["any_day"] is not None else ""
atr = float(df["atr_14"].iloc[-1]) if "atr_14" in df.columns else current_price * 0.02
if signal == "BUY":
    stop_price = current_price - 2.5 * atr
    tp_price = current_price + 2.5 * atr
    exit_plan = (
        f"Stop loss: {cur}{stop_price:,.2f} (−{2.5*atr/current_price*100:.1f}%) · "
        f"Take profit: {cur}{tp_price:,.2f} · Exit after 30 trading days regardless"
    )
else:
    exit_plan = "No trade suggested. If you already own it, this is not a signal to sell."

st.markdown(
    f"""
    <div class="big-card {css}">
      <div class="stat-lbl">Recommendation</div>
      <div class="big-signal">{signal}</div>
      <div class="big-caption">{rationale}</div>
      <div class="big-caption">{versus if signal == "BUY" else ""}</div>
      <div class="big-caption" style="margin-top:12px; font-weight:600;">{exit_plan}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if edge is not None:
    st.caption(
        (f"{versus} " if signal != "BUY" else "")     # a BUY has it on the card
        + f"Since {edge['since']:%B %Y}, owning {symbol} only while the model leaned up returned "
        f"{edge['up_return']*100:+.1f}% after costs. Simply holding it returned {edge['hold_return']*100:+.1f}%."
    )

# ─── Probability cone ───
cone_args = (df, symbol, signal, cur, cone_unit, (edge or {}).get("any_day"))
try:
    if signal == "BUY":
        st.markdown(f"**Where the price could go: next {CONE_SESSIONS} {cone_unit}**")
        render_cone(*cone_args)
    else:
        with st.expander(f"Typical price range over the next {CONE_SESSIONS} {cone_unit}"):
            render_cone(*cone_args)
except Exception as e:
    st.caption(f"Could not draw the price-range chart: {e}")

# ─── 3. Wall Street target with Yahoo-style rating gauge ───
if analyst and analyst.get("mean_target"):
    mean = analyst["mean_target"]
    high = analyst.get("high_target")
    low = analyst.get("low_target")
    n = analyst["num_analysts"]
    upside = analyst.get("upside_pct")
    upside_str = f"{upside:+.1f}%" if upside is not None else "?"
    conviction = "high conviction" if analyst["is_high_conviction"] else f"{n} analyst{'s' if n != 1 else ''}"

    # Yahoo-style gauge: recommendationMean is 1.0 (strong buy) → 5.0 (strong sell)
    gauge_html = ""
    rec_mean = analyst.get("rec_mean")
    if rec_mean is not None:
        pct = max(0.0, min(100.0, (rec_mean - 1.0) / 4.0 * 100.0))
        gauge_html = f"""
          <div class="gauge-wrap">
            <div class="gauge-bar"><div class="gauge-dot" style="left:{pct:.0f}%;"></div></div>
            <div class="gauge-labels">
              <span>Strong Buy</span><span>Buy</span><span>Hold</span><span>Sell</span><span>Strong Sell</span>
            </div>
          </div>
        """

    st.markdown(
        f"""
        <div class="big-card hold">
          <div class="stat-lbl">Wall Street Target (12-month)</div>
          <div class="big-signal">{cur}{mean:,.2f}</div>
          <div class="big-caption">{upside_str} from {cur}{current_price:,.2f} · {conviction}</div>
          {gauge_html}
          <div class="stat-row">
            <div>
              <div class="stat-lbl">Low</div>
              <div class="stat-val">{cur}{low:,.2f}</div>
            </div>
            <div>
              <div class="stat-lbl">Consensus</div>
              <div class="stat-val">{cur}{mean:,.2f}</div>
            </div>
            <div>
              <div class="stat-lbl">High</div>
              <div class="stat-val">{cur}{high:,.2f}</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    no_target = (
        "Could not load the analyst view just now. It is tried again each time the page loads."
        if analyst is None
        else "No analyst coverage for this symbol (common for crypto / ETFs / indexes)"
    )
    st.markdown(
        f"""
        <div class="big-card hold">
          <div class="stat-lbl">Wall Street Target</div>
          <div class="big-signal">n/a</div>
          <div class="big-caption">{no_target}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.caption(
    "BUY appears only when the model is at least 25% confident, its past trades on this symbol went well enough, "
    "the price is not falling hard and analysts do not see downside. Treat it as a filter, not an advantage: "
    "replayed on 23 US and Hong Kong stocks over 2019–2026, BUY was right 57% of the time after 10 trading days, "
    "against 58% for the same stocks on any day. There is no SELL, because in that replay SELL calls lost money. "
    "Risk max 1–2% of your account per trade and always place the stop-loss order. Not financial advice. "
    "Past performance does not guarantee future results."
)
