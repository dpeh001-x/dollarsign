"""What buying in a prediction market really costs: spread, slippage and fees.

Simulation only. Nothing here sends an order.

A book is {"yes": [(price, size), ...], "no": [...]}: what can be bought on
each side right now, cheapest first, in dollars for a contract that pays $1.

Buying at once (a "taker") pays the prices in the book, rising as each level
is used up, plus the taker fee. Leaving an offer for others to hit (a "maker")
pays little or no fee, but may never be filled, and tends to be filled just
when the price is about to move against it. So paper trades here always take.

Both sites let a position run to settlement without another fee.
"""
from __future__ import annotations

import math
from typing import Any

Book = dict[str, list[tuple[float, float]]]

# Kalshi's general fee is 0.07 x contracts x price x (1 - price), times the
# series' multiplier. Makers pay a share of that in the series that charge
# them. (kalshi.com/docs/kalshi-fee-schedule.pdf; the shares are in the API docs.)
KALSHI_RATE = 0.07
KALSHI_MAKER_SHARE = {"quadratic": 0.0, "quadratic_with_maker_fees": 0.25, "quadratic_with_combo_maker_fees": 0.5}


class UnknownFees(ValueError):
    """The site uses a fee this module does not know, so any cost would be a guess."""


def fee_per_contract(source: str, fees: dict[str, Any], price: float, maker: bool = False) -> float:
    kind, curve = fees.get("type"), price * (1 - price)
    if source == "kalshi":
        if kind not in KALSHI_MAKER_SHARE or fees.get("multiplier") is None:
            raise UnknownFees(f"unknown Kalshi fee type {kind!r}")
        return KALSHI_RATE * fees["multiplier"] * curve * (KALSHI_MAKER_SHARE[kind] if maker else 1)
    if kind is None:
        return 0.0                                          # a market without fees
    if fees.get("rate") is None:
        raise UnknownFees(f"unknown Polymarket fee type {kind!r}")
    if maker and fees.get("takerOnly", True):
        return 0.0
    return fees["rate"] * curve ** fees.get("exponent", 1)


def buy(source: str, fees: dict[str, Any], book: Book, side: str, stake: float, worth: float = 1.0) -> dict[str, Any] | None:
    """Spend up to `stake` dollars, fees included, on `side` ("yes" or "no").

    Stops at prices that cost more than `worth`, what you think a contract is
    worth. None if nothing can be bought on those terms."""
    if side not in ("yes", "no"):
        raise ValueError("side must be yes or no")
    if not stake > 0:
        raise ValueError("the stake must be above 0")
    contracts = paid = fee = 0.0
    levels = book[side]
    for price, size in levels:
        each = fee_per_contract(source, fees, price)
        if price + each >= worth:
            break
        n = min(size, math.floor((stake - paid - fee) / (price + each) * 100 + 1e-9) / 100)      # both sites trade hundredths
        if n <= 0:
            break
        contracts, paid, fee = contracts + n, paid + n * price, fee + n * each
    if not contracts:
        return None
    # Kalshi rounds what leaves the account up to $0.0001, Polymarket rounds fees to $0.00001.
    cost = math.ceil((paid + fee) * 1e4 - 1e-6) / 1e4 if source == "kalshi" else paid + round(fee, 5)
    return {
        "side": side,
        "contracts": round(contracts, 2),
        "bestPrice": levels[0][0],
        "averagePrice": round(paid / contracts, 6),
        "slippage": round(paid - contracts * levels[0][0], 4),        # dollars paid beyond the best price
        "fee": round(cost - paid, 5),
        "cost": round(cost, 5),
        "breakEven": round(cost / contracts, 6),                      # how likely it must be for this to pay
        "filled": cost >= stake - 0.01 * (levels[0][0] + 1),          # False: the book or your limit ran out first
    }


def middle(book: Book, side: str) -> float | None:
    """The price of `side` halfway between what buyers and sellers ask, i.e. before any cost."""
    other = "no" if side == "yes" else "yes"
    if not book[side] or not book[other]:
        return None
    return round((book[side][0][0] + 1 - book[other][0][0]) / 2, 6)
