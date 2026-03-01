#!/usr/bin/env python3
"""
Multi-stock rotation trading bot.
Exit-first-then-enter; one directional position at a time (long strongest bullish or short strongest bearish).
"""

import os
import sys
import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

import requests

# =============================================================================
# CONFIGURATION
# =============================================================================

STOCKS = ["Fanta", "Pepsi", "Coca-Cola"]
BASE_URL = "https://quant.devclub.in/backend/api"
POLL_INTERVAL_SEC = 0.3   # SUPER AGGRESSIVE: at least 1 trade every 0.3 sec
LONG_LIMIT = 50
SHORT_LIMIT = 50
CAPITAL_USAGE_LIMIT_PCT = 0.85   # Use most capital for max profit
ENTER_LOT_SIZE = 25   # Large size = max profit per trade

# Fast reaction
FAST_BARS = 2
SLOW_BARS = 5
MIN_BARS_FOR_SIGNAL = 2
FORCE_TRADE_EVERY_CYCLE = True   # COMPULSORY: always place ≥1 order per cycle

LOOKBACK_14 = 14
LOOKBACK_28 = 28
MIN_BARS_FOR_TRADE = 29
ROTATION_THRESHOLD = 0.006

# Lock profit a bit higher per trade to increase PnL; cut loss fast
TAKE_PROFIT_PCT = 0.0025  # Exit at 0.25% profit (more $ per winner)
STOP_LOSS_PCT = 0.003     # Cut loss at 0.3%
MIN_MOMENTUM_PCT = 0.0001  # Very low = trade on tiny moves (more trades)
PRICE_QUEUE_LEN = 32
ONE_POSITION_AT_A_TIME = False  # Allow positions in multiple stocks = more opportunities

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# =============================================================================
# STATE (per-stock)
# =============================================================================


def _make_price_deque() -> deque:
    return deque(maxlen=PRICE_QUEUE_LEN)


# Learning: keep last N closed trades for adaptive behavior
RECENT_TRADES_LEN = 30
ADAPT_EVERY_N_CYCLES = 10


@dataclass
class BotState:
    cash: float = 0.0
    last_portfolio_response: Optional[dict] = None
    cycle_count: int = 0
    realized_pnl: float = 0.0
    recent_trades: List[Tuple[str, str, float]] = field(default_factory=list)  # (symbol, side, pnl)
    # Per-stock: key = symbol
    positions: dict = field(default_factory=dict)
    entry_prices: dict = field(default_factory=dict)
    price_histories: dict = field(default_factory=dict)

    def ensure_stocks(self) -> None:
        for s in STOCKS:
            if s not in self.positions:
                self.positions[s] = 0
            if s not in self.entry_prices:
                self.entry_prices[s] = None
            if s not in self.price_histories:
                self.price_histories[s] = _make_price_deque()


state = BotState()


# =============================================================================
# API LAYER
# =============================================================================


def _get_headers() -> dict:
    token = os.environ.get("QUANT_JWT_TOKEN") or os.environ.get("JWT_TOKEN")
    if not token:
        logger.warning("No JWT token found. Set QUANT_JWT_TOKEN or JWT_TOKEN.")
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def get_portfolio() -> Optional[dict]:
    url = f"{BASE_URL}/portfolio"
    try:
        r = requests.get(url, headers=_get_headers(), timeout=10)
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, dict) and not isinstance(data, list):
            logger.warning("get_portfolio: unexpected response type %s", type(data))
            return None
        state.last_portfolio_response = data if isinstance(data, dict) else {"positions": data}
        return state.last_portfolio_response
    except requests.exceptions.Timeout:
        logger.error("get_portfolio: request timeout")
        return None
    except requests.exceptions.RequestException as e:
        logger.error("get_portfolio failed: %s", e)
        return None
    except ValueError as e:
        logger.error("get_portfolio invalid JSON: %s", e)
        return None


def get_current_prices(portfolio: Optional[dict] = None) -> dict:
    """Return dict symbol -> price for all STOCKS; missing/Invalid -> omit."""
    if portfolio is None:
        portfolio = get_portfolio()
    out = {}
    if not portfolio:
        return out
    prices = portfolio.get("current_prices", {})
    if not isinstance(prices, dict):
        return out
    for s in STOCKS:
        if s in prices:
            try:
                out[s] = float(prices[s])
            except (TypeError, ValueError):
                pass
    return out


def place_order(stock: str, order_type: str, quantity: int, price: float) -> bool:
    if quantity <= 0:
        logger.warning("place_order: quantity must be positive, got %s", quantity)
        return False
    url = f"{BASE_URL}/orders"
    payload = {
        "stock_symbol": stock,
        "order_type": order_type,
        "quantity": quantity,
        "price": price,
    }
    try:
        r = requests.post(url, headers=_get_headers(), json=payload, timeout=10)
        r.raise_for_status()
        logger.info("ORDER | %s | %s %d @ %.4f", order_type.upper(), stock, quantity, price)
        # Update local state so multi-action cycle sees new position
        state.ensure_stocks()
        pos = state.positions.get(stock, 0)
        if order_type == "buy":
            state.positions[stock] = pos + quantity
        else:
            state.positions[stock] = pos - quantity
        return True
    except requests.exceptions.RequestException as e:
        logger.error("place_order failed: %s", e)
        return False
    except ValueError as e:
        logger.error("place_order invalid JSON: %s", e)
        return False


def update_position(portfolio: Optional[dict] = None) -> None:
    portfolio = portfolio or state.last_portfolio_response or get_portfolio()
    state.ensure_stocks()
    if not portfolio:
        return
    state.cash = float(portfolio.get("cash_balance", 0))
    positions = portfolio.get("positions", {})
    if isinstance(positions, dict):
        for s in STOCKS:
            state.positions[s] = int(positions.get(s, 0))


def record_closed_trade(symbol: str, entry: float, exit_price: float, pos: int) -> None:
    """Record realized PnL when we close a position; used for learning and total PnL."""
    if entry is None or entry <= 0:
        return
    trade_pnl = (exit_price - entry) * pos
    state.realized_pnl += trade_pnl
    side = "long" if pos > 0 else "short"
    state.recent_trades.append((symbol, side, trade_pnl))
    if len(state.recent_trades) > RECENT_TRADES_LEN:
        state.recent_trades.pop(0)


# =============================================================================
# PREDICTION & MOMENTUM (per stock)
# =============================================================================


def get_mom_14(symbol: str) -> Optional[float]:
    """14-bar momentum (return) for symbol; None if insufficient data."""
    q = state.price_histories.get(symbol)
    if not q or len(q) < LOOKBACK_14 + 1:
        return None
    prices = list(q)
    past = prices[-LOOKBACK_14 - 1]
    curr = prices[-1]
    if past <= 0:
        return None
    return (curr - past) / past


def get_prediction(symbol: str) -> float:
    """Return 0 (bearish), 0.5 (neutral), or 1 (bullish) for symbol."""
    q = state.price_histories.get(symbol)
    if not q or len(q) < LOOKBACK_28:
        return 0.5

    prices = list(q)
    current = prices[-1]
    past_14 = prices[-LOOKBACK_14 - 1] if len(prices) > LOOKBACK_14 else prices[0]
    past_28 = prices[-LOOKBACK_28 - 1] if len(prices) > LOOKBACK_28 else prices[0]

    if past_14 <= 0 or past_28 <= 0:
        return 0.5
    mom_14 = (current - past_14) / past_14
    mom_28 = (past_14 - past_28) / past_28 if past_28 else 0

    if mom_14 > 0.006 and (mom_28 <= 0 or mom_14 >= mom_28):
        return 1.0
    if mom_14 < -0.006 and (mom_28 >= 0 or mom_14 <= mom_28):
        return 0.0
    return 0.5


def get_buy_sell(symbol: str, current_prediction: float) -> int:
    """+1 buy, -1 sell, 0 neutral."""
    q = state.price_histories.get(symbol)
    if not q or len(q) < LOOKBACK_14 + 1:
        return 0
    prices = list(q)
    current_price_change = 1 if prices[-1] > prices[-LOOKBACK_14 - 1] else (-1 if prices[-1] < prices[-LOOKBACK_14 - 1] else 0)
    pred_signal = 2 * current_prediction - 1
    if current_price_change > 0:
        return int(max(-1, min(1, pred_signal)))
    if current_price_change < 0:
        return int(max(-1, min(1, -pred_signal)))
    return 0


# =============================================================================
# ROTATION: strongest bullish / strongest bearish
# =============================================================================


def select_strongest_bullish_and_bearish() -> Tuple[Optional[str], Optional[str]]:
    """
    Strongest bullish = stock with highest mom_14.
    Strongest bearish (weakest) = stock with lowest mom_14.
    Returns (strongest_bullish_symbol, strongest_bearish_symbol).
    """
    mom_data = []
    for s in STOCKS:
        q = state.price_histories.get(s)
        if not q or len(q) < MIN_BARS_FOR_TRADE:
            continue
        m = get_mom_14(s)
        if m is not None:
            mom_data.append((s, m))

    if not mom_data:
        return None, None
    mom_data.sort(key=lambda x: x[1], reverse=True)
    strongest_bullish = mom_data[0][0]
    strongest_bearish = mom_data[-1][0]
    return strongest_bullish, strongest_bearish


def get_target_position(
    strongest_bullish: Optional[str],
    strongest_bearish: Optional[str],
    current_prices: dict,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (target_stock, target_side): target_side is 'long' or 'short' or None.
    Only one position: prefer stronger |mom_14|; only enter if above ROTATION_THRESHOLD.
    """
    mom_bull = get_mom_14(strongest_bullish) if strongest_bullish else None
    mom_bear = get_mom_14(strongest_bearish) if strongest_bearish else None

    can_long = strongest_bullish and mom_bull is not None and mom_bull > ROTATION_THRESHOLD
    can_short = strongest_bearish and mom_bear is not None and mom_bear < -ROTATION_THRESHOLD

    if not can_long and not can_short:
        return None, None
    if can_long and not can_short:
        return strongest_bullish, "long"
    if can_short and not can_long:
        return strongest_bearish, "short"
    if abs(mom_bull) >= abs(mom_bear):
        return strongest_bullish, "long"
    return strongest_bearish, "short"


# =============================================================================
# EXIT / ENTER HELPERS (per stock)
# =============================================================================


def _take_profit_stop_loss_exit(symbol: str, price: float) -> bool:
    pos = state.positions.get(symbol, 0)
    entry = state.entry_prices.get(symbol)
    if entry is None or pos == 0:
        return False
    change = (price - entry) / entry
    if pos > 0:
        return change >= TAKE_PROFIT_PCT or change <= -STOP_LOSS_PCT
    return change <= -TAKE_PROFIT_PCT or change >= STOP_LOSS_PCT


def exit_condition(symbol: str, price: float, current_prediction: float) -> bool:
    if _take_profit_stop_loss_exit(symbol, price):
        return True
    q = state.price_histories.get(symbol)
    if not q or len(q) < MIN_BARS_FOR_TRADE:
        return False
    prices = list(q)
    current_price_change = 1 if prices[-1] > prices[-LOOKBACK_14 - 1] else (-1 if prices[-1] < prices[-LOOKBACK_14 - 1] else 0)
    pos = state.positions.get(symbol, 0)
    if current_prediction == 0.5:
        return True
    if pos > 0 and current_price_change < 0:
        return True
    if pos < 0 and current_price_change > 0:
        return True
    return False


def at_position_limit(symbol: str) -> bool:
    pos = state.positions.get(symbol, 0)
    return pos >= LONG_LIMIT or pos <= -SHORT_LIMIT


def get_win_rate() -> float:
    """Win rate over recent trades (for learning)."""
    if not state.recent_trades:
        return 0.5
    wins = sum(1 for (_, _, pnl) in state.recent_trades if pnl > 0)
    return wins / len(state.recent_trades)


def get_adaptive_lot_mult() -> float:
    """Evolve: reduce size when losing (competing bots), increase when winning."""
    wr = get_win_rate()
    if wr < 0.4:
        return 0.6
    if wr < 0.5:
        return 0.8
    if wr > 0.65:
        return 1.25
    if wr > 0.55:
        return 1.1
    return 1.0


def require_stronger_signal() -> bool:
    """In competitive environment, require more confirmation when we're losing."""
    return get_win_rate() < 0.45


def get_enter_lot_size(symbol: str, price: float, side: str) -> int:
    if price <= 0:
        return 0
    mult = get_adaptive_lot_mult()
    base = max(1, int(ENTER_LOT_SIZE * mult))
    pos = state.positions.get(symbol, 0)
    max_by_capital = int((state.cash * CAPITAL_USAGE_LIMIT_PCT) / price)
    if side == "long":
        max_long = LONG_LIMIT - pos
        lot = min(base, max_long, max_by_capital)
        room = max_long
    else:
        max_short = SHORT_LIMIT + pos
        lot = min(base, max_short, max_by_capital)
        room = max_short
    if lot <= 0 and room > 0 and state.cash > 0:
        lot = 1
    if 0 < lot < 3 and room >= 3 and state.cash >= price * 3:
        lot = min(3, room, int(state.cash / price))
    return max(0, lot)


# =============================================================================
# MAIN STRATEGY: TREND CAPTURE MODE (exit first, then enter)
# =============================================================================


def _get_breakout_breakdown(symbol: str) -> Tuple[bool, bool]:
    """Return (breakout, breakdown). When losing (competing bots), require stronger signal (3 bars)."""
    q = state.price_histories.get(symbol)
    strong = require_stronger_signal()
    min_bars = 3 if strong else 2
    if not q or len(q) < min_bars:
        return False, False
    prices = list(q)
    p_curr = prices[-1]
    p_prev = prices[-2]
    if p_prev <= 0:
        return False, False
    if strong and len(prices) >= 3:
        p_prev2 = prices[-3]
        if p_prev2 <= 0:
            return False, False
        breakout = p_curr > p_prev > p_prev2
        breakdown = p_curr < p_prev < p_prev2
        return breakout, breakdown
    if len(prices) >= SLOW_BARS:
        p_fast = prices[-FAST_BARS]
        p_slow = prices[-SLOW_BARS]
        if p_fast <= 0 or p_slow <= 0:
            return False, False
        mom_fast = p_curr - p_fast
        mom_slow = p_curr - p_slow
        breakout = mom_fast > 0 and mom_slow > 0
        breakdown = mom_fast < 0 and mom_slow < 0
    else:
        breakout = p_curr > p_prev
        breakdown = p_curr < p_prev
    return breakout, breakdown


def _apply_trend_capture_for_stock(symbol: str, price: float) -> Optional[str]:
    """
    Trend capture: exit on TP/SL or reversal, enter on breakout/breakdown. No early return.
    """
    q = state.price_histories.get(symbol)
    if not q or len(q) < MIN_BARS_FOR_SIGNAL:
        return None
    prices = list(q)
    breakout, breakdown = _get_breakout_breakdown(symbol)
    pos = state.positions.get(symbol, 0)
    entry = state.entry_prices.get(symbol)

    # ----- EXIT: Take-profit / Stop-loss -----
    if pos != 0 and entry is not None and entry > 0:
        ret = (price - entry) / entry
        if pos > 0 and (ret >= TAKE_PROFIT_PCT or ret <= -STOP_LOSS_PCT):
            qty = abs(pos)
            if place_order(symbol, "sell", qty, price):
                record_closed_trade(symbol, entry, price, pos)
                state.entry_prices[symbol] = None
                return f"SELL {symbol} {qty} @ {price:.2f} (TP/SL)"
        elif pos < 0 and (ret <= -TAKE_PROFIT_PCT or ret >= STOP_LOSS_PCT):
            qty = abs(pos)
            if place_order(symbol, "buy", qty, price):
                record_closed_trade(symbol, entry, price, pos)
                state.entry_prices[symbol] = None
                return f"BUY (cover) {symbol} {qty} @ {price:.2f} (TP/SL)"

    # ----- EXIT: Trend reversal -----
    if pos > 0 and breakdown:
        qty = abs(pos)
        if place_order(symbol, "sell", qty, price):
            if entry is not None and entry > 0:
                record_closed_trade(symbol, entry, price, pos)
            state.entry_prices[symbol] = None
            return f"SELL {symbol} {qty} @ {price:.2f}"
    if pos < 0 and breakout:
        qty = abs(pos)
        if place_order(symbol, "buy", qty, price):
            if entry is not None and entry > 0:
                record_closed_trade(symbol, entry, price, pos)
            state.entry_prices[symbol] = None
            return f"BUY (cover) {symbol} {qty} @ {price:.2f}"

    # ----- ENTER: when flat -----
    if pos != 0:
        return None
    if ONE_POSITION_AT_A_TIME and any(state.positions.get(s, 0) != 0 for s in STOCKS if s != symbol):
        return None
    lot_long = get_enter_lot_size(symbol, price, "long")
    lot_short = get_enter_lot_size(symbol, price, "short")
    if breakout and lot_long > 0:
        if place_order(symbol, "buy", lot_long, price):
            state.entry_prices[symbol] = price
            return f"BUY {symbol} {lot_long} @ {price:.2f}"
    if breakdown and lot_short > 0:
        if place_order(symbol, "sell", lot_short, price):
            state.entry_prices[symbol] = price
            return f"SELL {symbol} {lot_short} @ {price:.2f}"
    return None


def _force_trade_for_stock(symbol: str, price: float, cycle_parity: int) -> Optional[str]:
    """Force an entry when flat: use last tick direction or cycle_parity. Always try at least 1 share."""
    pos = state.positions.get(symbol, 0)
    if pos != 0:
        return None
    if at_position_limit(symbol):
        return None
    lot_long = get_enter_lot_size(symbol, price, "long")
    lot_short = get_enter_lot_size(symbol, price, "short")
    # If capital limit gives 0, still try 1 share (API may allow or cash may be stale)
    if lot_long <= 0 and lot_short <= 0:
        lot_long, lot_short = 1, 1
    q = state.price_histories.get(symbol)
    if q and len(q) >= 2:
        # Last tick: up -> buy, down -> sell
        if q[-1] > q[-2] and lot_long > 0:
            if place_order(symbol, "buy", lot_long, price):
                state.entry_prices[symbol] = price
                return f"BUY {symbol} {lot_long} @ {price:.2f} (force)"
        elif q[-1] < q[-2] and lot_short > 0:
            if place_order(symbol, "sell", lot_short, price):
                state.entry_prices[symbol] = price
                return f"SELL {symbol} {lot_short} @ {price:.2f} (force)"
    # No history or flat: alternate by cycle and symbol so we always trade
    if cycle_parity % 2 == 0 and lot_long > 0:
        if place_order(symbol, "buy", lot_long, price):
            state.entry_prices[symbol] = price
            return f"BUY {symbol} {lot_long} @ {price:.2f} (force)"
    elif lot_short > 0:
        if place_order(symbol, "sell", lot_short, price):
            state.entry_prices[symbol] = price
            return f"SELL {symbol} {lot_short} @ {price:.2f} (force)"
    return None


def _has_enter_signal(symbol: str, price: float) -> Optional[str]:
    """Returns 'long' or 'short' if symbol has breakout or breakdown; else None."""
    breakout, breakdown = _get_breakout_breakdown(symbol)
    if breakout:
        return "long"
    if breakdown:
        return "short"
    return None


def apply_strategy(current_prices: dict) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Multiple actions per cycle: do ALL exits, then ALL enters. Force one trade if none and FORCE_TRADE.
    """
    state.ensure_stocks()
    strongest_bullish, strongest_bearish = select_strongest_bullish_and_bearish()
    actions: list[str] = []

    # 1) ROTATION: exit other stocks if ONE_POSITION_AT_A_TIME and another has enter signal
    if ONE_POSITION_AT_A_TIME:
        for symbol in STOCKS:
            price = current_prices.get(symbol)
            if price is None or state.positions.get(symbol, 0) != 0:
                continue
            if _has_enter_signal(symbol, price) is None:
                continue
            for other in STOCKS:
                if other == symbol:
                    continue
                pos = state.positions.get(other, 0)
                if pos == 0:
                    continue
                p = current_prices.get(other)
                if p is None:
                    continue
                qty = abs(pos)
                entry_other = state.entry_prices.get(other)
                if pos > 0 and place_order(other, "sell", qty, p):
                    if entry_other is not None and entry_other > 0:
                        record_closed_trade(other, entry_other, p, pos)
                    state.entry_prices[other] = None
                    actions.append(f"ROTATE OUT {other} (sell {qty} @ {p:.2f})")
                    break
                elif pos < 0 and place_order(other, "buy", qty, p):
                    if entry_other is not None and entry_other > 0:
                        record_closed_trade(other, entry_other, p, pos)
                    state.entry_prices[other] = None
                    actions.append(f"ROTATE OUT {other} (cover {qty} @ {p:.2f})")
                    break

    # 2) EXIT then ENTER: process every stock (multiple actions per cycle)
    for symbol in STOCKS:
        price = current_prices.get(symbol)
        if price is None:
            continue
        log = _apply_trend_capture_for_stock(symbol, price)
        if log:
            actions.append(log)
    # Second pass: more enters (e.g. after we exited something)
    for symbol in STOCKS:
        price = current_prices.get(symbol)
        if price is None:
            continue
        log = _apply_trend_capture_for_stock(symbol, price)
        if log:
            actions.append(log)

    # 4) FORCE TRADE (COMPULSORY): at least 1 order every 0.3s — try every stock until one fills
    if FORCE_TRADE_EVERY_CYCLE and not actions:
        for i, symbol in enumerate(STOCKS):
            price = current_prices.get(symbol)
            if price is None or price <= 0:
                continue
            log = _force_trade_for_stock(symbol, price, state.cycle_count + i)
            if log:
                actions.append(log)
                break

    state.cycle_count += 1
    action_log = "; ".join(actions) if actions else None
    return strongest_bullish, strongest_bearish, action_log


# =============================================================================
# PnL SUMMARY (per-stock + total; same value drives website dashboard)
# =============================================================================


def _pnl_string_for_symbol(symbol: str) -> str:
    pos = state.positions.get(symbol, 0)
    entry = state.entry_prices.get(symbol)
    q = state.price_histories.get(symbol)
    if entry is None or pos == 0 or not q:
        return ""
    last = q[-1]
    diff = (last - entry) * pos
    pct = (last - entry) / entry * 100 if entry else 0
    return f" {symbol} PnL:{diff:+.2f} ({pct:+.2f}%)"


def get_total_pnl_from_portfolio(portfolio: Optional[dict]) -> Optional[float]:
    """Extract total PnL from API response (same as website dashboard)."""
    if not portfolio or not isinstance(portfolio, dict):
        return None
    for key in ("total_pnl", "pnl", "total_pnl_all_stocks", "total_PnL", "Total P&L"):
        val = portfolio.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return None


def compute_unrealized_pnl(current_prices: dict) -> float:
    """Unrealized PnL from current positions and entry prices."""
    total = 0.0
    for s in STOCKS:
        pos = state.positions.get(s, 0)
        entry = state.entry_prices.get(s)
        price = current_prices.get(s)
        if entry is None or pos == 0 or price is None:
            continue
        total += (price - entry) * pos
    return total


# =============================================================================
# MAIN LOOP
# =============================================================================


def run_cycle() -> None:
    state.ensure_stocks()
    portfolio = get_portfolio()
    if not portfolio:
        logger.warning("Skipping cycle: could not fetch portfolio.")
        return

    update_position(portfolio)
    current_prices = get_current_prices(portfolio)
    if not current_prices:
        logger.warning("Skipping cycle: no current_prices.")
        return

    for symbol, price in current_prices.items():
        if symbol in state.price_histories:
            state.price_histories[symbol].append(price)

    strongest_bullish, strongest_bearish, action_log = apply_strategy(current_prices)

    portfolio_after = get_portfolio()
    if portfolio_after:
        update_position(portfolio_after)

    strongest = strongest_bullish or "—"
    weakest = strongest_bearish or "—"
    action = action_log or "no trade"
    logger.info(
        "CYCLE | strongest=%s | weakest=%s | action=%s",
        strongest,
        weakest,
        action,
    )
    pnl_parts = [_pnl_string_for_symbol(s) for s in STOCKS if state.positions.get(s, 0) != 0]
    if pnl_parts:
        logger.info("Position PnL:%s", "".join(pnl_parts))

    # CURRENT PNL: realized (from closed trades) + unrealized (open positions)
    unrealized = compute_unrealized_pnl(current_prices)
    total_pnl = state.realized_pnl + unrealized
    api_pnl = get_total_pnl_from_portfolio(portfolio_after)
    if api_pnl is not None:
        logger.info(">>> CURRENT PNL (API/website): $%.2f <<<", api_pnl)
    logger.info(
        ">>> CURRENT PNL: $%.2f (realized: $%.2f + unrealized: $%.2f) | Cash: $%.2f <<<",
        total_pnl, state.realized_pnl, unrealized, state.cash,
    )
    if state.recent_trades and state.cycle_count % ADAPT_EVERY_N_CYCLES == 0:
        wr = get_win_rate()
        mult = get_adaptive_lot_mult()
        logger.info(">>> EVOLVE | win_rate=%.0f%% | lot_mult=%.2f | recent_trades=%d <<<", wr * 100, mult, len(state.recent_trades))


def main() -> None:
    if not os.environ.get("QUANT_JWT_TOKEN") and not os.environ.get("JWT_TOKEN"):
        logger.error("Set QUANT_JWT_TOKEN or JWT_TOKEN environment variable.")
        sys.exit(1)

    logger.info(
        "SUPER AGGRESSIVE MODE | stocks=%s | poll=%.2fs (≥1 trade/%.1fs) | limit=±%d | lot=%d",
        STOCKS,
        POLL_INTERVAL_SEC,
        POLL_INTERVAL_SEC,
        LONG_LIMIT,
        ENTER_LOT_SIZE,
    )

    while True:
        try:
            run_cycle()
        except KeyboardInterrupt:
            logger.info("Stopped by user.")
            break
        except Exception as e:
            logger.exception("Cycle error: %s", e)
        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    main()
