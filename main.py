"""Hourly Solana paper bot: patient rotation toward calm strength.

Wire notes (agent-fun/bars-replay/v1): the first line is a hello naming the
universe, caps and fees; each batch line then carries one fresh bar per
symbol plus the account after any fills; we answer every batch with exactly
one reply line holding our orders, and a done line ends the run. Orders
decided on a bar fill at the next bar's open, so nothing here chases the
close it just saw.

Strategy in one breath: rank every coin by blended 8h/20h momentum, dock
points for jumpy hourly returns, stay mostly in cash when the typical coin
is sliding, hold the best three, cut any holding down 5% from its cost,
and rebalance every eight bars. Long only, no leverage, pure stdlib.
"""

import json
import math
import sys

# --- tuning knobs for this entry -------------------------------------------
FAST = 8               # short momentum window, in bars
SLOW = 20              # long momentum window, in bars
REBALANCE_EVERY = 8    # bars between scheduled rotations
HOLD_AT_MOST = 3       # positions kept at once
STOP_LOSS = -0.05      # exit a holding this far under its average cost
VOL_DOCK = 1.15        # how hard realised volatility hurts the ranking
SLIP_CAP_BPS = 420     # widest next-open move we will accept on a fill
FIRST_TRADE_BAR = 8    # history needed before the first decision
TRADE_FLOOR = 10       # aim comfortably past the eight-trade guardrail
FLOOR_CHECK_FROM = 40  # bar from which a quiet bot starts forcing rotation


def median(values):
    """Middle value of a small list, or 0.0 when there is nothing to sort."""
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


class Ledger:
    """Everything remembered between batches: closes, account, fill count."""

    def __init__(self, hello):
        self.hello = hello
        self.symbols = [row["symbol"] for row in hello["symbols"]]
        self.meta = {row["symbol"]: row for row in hello["symbols"]}
        self.closes = {name: [] for name in self.symbols}
        self.latest = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.warmup = int(hello.get("warmup_bars", 0))
        self.filled = 0
        self.sent = 0
        self.pending_buys = None
        self.next_rotation = None
        self.serial = 0

    def absorb(self, batch):
        """Fold one batch into memory: bars first, then fills, then account."""
        seen = {}
        for bar in batch.get("bars", []):
            seen[bar["symbol"]] = bar
            self.latest[bar["symbol"]] = bar
        for name in self.symbols:
            bar = seen.get(name)
            self.closes[name].append(int(bar["c"]) if bar else None)
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.filled += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            row["symbol"]: (int(row["qty"]), int(row["cost_quote_units"]))
            for row in account.get("positions", [])
            if int(row["qty"]) > 0
        }

    def close_now(self, name):
        bar = self.latest.get(name)
        return int(bar["c"]) if bar else None

    def worth(self, name, qty):
        """Quote-unit value of qty at the latest close, truncated like the house."""
        price = self.close_now(name)
        if price is None or qty <= 0:
            return 0
        meta = self.meta[name]
        scale = 10 ** int(self.hello["capital"]["quote_scale"])
        return qty * price * scale // 10 ** (int(meta["qty_scale"]) + int(meta["price_scale"]))

    def fresh_id(self):
        self.serial += 1
        return "r%d" % self.serial


def window_return(series, bars_back):
    """Close-to-close return over bars_back steps; None without both ends."""
    if len(series) <= bars_back:
        return None
    now, then = series[-1], series[-1 - bars_back]
    if now is None or then is None or then <= 0:
        return None
    return now / then - 1.0


def hourly_jitter(series, lookback=18):
    """Std-dev of recent one-bar log returns: the jumpiness we penalise."""
    moves = []
    tail = series[-lookback - 1:]
    for prev, cur in zip(tail, tail[1:]):
        if prev and cur and prev > 0 and cur > 0:
            moves.append(math.log(cur / prev))
    if len(moves) < 4:
        return 0.01
    mean = sum(moves) / len(moves)
    return math.sqrt(sum((m - mean) ** 2 for m in moves) / len(moves))


def rank_universe(book):
    """Score each coin: momentum blend minus a volatility dock, best first."""
    scored = []
    for name in book.symbols:
        series = book.closes[name]
        fast = window_return(series, FAST)
        slow = window_return(series, SLOW)
        if fast is None:
            continue
        slow = fast if slow is None else slow
        # A coin far under its recent peak is falling, not resting: dock it.
        recent = [c for c in series[-24:] if c]
        off_peak = (series[-1] / max(recent) - 1.0) if recent and series[-1] else 0.0
        score = 0.62 * fast + 0.38 * slow + 0.25 * off_peak
        score -= VOL_DOCK * hourly_jitter(series) * math.sqrt(FAST)
        scored.append((score, fast, name))
    scored.sort(key=lambda row: (-row[0], row[2]))
    return scored


def market_mood(book):
    """(typical 12h return, share of coins rising) across the universe."""
    moves = []
    for name in book.symbols:
        move = window_return(book.closes[name], 12)
        if move is not None:
            moves.append(move)
    if not moves:
        return 0.0, 0.5
    rising = sum(1 for m in moves if m > 0) / len(moves)
    return median(moves), rising


def buy_orders(book, wanted, exposure):
    """Split the exposure budget over wanted coins we do not already hold."""
    caps = book.hello["caps"]
    floor = int(book.hello["fees"]["min_notional_quote_units"])
    room_slots = min(HOLD_AT_MOST, int(caps["max_open_positions"])) - len(book.positions)
    newcomers = [n for n in wanted if n not in book.positions and book.close_now(n)]
    newcomers = newcomers[:max(0, room_slots)]
    if not newcomers or book.cash <= 0:
        return []
    budget = int(book.equity * exposure)
    already = sum(book.worth(n, q) for n, (q, _c) in book.positions.items())
    spendable = min(book.cash, max(0, budget - already))
    slice_each = spendable // len(newcomers)
    weight_cap = int(caps["max_weight_bps"]) * book.equity // 10000
    slice_each = min(slice_each, int(weight_cap * 0.96))
    if slice_each < floor:
        return []
    orders = []
    for name in newcomers:
        orders.append({
            "side": "buy", "client_id": book.fresh_id(), "symbol": name,
            "notional_quote_units": str(slice_each),
            "max_slippage_bps": SLIP_CAP_BPS,
        })
    return orders


def sell_order(book, name):
    qty, _cost = book.positions[name]
    return {
        "side": "sell", "client_id": book.fresh_id(), "symbol": name,
        "qty": str(qty), "max_slippage_bps": SLIP_CAP_BPS,
    }


def decide(book, seq):
    """Orders for this batch: stops first, then rotation, then the floor."""
    if seq < book.warmup:
        return []
    # Buys queued behind yesterday's sells go out now that cash has landed.
    if book.pending_buys is not None:
        wanted, exposure = book.pending_buys
        book.pending_buys = None
        return buy_orders(book, wanted, exposure)

    # Stop-loss sweep runs every bar, rotation or not.
    bleeding = []
    for name, (qty, cost) in sorted(book.positions.items()):
        if cost > 0 and book.worth(name, qty) / cost - 1.0 <= STOP_LOSS:
            bleeding.append(name)
    if bleeding:
        return [sell_order(book, name) for name in bleeding]

    if book.next_rotation is None:
        book.next_rotation = max(FIRST_TRADE_BAR, book.warmup)
    ranked = rank_universe(book)
    if not ranked:
        return []
    typical, breadth = market_mood(book)
    # Exposure follows the tape: bold when the typical coin climbs, shy
    # when it slides, because cash alone beats buy-and-hold in a selloff.
    if typical > 0.006 and breadth >= 0.57:
        exposure, bar_to_clear = 0.78, 0.0
    elif typical > -0.008 and breadth >= 0.42:
        exposure, bar_to_clear = 0.48, 0.004
    else:
        exposure, bar_to_clear = 0.22, 0.010

    quiet = seq >= FLOOR_CHECK_FROM and book.filled + book.sent < TRADE_FLOOR
    if seq < book.next_rotation and not quiet:
        return []
    book.next_rotation = seq + REBALANCE_EVERY

    wanted = [name for score, _f, name in ranked[:HOLD_AT_MOST] if score > bar_to_clear]
    if quiet and len(wanted) < 2:
        # Guardrail insurance: own the least-bad coins rather than sit out
        # and finish under the minimum trade count.
        wanted = [name for _s, _f, name in ranked[:2]]
        exposure = max(exposure, 0.36)
    leaving = [name for name in sorted(book.positions) if name not in wanted]
    if quiet and not leaving and book.positions and set(wanted) == set(book.positions):
        # Held the same names too long with too few trades: rotate the
        # weakest holding into the best outsider.
        outsiders = [name for _s, _f, name in ranked if name not in book.positions]
        if outsiders:
            leaving = [ranked[-1][2]] if ranked[-1][2] in book.positions else [sorted(book.positions)[-1]]
            wanted = [n for n in wanted if n not in leaving] + outsiders[:1]
    if leaving:
        book.pending_buys = (wanted, exposure)
        return [sell_order(book, name) for name in leaving]
    return buy_orders(book, wanted, exposure)


def main():
    book = None
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        kind = msg.get("type")
        if kind == "hello":
            book = Ledger(msg)
        elif kind == "batch" and book is not None:
            book.absorb(msg)
            orders = decide(book, int(msg["seq"]))
            cap = int(book.hello["caps"]["max_orders_per_bar"])
            orders = orders[:cap]
            book.sent += len(orders)
            reply = {"type": "reply", "seq": int(msg["seq"]), "orders": orders}
            sys.stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
