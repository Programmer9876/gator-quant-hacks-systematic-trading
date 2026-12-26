"""
option_reference.py -- a second version of the option simulator, in plain Python, to check the C++ one day by day.

Written from the texts of opt_sim.hpp, opt_spec.hpp, opt_smile.hpp, opt_margin.hpp and opt_chain.hpp and the hand-made cases of
test_options.cpp, before the .cpp files were read (the last details, marked "Engine's choice", were settled by comparing results on made-up chains and
then by reading them). A mistake would have to be made twice to stay hidden. Slow and simple; tests/test_option_reference.py compares the two on made-up chains.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np
import pandas as pd
from dateutil.easter import easter

NAN = float("nan")


def cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def black(F: float, K: float, sd: float, D: float, put: bool) -> float:
    if not sd > 0:
        return D * max(K - F if put else F - K, 0.0)
    a = math.log(F / K) / sd + sd / 2
    return D * (K * cdf(sd - a) - F * cdf(-a)) if put else D * (F * cdf(a) - K * cdf(a - sd))


def black_delta(F: float, K: float, sd: float, put: bool) -> float:
    a = math.log(F / K) / sd + sd / 2 if sd > 0 else (math.inf if F > K else -math.inf if F < K else 0.0)
    return cdf(a) - (1.0 if put else 0.0)


def implied_sd(price: float, F: float, K: float, D: float, put: bool) -> float:
    if not (price > black(F, K, 0, D, put) and price < D * (K if put else F)):
        return NAN
    lo, hi = 0.0, 1.0
    while black(F, K, hi, D, put) < price:
        hi *= 2
        if hi > 64:
            return NAN
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if black(F, K, m, D, put) < price else (lo, m)
    return (lo + hi) / 2


# ------------------------------------------------------------------------------------------------ quotes
class Chain:
    """The arrays of option_data.build as dictionaries: quotes[t][expiry][(put, strike)] = (bid, ask) in dollars, strike in 1/1000."""

    def __init__(self, c: dict):
        self.days: pd.DataFrame = c["days"]
        self.day = [d.toordinal() for d in self.days.index]
        self.T = len(self.day)
        self.col = {k: self.days[k].to_numpy(float) for k in self.days}
        self.quotes: list[dict] = []
        for t in range(self.T):
            q: dict = {}
            for i in range(c["first"][t], c["first"][t + 1]):
                q.setdefault(int(c["expiry"][i]), {})[(bool(c["put"][i]), int(c["strike"][i]))] = (c["bid"][i] / 10000, c["ask"][i] / 10000)
            self.quotes.append(q)
        self._smile: dict = {}

    @staticmethod
    def last(expiry: int) -> int:
        """Last trading day: the date itself, or the Friday before a Saturday, and Thursday when that is Good Friday."""
        d = pd.Timestamp(str(expiry))
        d -= pd.Timedelta(days=int(d.day_of_week == 5))
        return d.toordinal() - (d == pd.Timestamp(easter(d.year)) - pd.Timedelta(days=2))

    def ends(self, t: int, last: int) -> bool:
        return self.day[t] >= last or (t + 1 < self.T and self.day[t + 1] > last)

    def smile(self, t: int, expiry: int) -> "Smile":
        if (t, expiry) not in self._smile:
            self._smile[t, expiry] = Smile(self, t, expiry)
        return self._smile[t, expiry]


def middle(quote: tuple[float, float]) -> float:
    """Worked out in whole 1/10,000 dollars, so that two equally good strikes are a tie here exactly when they are one in the engine."""
    return (round(quote[0] * 10000) + round(quote[1] * 10000)) / 20000


class Smile:
    def __init__(self, c: Chain, t: int, expiry: int):
        S, self.q = c.col["close"][t], c.quotes[t].get(expiry, {})
        self.years = (c.last(expiry) - c.day[t]) / 365
        self.D = math.exp(-c.col["rate"][t] * self.years)
        pairs = []
        for (put, k), (b, a) in self.q.items():
            if not put and (True, k) in self.q:
                p = self.q[True, k]
                if b <= 0 or p[0] <= 0:
                    continue
                gap = middle((b, a)) - middle(p)
                pairs.append((abs(gap), k / 1000 + gap / self.D))
        six = sorted(x[1] for x in sorted(pairs)[:6])
        self.F = (six[(len(six) - 1) // 2] + six[len(six) // 2]) / 2 if six else NAN
        if not abs(self.F / S - 1) <= 0.03:
            self.F = S / self.D
        self._sd: dict = {}

    def sd(self, k: int) -> float:
        if k not in self._sd:
            K, out = k / 1000, NAN
            first = K <= self.F                                                 # the put is out of the money below the forward
            for put in (first, not first):
                b, a = self.q.get((put, k), (0.0, 0.0))
                if b > 0 and (out := implied_sd((b + a) / 2, self.F, K, self.D, put)) == out:
                    if put != first and self.q.get((first, k), (1.0, 0.0))[0] <= 0:       # no bid on the first: at most what is asked for it
                        most = implied_sd(self.q[first, k][1], self.F, K, self.D, first)
                        out = min(out, most) if most == most else out
                    break
            self._sd[k] = out
        return self._sd[k]


# ------------------------------------------------------------------------------------------------ the language
@dataclass
class Leg:
    ratio: float
    put: bool
    by: str
    x: float = 0.0
    dte: int = 0


@dataclass
class Spec:
    legs: list
    stock: float = 0.0
    size: float = 1.0
    dte: int = 30
    exit: int = 0
    tp: float = 0.0
    sl: float = 0.0
    ladder: int = 1
    hedge: float = -1.0
    calm: float = 0.0
    monthly: bool = False
    start: list = field(default_factory=list)
    stay: list = field(default_factory=list)


def parse(text: str) -> Spec:
    s = Spec([])
    for w in text.split(":", 1)[1].split():
        k, _, v = w.partition("=")
        if k == "monthly":
            s.monthly = True
        elif k == "legs":
            for x in v.split(","):
                ratio, kind, how, dte = re.fullmatch(r"([+-][\d.]+)([CP]):(d[\d.]+|m[\d.]+|atm|[+-][\d.]+|=|free)(?:@(\d+))?", x).groups()
                by, n = {"a": ("m", 1.0), "=": ("=", 0.0), "f": ("free", 0.0)}.get(how[0], (how[0], 0.0))
                if how[0] in "dm":
                    n = float(how[1:]) / 100
                elif how[0] in "+-":
                    by, n = "+", float(how) / 100
                s.legs.append(Leg(float(ratio), kind == "P", by, n, int(dte or 0)))
        elif k in ("if", "while"):
            (s.start if k == "if" else s.stay).extend((*re.fullmatch(r"(\w+)([<>])(-?[\d.]+)", x).groups(),) for x in v.split("&"))
        elif k == "hedge":
            s.hedge = 0.0 if v == "daily" else float(v)
        else:
            setattr(s, k, int(v) if k in ("dte", "exit", "ladder") else float(v))
    return s


def is_monthly(expiry: int) -> bool:
    d = pd.Timestamp(str(expiry))
    third = pd.Timestamp(d.year, d.month, 1) + pd.offsets.WeekOfMonth(week=2, weekday=4)
    return abs((d - third).days) <= 1


def thursday(expiry: int, listed: dict) -> bool:
    """A Thursday whose Friday or Saturday has options of its own: a weekly one, not that of the month."""
    d = pd.Timestamp(str(expiry))
    return d.day_of_week == 3 and any(int((d + pd.Timedelta(days=n)).strftime("%Y%m%d")) in listed for n in (1, 2))


# ------------------------------------------------------------------------------------------------ margin
@dataclass
class Held:
    units: float
    K: float
    put: bool
    last: int
    mark: float
    F: float = 0.0                                  # forward, volatility x sqrt(years) and discount: only the scan needs them
    sd: float = 0.0
    D: float = 1.0


def broker_margin(o: list[Held], stock: float, S: float, to_buy: bool = False) -> float:
    """The least a broker can ask for: every order in which sold options may look for their cover is tried."""
    def orders(put: bool, sold: bool) -> list:
        x = [h for h in o if h.put == put and (h.units < 0 if sold else h.units > 0)]
        return list(permutations(x)) if 1 < len(x) < 5 else [tuple(x)]
    calls = [_one_kind(a, b, False, max(stock, 0.0), S, first) for a in orders(False, True) for b in orders(False, False) for first in ((False, True) if stock > 0 else (False,))]
    puts = [_one_kind(a, b, True, 0.0, S) for a in orders(True, True) for b in orders(True, False)]
    best = math.inf
    for need_c, side_c, shares, _ in calls:
        for need_p, side_p, _, free in puts:
            need, guard = need_c + need_p, sorted(([h.K, n] for h, n in free), key=lambda g: 0.10 * g[0] + max(S - g[0], 0.0))
            for n, K in shares:
                base = (0.50 if to_buy else 0.25) * min(S, K)
                while n > 1e-12:
                    g = next((g for g in guard if g[1] > 1e-12), None) if not to_buy else None
                    m = min(n, g[1]) if g else n
                    need += m * (min(base, 0.10 * g[0] + max(S - g[0], 0.0)) if g else base)
                    if g:
                        g[1] -= m
                    n -= m
            best = min(best, need + max(side_c, side_p))
    return max(best + max(-stock, 0.0) * S * (0.50 if to_buy else 0.30), 0.0)


def _one_kind(sold: tuple, bought: tuple, put: bool, stock: float, S: float, stock_first: bool = False) -> tuple[float, float, list, list]:
    """Calls or puts alone, covered in the given order -> (net value, what this side can lose, shares under sold calls and the rest, bought options left over)."""
    need, side, shares, left = 0.0, 0.0, [], [[h, h.units] for h in bought]
    for h in sold:
        n = -h.units
        naked = max(0.20 * S - max((S - h.K) * (1 if put else -1), 0.0), 0.10 * (h.K if put else S))
        if stock_first and (m := min(n, stock)) > 0:
            shares.append((m, h.K))
            stock, n = stock - m, n - m
        for x in left:
            gap = max((h.K - x[0].K) * (1 if put else -1), 0.0)
            m = min(n, x[1])
            if m > 0 and x[0].last >= h.last and gap - h.mark < naked:
                side += m * gap
                need -= m * (h.mark - x[0].mark)
                n, x[1] = n - m, x[1] - m
        m = min(n, stock)
        if m > 0:
            shares.append((m, h.K))
            stock, n = stock - m, n - m
        side += n * naked
    return need + sum(n * h.mark for h, n in left), side, [*shares, (stock, math.inf)], [(h, n) for h, n in left if n > 0]


def scan_margin(o: list[Held], stock: float, S: float, down: float = 0.08, up: float = 0.06, vol: float = 0.25, minimum: float = 0.375, steps: int = 3) -> float:
    """The worst loss when the price moves by thirds of the largest jump and the volatility by a quarter of itself, either way."""
    worst = minimum * sum(max(-h.units, 0.0) for h in o)
    for move in [-down * i / steps for i in range(steps + 1)] + [up * i / steps for i in range(1, steps + 1)]:
        for v in (1 - vol, 1 + vol):
            worst = max(worst, -stock * S * move - sum(h.units * (black(h.F * (1 + move), h.K, h.sd * v, h.D, h.put) - black(h.F, h.K, h.sd, h.D, h.put)) for h in o))
    return worst


# ------------------------------------------------------------------------------------------------ the account
@dataclass
class Position:                                     # one leg of an open structure
    leg: Leg
    k: int
    expiry: int
    last: int
    units: float
    vol: float = NAN                                # last known volatility a year
    seen: tuple = (-1, ())                          # (day, answer) of value()
    basis: float = 1.0                              # last known forward x discount / fund. Engine's choice: a day without quotes keeps it


@dataclass
class Structure:
    legs: list
    shares: float
    premium: float                                  # received per share, after costs
    start: int
    pnl: float
    middle: float = 0.0                             # premium at middle prices. Engine's choice: gain and loss limits are shares of this one
    now: float = 0.0                                # shares after forced sales
    broken: bool = False                            # a part is gone, the rest is closed as soon as it has quotes
    wishes: list = field(default_factory=list)      # one a session: why it should be closed, "" = it should not


def simulate(chain: Chain, text: str, signals: dict[str, np.ndarray] | None = None, capital: float = 1e6, cost: float = 1.0, fee: float = 0.65, stock_half: float = 0.005,
             loan: float = 0.015, lag: int = 1, margin: str = "none") -> tuple[pd.DataFrame, pd.DataFrame]:
    """-> (days: excess, equity, cost, delta, broker), (trades: from, to, why, shares, premium, pnl)"""
    s, c, T = parse(text), chain, chain.T
    signals = {k: v for k, v in c.col.items()} | (signals or {})
    close, div, rate = c.col["close"], c.col["dividend"], c.col["rate"]
    cash, fund, hedge, book, trades = capital, 0.0, 0.0, [], []
    days = {k: np.full(T, np.nan) for k in ("excess", "equity", "cost", "delta", "broker", "scan")}
    before, called, wait_until, last_start = capital, False, -1, 0
    late = max(lag - 1, 0)                                                                       # sessions from a decision without a signal to its trade
    again = late                                                                                 # first row on which the next structure may start
    ruined = False

    def true(conditions: list, t: int) -> bool:
        if not conditions:
            return True
        if t - lag < 0:
            return False
        return all((signals[n][t - lag] > float(v)) if op == ">" else (signals[n][t - lag] < float(v)) for n, op, v in conditions)

    def value(p: Position, t: int) -> tuple:
        """(price, delta, forward, sd, discount) of a share of the option at the close; remembers the volatility."""
        if p.seen[0] == t:
            return p.seen[1]
        S, q = close[t], c.quotes[t].get(p.expiry, {})
        quote = q.get((p.leg.put, p.k))
        years = (p.last - c.day[t]) / 365
        D = math.exp(-rate[t] * years)
        if q:
            m = c.smile(t, p.expiry)
            p.basis = m.F * D / S
            if years > 0 and quote and (sd := m.sd(p.k)) == sd:
                p.vol = sd / math.sqrt(years)
        F, sd = S / D * p.basis, p.vol * math.sqrt(max(years, 0.0)) if p.vol == p.vol else 0.0
        price = (quote[0] + quote[1]) / 2 if quote else black(F, p.k / 1000, sd, D, p.leg.put)
        p.seen = t, (price, black_delta(F, p.k / 1000, sd, p.leg.put), F, sd, D)
        return p.seen[1]

    def held(t: int) -> list[Held]:
        return [Held(p.units, p.k / 1000, p.leg.put, p.last, v[0], *v[2:]) for x in book for p in x.legs for v in (value(p, t),)]

    def need(t: int, extra: list = (), to_buy: bool = False) -> float:
        return broker_margin([*held(t), *extra], fund + hedge, close[t], to_buy)

    def equity(t: int) -> float:
        return cash + (fund + hedge) * close[t] + sum(p.units * value(p, t)[0] for x in book for p in x.legs)

    def proceeds(p: Position, t: int, share: float = 1.0) -> tuple[float, float]:
        """(money for closing this share of a position at the quotes of the day, the part of it that is cost); a missing quote: the model price."""
        n, quote = p.units * share, c.quotes[t].get(p.expiry, {}).get((p.leg.put, p.k))
        mid, half = (sum(quote) / 2, cost * (quote[1] - quote[0]) / 2) if quote else (value(p, t)[0], 0.0)
        f = n * mid if quote and n > 0 and quote[0] <= 0 else abs(n) * (half + fee / 100)          # without a bid: given away for nothing
        return n * mid - f, f

    def pick(t: int) -> list | None:
        """The legs at the close of day t: [(leg, strike, expiry)], or None."""
        S, out, k0 = close[t], [], None
        for leg in s.legs:
            dte = leg.dte or s.dte
            able = [(abs(c.last(e) - c.day[t] - dte), e) for e in sorted(c.quotes[t]) if abs(c.last(e) - c.day[t] - dte) <= max(3, dte / 2)
                    and c.last(e) - c.day[t] > s.exit and not c.ends(t, c.last(e)) and (not s.monthly or is_monthly(e) and not thursday(e, c.quotes[t]))]
            if not able:
                return None
            e = min(able, key=lambda x: (x[0], -x[1]))[1]                                            # Engine's choice: of two equally near ones the later
            if any((g.dte or s.dte) != dte and f == e for g, _, f in out):                           # Engine's choice: different terms need different expiries
                return None
            q = c.quotes[t][e]
            strikes = sorted(k for put, k in q if put == leg.put and (leg.ratio > 0 or q[put, k][0] > 0))      # Engine's choice: a sold leg takes the nearest strike with a bid
            if leg.by == "d":
                m = c.smile(t, e)
                strikes = [k for k in strikes if m.sd(k) == m.sd(k)]
                dist = [abs(abs(black_delta(m.F, k / 1000, m.sd(k), leg.put)) - leg.x) for k in strikes]
            elif leg.by == "free":
                net = 0.0
                for g, k, f in out:
                    net -= g.ratio * middle(c.quotes[t][f][g.put, k])
                dist = [abs(net - leg.ratio * middle(q[leg.put, k])) for k in strikes]
            else:
                want = {"m": leg.x * S, "+": (k0 or 0) / 1000 + leg.x * S, "=": (k0 or 0) / 1000}[leg.by]
                dist = [abs(k / 1000 - want) for k in strikes]
            if leg.by == "+":
                dist = [d if (k - k0) * leg.x > 0 else math.inf for d, k in zip(dist, strikes)]
            elif leg.by == "free":
                F = c.smile(t, e).F
                dist = [d if (k / 1000 <= F if leg.put else k / 1000 >= F) else math.inf for d, k in zip(dist, strikes)]
            if not strikes or min(dist) == math.inf:
                return None
            k0 = strikes[int(np.argmin(dist))]
            # Engine's choice: "nearest" must be near, half of the wanted delta or 2.5% of the price, for `=` as well; `free` takes whatever is nearest.
            if leg.by == "d" and min(dist) >= 0.5 * min(leg.x, 1 - leg.x) or leg.by in "m+=" and min(dist) >= 0.025 * S:
                return None
            out.append((leg, k0, e))
        return out

    for t in range(T):
        S, paid = close[t], 0.0
        if ruined:
            days["excess"][t], days["equity"][t], days["cost"][t] = 0.0, before, 0.0
            continue
        if t:                                                                                       # 1, 2
            n = c.day[t] - c.day[t - 1]
            lent = min(cash + min(hedge, 0.0) * close[t - 1], 0.0)                                   # what shares sold short brought in cannot pay for anything
            cash += (cash * rate[t - 1] + lent * loan) * n / 360 + (fund + hedge) * div[t]

        def out_of(x: Structure, why: str, settle: list, t: int = t, S: float = S) -> bool:
            """Closes a structure; the positions in `settle` at what they are worth at the close, the others at the quotes."""
            nonlocal cash, paid, again
            rest = [p for p in x.legs if p not in settle]
            wait = any((p.leg.put, p.k) not in c.quotes[t].get(p.expiry, {}) for p in rest)
            for p in settle if wait else x.legs:
                if p in settle:
                    v = max((p.k / 1000 - S) * (1 if p.leg.put else -1), 0.0)
                    f = abs(p.units) * stock_half if v > 0 else 0.0                                  # the shares change hands
                    cash += p.units * v - f
                    x.pnl += p.units * v - f
                    paid += f
                else:
                    v, f = proceeds(p, t)
                    cash += v
                    x.pnl += v
                    paid += f
            if wait:
                x.legs, x.broken = rest, x.broken or bool(settle)
                return False
            trades.append({"from": x.start, "to": t, "why": why, "shares": x.shares, "premium": x.premium, "pnl": x.pnl})
            book.remove(x)
            if why in "ex":                                                                      # nobody decided that: the free place is noticed late
                again = t + late
            return True

        for x in list(book):                                                                        # 3
            gone = [p for p in x.legs if c.ends(t, p.last)]
            if gone and t + 1 < T and div[t + 1] > 0:                                                # the other legs may be exercised on the same evening
                gone += [p for p in x.legs if p not in gone and not p.leg.put and S > p.k / 1000 and value(p, t)[0] - (S - p.k / 1000) < div[t + 1]]
            if gone:
                out_of(x, "e", gone)
                continue
            if t + 1 < T and div[t + 1] > 0:
                early = [p for p in x.legs if not p.leg.put and S > p.k / 1000 and value(p, t)[0] - (S - p.k / 1000) < div[t + 1]]
                if early:
                    out_of(x, "x", early)
        for x in list(book):                                                                        # 4
            if x.broken:
                out_of(x, "x", [])
                continue
            left = min(p.last for p in x.legs) - c.day[t]
            gain = x.premium + sum(p.units * value(p, t)[0] for p in x.legs) / x.now                  # money taken in after costs, less the middle price now
            x.wishes.append("d" if s.exit and left <= s.exit else "t" if s.tp and gain >= s.tp / 100 * abs(x.middle) else "l" if s.sl and gain <= -s.sl / 100 * abs(x.middle) else "")
            why = (x.wishes[-1 - late] if len(x.wishes) > late else "") or ("w" if not true(s.stay, t) else "")
            if why:
                out_of(x, why, [])
        if called:                                                                                  # 5
            e, m = equity(t), need(t)
            if m > e:
                keep = max(0.0, 0.95 * e / m)
                for x in list(book):
                    if any((p.leg.put, p.k) not in c.quotes[t].get(p.expiry, {}) for p in x.legs):
                        continue                                                                    # Engine's choice: no structure is sold in part
                    x.now *= keep
                    for p in x.legs:
                        v, f = proceeds(p, t, 1 - keep)
                        cash += v
                        x.pnl += v
                        paid += f
                        p.units *= keep
                n = fund * (1 - keep)                                                                # Engine's choice: the hedge waits for step 7
                cash += n * S - abs(n) * stock_half
                paid += abs(n) * stock_half
                fund -= n
                wait_until = c.day[t] + 21
        opened, e = False, equity(t)                                                                # 6
        ready = c.day[t] >= wait_until and e > 0
        if ready and t >= again and s.legs and len(book) < s.ladder and (not book or c.day[t] - last_start >= (s.dte - s.exit) // s.ladder) and true(s.start, t) and true(s.stay, t):
            legs = pick(t)
            size = s.size
            if s.calm:
                size = size * min(2.0, s.calm / signals["vix"][t - lag]) if t >= lag else 0.0
            if legs and size > 0:
                n = size * e / (s.ladder * S)
                if margin == "broker":                                              # Engine's choice: cut in proportion to what the new part adds
                    new = [Held(g.ratio * n, k / 1000, g.put, c.last(x), sum(c.quotes[t][x][g.put, k]) / 2) for g, k, x in legs]
                    rest = after = hedge
                    if s.hedge >= 0:                                                # the hedge that follows needs margin as well
                        rest = -sum(p.units * value(p, t)[1] for x in book for p in x.legs)
                        after = rest - sum(g.ratio * n * value(Position(g, k, x, c.last(x), 0.0), t)[1] for g, k, x in legs)
                    old = broker_margin(held(t), fund + rest, S, True)
                    now = broker_margin([*held(t), *new], fund + after, S, True)
                    if now > e and now > old + 1e-6:
                        n *= max(0.0, 0.99 * (e - old) / (now - old))
                got, ps = 0.0, []
                for g, k, x in legs:
                    b, a = c.quotes[t][x][g.put, k]
                    u, f = g.ratio * n, abs(g.ratio * n) * (cost * (a - b) / 2 + fee / 100)
                    cash -= u * (a + b) / 2 + f
                    got -= u * (a + b) / 2 + f
                    paid += f
                    ps.append(Position(g, k, x, c.last(x), u))
                if n > 0:
                    book.append(Structure(ps, n, got / n, t, got, -sum(p.units * sum(c.quotes[t][p.expiry][p.leg.put, p.k]) / 2 for p in ps) / n, n))
                    last_start, opened = c.day[t], True
        want = s.stock * e / S
        if ready and (opened or (not book and abs(want - fund) * S > 0.01 * e)):
            if margin == "broker" and want > fund:                                                    # shares, too, only as far as the rules allow
                old, now = need(t, to_buy=True), broker_margin(held(t), want + hedge, S, True)
                if now > e and now > old:
                    want = fund + (want - fund) * max(0.0, 0.99 * (e - old) / (now - old))
            cash -= (want - fund) * S + abs(want - fund) * stock_half
            paid += abs(want - fund) * stock_half
            fund = want
        if s.hedge >= 0:                                                                            # 7
            d = sum(p.units * value(p, t)[1] for x in book for p in x.legs)
            scale = sum(x.now for x in book)
            if not book or s.hedge == 0 or abs(d + hedge) > s.hedge * scale:
                cash -= (-d - hedge) * S + abs(-d - hedge) * stock_half
                paid += abs(-d - hedge) * stock_half
                hedge = -d
        e = equity(t)                                                                               # 8
        n = c.day[t] - c.day[t - 1] if t else 0
        days["equity"][t], days["cost"][t] = e, paid / before
        days["excess"][t] = e / before - 1 - (rate[t - 1] * n / 360 if t else 0.0)
        if e <= 0:
            ruined = True
        else:
            days["delta"][t] = ((fund + hedge) + sum(p.units * value(p, t)[1] for x in book for p in x.legs)) * S / e
            days["broker"][t], days["scan"][t] = need(t) / e, scan_margin(held(t), fund + hedge, S) / e
        called = margin == "broker" and need(t) > e
        before = e
    return pd.DataFrame(days, index=c.days.index), pd.DataFrame(trades)
