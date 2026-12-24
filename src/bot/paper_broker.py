"""
paper_broker.py -- ENGINE v2 ADDENDUM trading bot, execution side.

`PaperBroker` turns a `target_positions()` dict into fills using the SAME `CostModel` (fees,
spread, impact, borrow) the backtest engine uses, applies the risk checks from the addendum (max
gross exposure, per-name cap, stale-data block), and keeps a running ledger on disk under
`results/bot/` using the exact same table shapes as `src.lib.ledger` (FILLS_COLUMNS /
POSITIONS_COLUMNS / ACCOUNT_COLUMNS) and the SAME `PositionBook` / `leg_fee_breakdown` building
blocks -- one accounting method for both the historical reconstruction and the live bot.

Fill prices (`rebalance(..., price_mode=)`), per the addendum's "fills at the next 1-minute bar
open (historical replay) or a quoted price (live paper)":
  "entry"  PriceStore.entry_price(sym, as_of_ts): the first 1-minute bar open at/after as_of_ts
           (daily-open fallback) -- the backtest's own fill rule. Historical replay.
  "close"  that session's unadjusted close, stamped at the close -- a replay EXIT, exactly like
           src.lib.ledger.build_ledger's exit convention.
  "quote"  the last daily close already published at as_of_ts (`src.lib.ledger.quote_as_of`),
           stamped at as_of_ts. Live paper: there is no later bar to wait for, and none may be
           invented (a run at 10:00 fills at yesterday's close, a run at 17:00 at today's).
           NEVER A PRICE PRINTED BEFORE THE SIGNAL (ROUND-5 review finding): an order that opens
           or adds to a position can carry `not_before={symbol: info_ts}`; if the last close
           printed before that moment, the order is HELD BACK (listed in `last_deferred`, the
           position left as it is) and goes out on the first run after a close at/after the signal
           prints -- otherwise the paper P&L would book the overnight reaction to the very release
           the trade is built on. Orders that reduce a position are never held back.
  "auto"   (default) "entry" when that bar exists, else "quote". This is what lets the same call
           work in a historical replay AND on a realistic end-of-day data load, where
           entry_price's forward search finds nothing and would raise ValueError (review finding
           R3: a day --mode paper actually had to trade crashed). `run_replay` pins "entry" and
           `run_paper` pins "quote", so neither can silently use the other's rule.

Persistence: results/bot/paper_ledger_fills.csv (full history, rewritten on each fill),
results/bot/paper_ledger_positions.csv / paper_ledger_account.csv (rewritten each call) -- small
files, simplicity over cleverness per HANDOFF: "owner's Python is basic". The account table keeps
ONE row per calendar date (the day's last call wins: the replay's close-of-day row replaces its
open-of-day row), so its drawdown column is a drawdown of daily equity. The replay also keeps the
end-of-day positions of every session (`record_positions`) and writes them with `save()` to
paper_ledger_positions_history.csv.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import RESULTS, TZ
from src.lib import calendar as calendar_lib
from src.lib.ledger import (
    ACCOUNT_COLUMNS, FILLS_COLUMNS, POSITIONS_COLUMNS, PositionBook, RiskLimits, as_et,
    check_risk, leg_fee_breakdown, load_corporate_actions, quote_as_of, quote_with_ts, reference_price,
    warn_if_actions_are_old,
)

BOT_DIR = RESULTS / "bot"
FILLS_CSV = BOT_DIR / "paper_ledger_fills.csv"
POSITIONS_CSV = BOT_DIR / "paper_ledger_positions.csv"
POSITIONS_HISTORY_CSV = BOT_DIR / "paper_ledger_positions_history.csv"   # replay only: every session's book
ACCOUNT_CSV = BOT_DIR / "paper_ledger_account.csv"
PRICE_MODES = ("auto", "entry", "close", "quote")


def _to_date(ts) -> pd.Timestamp:
    """The New York calendar date (naive, midnight) of any timestamp; a tz-aware input is converted
    to ET first (a UTC stamp of an evening fill must not hand back the next UTC calendar day)."""
    ts = pd.Timestamp(ts)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(TZ).tz_localize(None)
    return ts.normalize()


def _quote_price(prices, sym: str, as_of_ts) -> float:
    """
    Best available REFERENCE price for `sym` as of `as_of_ts`, for RISK-SIZING and mark-to-market
    purposes -- NOT a fill price. A thin wrapper over `src.lib.ledger.reference_price`: the last
    daily close already PUBLISHED at as_of_ts (today's close only once the session has closed),
    rolling back over a data/calendar gap, so it never needs a bar that does not exist yet
    (REVIEW FINDING r2, blocking: "--mode paper crashes on realistic end-of-day data" -- the old
    code used the forward-looking PriceStore.entry_price here).
    """
    return reference_price(prices, sym, as_of_ts)


class PaperBroker:
    """
    Stateful (in-memory + CSV-persisted) simulated broker. One instance per run of
    `src/bot/run_bot.py`; re-created each run and reloads its prior state from `out_dir` so a
    `--mode paper` run picks up where the last one left off (a real trading day's positions
    carry over to the next).

    `autosave=False` skips the per-call CSV rewrite (`save()` writes everything once) -- used by
    the day-by-day replay, which would otherwise rewrite a growing file thousands of times.
    `load_state=False` starts from an empty book and ignores any ledger already in `out_dir` --
    used by the replay, which must be reproducible and must never inherit a paper account.
    """

    def __init__(self, prices, costs, base_notional: float = 1_000_000.0,
                 start_capital: float = 10_000_000.0, out_dir: Path | None = None,
                 limits: RiskLimits = RiskLimits(), corporate_actions: pd.DataFrame | None = None,
                 autosave: bool = True, load_state: bool = True):
        self.prices = prices
        self.costs = costs
        self.base_notional = base_notional
        self.start_capital = start_capital
        self.limits = limits
        self.autosave = autosave
        self.out_dir = Path(out_dir) if out_dir is not None else BOT_DIR
        self.out_dir.mkdir(parents=True, exist_ok=True)
        # Same dividend source as src.lib.ledger.build_ledger (ENGINE_SPEC addendum: "applies the
        # SAME CostModel" -- dividends aren't part of CostModel itself, but the same accounting
        # rule applies here as there).
        self.corp_actions = corporate_actions if corporate_actions is not None else load_corporate_actions()

        self.book = PositionBook()
        self.cash = start_capital
        self.fees_cum = 0.0
        self.borrow_cum = 0.0
        self.div_cum = 0.0
        self._fills_history: list = []
        self._account_history: list = []
        self._positions_history: list = []    # end-of-session book rows (the replay's `record_positions`)
        # Running equity peaks for the drawdown column: peak over all rows, and over all rows but
        # the last (needed when the last row -- same date -- is replaced). The start capital is
        # itself a peak, or a loss on the first day would not count.
        self._peak_all = float(start_capital)
        self._peak_prev = float(start_capital)
        # Calendar date borrow/dividends have been accrued through (None = nothing accrued yet;
        # see `_accrue_calendar_costs`). Restored from the last saved account row on `_load_state`
        # so a restarted bot doesn't re-accrue (or skip) the gap across a process restart.
        self._last_accrual_date: pd.Timestamp | None = None
        self._actions_are_old = False         # said once that the dividend file ends long before the day being booked
        # Risk-check messages from the most recent `rebalance` call (for the daily report).
        self.last_violations: list = []
        # Orders the most recent `rebalance` call HELD BACK because the last close printed before the
        # signal behind them (see the module docstring, "quote"); informational, never an error.
        self.last_deferred: list = []
        if load_state:
            self._load_state()

    # ------------------------------------------------------------------ persistence
    def _fills_path(self) -> Path:
        return self.out_dir / FILLS_CSV.name

    def _account_path(self) -> Path:
        return self.out_dir / ACCOUNT_CSV.name

    def _load_state(self) -> None:
        """
        Pick up where the previous run stopped. The fills file gives the share book and the cash:
        start capital - what the shares cost - fees - borrow + dividends. Borrow and dividends have no
        fill row, so they come from the last row of the account file, with the start capital, the date
        they are booked through and the equity history (the file exists from the first run on, also
        while nothing has been traded yet).

        Shares and cash always come from the SAME fills: `rebalance` saves the fills first and the
        account second, so after a run that failed in between (the account file open in Excel) the
        last account row is older than the last fills. The borrow and dividends up to such a fill are
        booked here, on the position held until then, as the failed run had done.
        """
        acct_path = self._account_path()
        if acct_path.exists():
            prior_acct = pd.read_csv(acct_path, parse_dates=["date"])
            self._account_history = prior_acct.to_dict("records")
            if len(prior_acct):
                last = prior_acct.iloc[-1]
                # not simply the last row: an evening with an empty closing price has no equity
                start = (prior_acct["equity"] - prior_acct["net_pnl"]).dropna()
                if len(start):
                    self.start_capital = float(start.iloc[-1])
                self.borrow_cum = float(last["borrow_cost"])
                self.div_cum = float(last["dividends"])
                self._last_accrual_date = _to_date(last["date"])
                equity = prior_acct["equity"].astype(float).clip(lower=self.start_capital)
                self._peak_all = float(equity.max())
                self._peak_prev = float(equity.iloc[:-1].max()) if len(equity) > 1 else self.start_capital

        path = self._fills_path()
        if path.exists():
            prior = pd.read_csv(path).reindex(columns=FILLS_COLUMNS)
            # to_datetime(utc=True) copes with the mixed EST/EDT offsets one CSV can hold across a DST
            # change; the timestamps are put back on New York time.
            prior["ts"] = pd.to_datetime(prior["ts"], utc=True).dt.tz_convert(TZ)
            for _, f in prior.sort_values("ts", kind="stable").iterrows():
                self._accrue_calendar_costs(f["ts"])       # a no-op up to the date of the last account row
                self.book.apply(f["symbol"], int(f["shares"]), float(f["price"]))
            self._fills_history = prior.to_dict("records")

        self.fees_cum = sum((f["fee_total"] for f in self._fills_history), 0.0)
        paid_for_shares = sum((f["notional"] for f in self._fills_history), 0.0)
        self.cash = self.start_capital - paid_for_shares - self.fees_cum - self.borrow_cum + self.div_cum

    def _save_fills(self) -> None:
        pd.DataFrame(self._fills_history, columns=FILLS_COLUMNS).to_csv(self._fills_path(), index=False)

    def _save_account(self) -> None:
        pd.DataFrame(self._account_history, columns=ACCOUNT_COLUMNS).to_csv(self._account_path(), index=False)

    def _save_positions_history(self) -> None:
        pd.DataFrame(self._positions_history, columns=POSITIONS_COLUMNS).to_csv(
            self.out_dir / POSITIONS_HISTORY_CSV.name, index=False)

    def save(self) -> None:
        """Write the fills and account tables to `out_dir` now (always, even if empty), plus the
        end-of-session positions history if `record_positions` was used. Called by every
        `rebalance` when `autosave` is on; a caller that ran with autosave off calls it once at the
        end."""
        self._save_fills()
        self._save_account()
        if self._positions_history:
            self._save_positions_history()

    def current_shares(self) -> dict:
        return {sym: sh for sym, sh in self.book.shares.items() if sh != 0}

    # ------------------------------------------------------------------ borrow / dividends
    def _accrue_calendar_costs(self, as_of_ts) -> None:
        """
        Charge borrow on every short position and credit/debit dividends at their ex-date, for the
        calendar days elapsed since the last time this was called -- on the position that was ALREADY
        held through that gap (i.e. before today's own fills are applied; `rebalance` calls this
        BEFORE touching `self.book`). ENGINE_SPEC addendum: the paper broker applies the "SAME
        CostModel (fees, spread, impact, borrow)" as the backtest ledger; src.lib.ledger.build_ledger
        computes borrow once per trade from its (fixed) entry notional, which this mirrors by using
        each symbol's average COST basis (book.avg_cost * shares), not a daily mark-to-market value,
        so a price move alone never changes the borrow charge -- only time and position size do.
        A no-op the first time it's ever called (nothing has been held yet) and a no-op if called
        twice on the same calendar date (same-day open-then-close rebalance calls), since
        `days_elapsed` is 0 then.
        """
        d = _to_date(as_of_ts)
        if self._last_accrual_date is None:
            self._last_accrual_date = d
            return
        days_elapsed = (d - self._last_accrual_date).days
        if days_elapsed <= 0:
            return
        if self.current_shares() and not self._actions_are_old:
            self._actions_are_old = warn_if_actions_are_old(self.corp_actions, d)

        for sym, shares in list(self.book.shares.items()):
            if shares < 0:
                notional = abs(shares) * self.book.avg_cost(sym)
                amt = self.costs.borrow_cost(notional, days_elapsed)
                if amt:
                    self.cash -= amt
                    self.borrow_cum += amt

        if not self.corp_actions.empty:
            window = self.corp_actions.loc[
                (self.corp_actions["date"] > self._last_accrual_date) & (self.corp_actions["date"] <= d)
            ]
            for _, r in window.iterrows():
                shares = self.book.shares.get(r["ticker"], 0)
                div = r.get("dividend", 0.0)
                if shares != 0 and pd.notna(div) and div != 0.0:
                    amt = shares * float(div)   # signed: long receives, short pays
                    self.cash += amt
                    self.div_cum += amt

        self._last_accrual_date = d

    # ------------------------------------------------------------------ risk
    def _risk_check(self, as_of_ts, full_targets: dict, data_is_stale: bool,
                    planned_notionals: dict | None = None) -> list:
        """
        Prices every symbol via `_quote_price` (the last known close), NOT `PriceStore.entry_price`
        -- this is a risk-SIZING estimate for the FULL target book (including symbols whose
        position isn't changing today), not a fill, so it must never need data that doesn't exist
        yet (REVIEW FINDING r2, blocking -- see `_quote_price`'s docstring). The inequality checks
        below only compare notionals priced at the SAME quote, so using `_quote_price` instead of
        `entry_price` changes nothing about which violations fire, only whether this can crash.

        `planned_notionals` ({symbol: signed dollars}, from `strategy.plan_targets`): when given,
        the gross / per-name limits are measured on the PLAN's own exposure (shares x the price each
        trade was sized at) instead of shares x today's quote. A lone weight-2 sleeve is exactly
        4x base notional gross, so with a mark-to-market check overnight price drift alone would
        push a perfectly legitimate plan over the limit.
        """
        violations = []
        current = self.current_shares()
        quotes, no_price = {}, set()
        for sym, tgt_shares in full_targets.items():
            try:
                quotes[sym] = _quote_price(self.prices, sym, as_of_ts)
            except ValueError:
                no_price.add(sym)
                if tgt_shares != current.get(sym, 0):   # only worth a message if an order is wanted
                    violations.append(f"{sym}: no price data, order blocked")
        if data_is_stale:
            # "no new entries when data stale": reject anything that INCREASES an existing
            # position's magnitude; flattening/reducing is always allowed through.
            for sym, tgt_shares in full_targets.items():
                if sym in no_price:
                    continue
                cur_notional = current.get(sym, 0) * quotes[sym]
                new_notional = tgt_shares * quotes[sym]
                if abs(new_notional) > abs(cur_notional):
                    violations.append(f"{sym}: new entry blocked, data is stale")
        proposed_notional = {}
        for sym, tgt_shares in full_targets.items():
            if tgt_shares == 0 or sym in no_price:
                proposed_notional[sym] = 0.0
            elif planned_notionals is not None and sym in planned_notionals:
                proposed_notional[sym] = planned_notionals[sym]
            else:
                proposed_notional[sym] = tgt_shares * quotes[sym]
        violations += check_risk(proposed_notional, self.base_notional, self.limits)
        return violations

    # ------------------------------------------------------------------ execution
    def _fill_price(self, sym: str, as_of_ts, price_mode: str) -> tuple:
        """(price, fill_ts, source) for a new fill -- see the module docstring for the four modes."""
        if price_mode == "entry":
            return self.prices.entry_price(sym, as_of_ts)
        if price_mode == "close":
            d_ref = _to_date(as_of_ts)
            return float(self.prices.close(sym, d_ref)), calendar_lib.session_open_close(d_ref)[1], "close"
        if price_mode == "quote":
            return quote_as_of(self.prices, sym, as_of_ts), as_et(as_of_ts), "quote"
        if price_mode == "auto":
            try:
                return self.prices.entry_price(sym, as_of_ts)
            except (ValueError, KeyError):
                # No bar at/after as_of_ts exists (yet): a live paper order fills at the quote.
                return quote_as_of(self.prices, sym, as_of_ts), as_et(as_of_ts), "quote"
        raise ValueError(f"price_mode must be one of {PRICE_MODES}, got {price_mode!r}")

    def _held_back(self, sym: str, as_of_ts, prev_shares: int, tgt_shares: int, price_mode: str,
                   not_before: dict | None) -> str | None:
        """Why an order for `sym` must wait, or None if it may go out now. Only a "quote" order that
        OPENS or ADDS to a position can be held back (a flip through zero opens the other side, so it
        counts), and only when the caller named a `not_before` moment for that symbol and the last
        close printed before it: that close predates the signal behind the order (module docstring)."""
        if price_mode != "quote" or not not_before or sym not in not_before:
            return None
        opens = tgt_shares != 0 and (prev_shares == 0 or (tgt_shares > 0) != (prev_shares > 0)
                                     or abs(tgt_shares) > abs(prev_shares))
        if not opens:
            return None
        floor = as_et(not_before[sym])
        try:
            _px, printed = quote_with_ts(self.prices, sym, as_of_ts)
        except ValueError:
            return None                  # no price at all: `_risk_check` already says "no price data"
        if printed >= floor:
            return None
        return (f"{sym}: order held back - the last close printed {printed:%Y-%m-%d %H:%M} is older than the "
                f"signal ({floor:%Y-%m-%d %H:%M}); it goes out on the first run after a close at/after "
                f"the signal prints")

    def rebalance(self, as_of_ts, targets: dict, sleeve_tag: str = "bot", data_is_stale: bool = False,
                  allow_risk_violations: bool = False, price_mode: str = "auto",
                  planned_notionals: dict | None = None, not_before: dict | None = None) -> pd.DataFrame:
        """
        Move current holdings toward `targets` (a {symbol: target_shares} dict, as from
        `src.bot.strategy.target_positions`). `targets` is the FULL desired book: any symbol this
        broker currently holds but that is absent from `targets` is treated as a target of 0
        (flatten it) -- `target_positions` always returns every symbol it wants a nonzero position
        in, so "not mentioned" unambiguously means "should be flat". Returns the fills DataFrame
        for just this call (empty if nothing traded or everything was blocked by a risk check).

        `price_mode`: how a NEW fill is priced -- "auto" (default), "entry", "close" or "quote";
        see the module docstring.

        `not_before` ({symbol: info_ts}, "quote" mode): the moment of the signal behind an order that
        opens or adds to that symbol. If the last close printed before it, the order is held back
        (nothing is booked for that symbol, the reason goes to `self.last_deferred`); see `_held_back`.

        The returned DataFrame is the ORDER list. A target that crosses zero (long 100 -> short 50)
        comes back as TWO orders, SELL 100 + SHORT 50: a short needs a locate/borrow that a pure
        sell does not, so a broker adapter has to place them separately (review finding R4). The
        BLOTTER (`_fills_history`, paper_ledger_fills.csv) keeps what actually happened to the net
        position: ONE fill per symbol per call (so it still nets one-for-one against the backtest
        ledger's fills), with side "SELL+SHORT" / "COVER+BUY" for such a flip. The fee of the
        combined trade is computed once on the combined notional (impact is superlinear in size, so
        costing the halves separately would undercharge) and split pro rata by shares across the
        two orders.

        Risk checks run BEFORE any fill is generated (ENGINE_SPEC addendum: "no new entries when
        data stale"); a symbol whose delta is blocked is simply skipped (its current position is
        left alone; on stale data a flip to the other side only closes the old position) unless
        `allow_risk_violations=True` (used by tests that want to see what WOULD have
        happened, and by `run_bot.run_replay`, which must reproduce the backtest's own
        trades exactly -- the backtest itself never applies a risk limit, so enforcing one here
        would make a correct reproduction look like a mismatch). Whatever the check found is kept in
        `self.last_violations` for the daily report.

        Borrow and dividends are accrued for the calendar gap since the last call, on the position
        held going INTO this call (see `_accrue_calendar_costs`), before any of today's own fills.
        """
        if price_mode not in PRICE_MODES:
            raise ValueError(f"price_mode must be one of {PRICE_MODES}, got {price_mode!r}")
        self._accrue_calendar_costs(as_of_ts)
        self.last_deferred = []

        current = self.current_shares()
        # sorted: a plain set of strings iterates in a different order in every Python process (hash
        # randomization), which would reorder the fills within a call from run to run
        full_targets = {sym: targets.get(sym, 0) for sym in sorted(set(current) | set(targets))}
        only_closed = []
        if data_is_stale and not allow_risk_violations:
            # "no new entries when data stale" also for a flip: close the old side, do not open the other one
            for sym, tgt in full_targets.items():
                if tgt * current.get(sym, 0) < 0:
                    full_targets[sym] = 0
                    only_closed.append(f"data is stale: {sym} is not turned around, its old position may only be closed")

        violations = self._risk_check(as_of_ts, full_targets, data_is_stale, planned_notionals)
        self.last_violations = violations + only_closed
        if violations and not allow_risk_violations:
            blocked_syms = set()
            for v in violations:
                for sym in full_targets:
                    if v.startswith(sym + ":"):
                        blocked_syms.add(sym)
            if any("gross exposure" in v for v in violations):
                # A portfolio-wide violation: block every remaining INCREASING order too (same
                # spirit as the stale-data rule), even when a per-name cap ALSO tripped above --
                # dropping only the named symbol is not enough to bring gross back under the cap
                # (e.g. three other names at 1.5x base notional each are already 4.5x on their
                # own). This fixed a bug where a per-name violation short-circuited the
                # portfolio-wide check entirely.
                for sym, tgt in full_targets.items():
                    if sym in blocked_syms:
                        continue
                    if abs(tgt) > abs(current.get(sym, 0)):
                        blocked_syms.add(sym)
            full_targets = {sym: (tgt if sym not in blocked_syms else current.get(sym, 0))
                             for sym, tgt in full_targets.items()}

        new_fills = []     # what the blotter records: ONE net fill per symbol per call
        new_orders = []    # what a broker adapter would be sent: a flip through zero is two orders
        for sym, tgt_shares in full_targets.items():
            prev_shares = current.get(sym, 0)
            delta = tgt_shares - prev_shares
            if delta == 0:
                continue
            waiting = self._held_back(sym, as_of_ts, prev_shares, tgt_shares, price_mode, not_before)
            if waiting:
                self.last_deferred.append(waiting)
                continue
            price, fill_ts, src = self._fill_price(sym, as_of_ts, price_mode)
            notional = delta * price
            # sigma/ADV strictly before the SESSION OF THE FILL (the ledger's `d0`); for a replay
            # fill that is the call's own session, for a quote fill the as_of date.
            d_ref = _to_date(fill_ts)
            sigma_daily, adv_dollars = self.prices.sigma_adv(sym, d_ref)
            fc, fs, fi, ft = leg_fee_breakdown(self.costs, sym, abs(notional), sigma_daily, adv_dollars)

            if prev_shares != 0 and tgt_shares != 0 and (prev_shares > 0) != (tgt_shares > 0):
                # The target crosses zero. Two orders (close the old position, open the new one);
                # the blotter keeps one net fill whose side names both.
                blotter_side = "SELL+SHORT" if prev_shares > 0 else "COVER+BUY"
                parts = [(-prev_shares, "SELL" if prev_shares > 0 else "COVER", "-close"),
                         (tgt_shares, "BUY" if tgt_shares > 0 else "SHORT", "-open")]
            else:
                if prev_shares == 0:
                    blotter_side = "BUY" if delta > 0 else "SHORT"
                elif prev_shares > 0:
                    blotter_side = "BUY" if delta > 0 else "SELL"
                else:
                    blotter_side = "SHORT" if delta < 0 else "COVER"
                parts = [(delta, blotter_side, "")]

            def row(part_shares, side, suffix):
                share = abs(part_shares) / abs(delta)      # this row's slice of the combined fee
                return {
                    "fill_id": f"{sleeve_tag}-{sym}-{pd.Timestamp(fill_ts).isoformat()}{suffix}",
                    "trade_id": None, "sleeve": sleeve_tag, "ts": fill_ts, "symbol": sym, "side": side,
                    "shares": part_shares, "price": price, "notional": part_shares * price,
                    "fee_commission": fc * share, "fee_spread": fs * share, "fee_impact": fi * share,
                    "fee_total": ft * share, "liquidity_source": src, "residual_cash": float("nan"),
                }

            new_fills.append(row(delta, blotter_side, ""))
            new_orders.extend(row(ps, sd, sfx) for ps, sd, sfx in parts)
            self.book.apply(sym, delta, price)    # one call: a flip realizes the old lot, opens a new one
            self.cash -= notional
            self.cash -= ft
            self.fees_cum += ft

        if new_fills:
            self._fills_history.extend(new_fills)
            if self.autosave:
                self._save_fills()

        self._record_account_snapshot(as_of_ts)
        return pd.DataFrame(new_orders, columns=FILLS_COLUMNS)

    def _mark_price(self, sym: str, as_of_ts, avg_cost: float) -> float:
        """Price a held position is marked at: the reference close; with no price data at all for
        the symbol, its own cost basis (zero unrealized P&L) rather than a crash."""
        try:
            return _quote_price(self.prices, sym, as_of_ts)
        except ValueError:
            return avg_cost if avg_cost == avg_cost else 0.0     # (NaN-safe for a flat symbol)

    def _record_account_snapshot(self, as_of_ts) -> None:
        d = _to_date(as_of_ts)
        total_mv, long_mv, short_mv, unreal_total = 0.0, 0.0, 0.0, 0.0
        for sym, shares in self.book.shares.items():
            if shares == 0:
                continue
            avg_cost = self.book.avg_cost(sym)
            close_px = self._mark_price(sym, as_of_ts, avg_cost)
            mv = shares * close_px
            total_mv += mv
            unreal_total += shares * (close_px - avg_cost)
            if mv > 0:
                long_mv += mv
            else:
                short_mv += -mv
        # This broker's PositionBook only ever uses plain symbol keys (never (symbol, sleeve)
        # tuples -- that per-sleeve attribution split is src.lib.ledger.build_ledger's job on the
        # finished historical result, not this live/replay broker's), so summing every value here
        # is the whole portfolio's cumulative realized P&L.
        realized_total = sum(self.book.realized_cum.values())

        equity = self.cash + total_mv
        row = {
            "date": d, "cash": self.cash, "long_mv": long_mv, "short_mv": short_mv,
            "gross_exposure": long_mv + short_mv, "net_exposure": long_mv - short_mv,
            "leverage": (long_mv + short_mv) / equity if equity else float("nan"),
            "equity": equity, "realized_pnl": realized_total, "unrealized_pnl": unreal_total,
            "fees_total": self.fees_cum, "borrow_cost": self.borrow_cum, "dividends": self.div_cum,
            "net_pnl": equity - self.start_capital, "drawdown": float("nan"),
        }
        if self._account_history and _to_date(self._account_history[-1]["date"]) == d:
            # Same calendar date as the last row: this call's snapshot REPLACES it (one row/day).
            self._peak_all = max(self._peak_prev, equity)
            self._account_history[-1] = row
        else:
            self._peak_prev = self._peak_all
            self._peak_all = max(self._peak_all, equity)
            self._account_history.append(row)
        row["drawdown"] = equity / self._peak_all - 1.0
        if self.autosave:
            self._save_account()

    def _position_rows(self, as_of_ts, held_only: bool = False) -> list:
        """One dict per symbol in the book (POSITIONS_COLUMNS), marked at the reference close at
        `as_of_ts`; `held_only` drops the symbols that are flat now."""
        d = _to_date(as_of_ts)
        rows = []
        for sym in sorted(self.book.shares):
            shares = self.book.shares[sym]
            if held_only and shares == 0:
                continue
            avg_cost = self.book.avg_cost(sym)
            close_px = self._mark_price(sym, as_of_ts, avg_cost)
            rows.append({
                "date": d, "symbol": sym, "sleeve": "ALL", "shares": shares,
                "avg_cost": avg_cost if shares != 0 else float("nan"), "close_px": close_px,
                "market_value": shares * close_px,
                "unrealized_pnl": shares * (close_px - avg_cost) if shares != 0 else 0.0,
                "realized_pnl_cum": self.book.realized_cum.get(sym, 0.0),
            })
        return rows

    def positions_snapshot(self, as_of_ts) -> pd.DataFrame:
        """Current (symbol, shares, avg_cost, close_px, market_value, unrealized_pnl,
        realized_pnl_cum) -- one row per symbol with a nonzero or ever-held position."""
        df = pd.DataFrame(self._position_rows(as_of_ts), columns=POSITIONS_COLUMNS)
        df.to_csv(self._fills_path().parent / POSITIONS_CSV.name, index=False)
        return df

    def record_positions(self, as_of_ts) -> pd.DataFrame:
        """Remember the book as of `as_of_ts` (only the symbols still held) for the replay's
        positions history, and return those rows. One snapshot per calendar date: calling again for
        the same date replaces it. Written to disk by `save()`; nothing is written here."""
        rows = self._position_rows(as_of_ts, held_only=True)
        d = _to_date(as_of_ts)
        self._positions_history = [r for r in self._positions_history if r["date"] != d] + rows
        return pd.DataFrame(rows, columns=POSITIONS_COLUMNS)
