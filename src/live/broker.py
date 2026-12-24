"""
broker.py -- contract K1: the one small interface the live loop uses to talk to a broker.

    quotes(stocks)        -> {stock: {'bid','ask','bid_size','ask_size','last','ts'}}   (sizes in shares, ts = UTC Timestamp)
    positions()           -> {stock: shares}              signed; short = negative; a flat stock may be missing
    cash()                -> float                        account cash in USD
    place_limit(stock, side, shares, limit, tag) -> order_id   side 'BUY' | 'SELL'; shares is a whole number > 0
    cancel(order_id)      -> bool                         True if an open order was cancelled
    open_orders()         -> [{'order_id','stock','side','shares'(still open),'limit','tag','ts'}]
    fills_since(ts)       -> [{'order_id','stock','side','shares','price','fee','ts'}]   fills strictly AFTER ts (None = all)

Anything that goes wrong at the broker raises BrokerError (a plain message, never a key). A place_limit() that got no clear
answer (time-out, lost connection) puts the order's id into the error's `order_id`: that order may be working at the broker.
The property `is_paper` says whether the account is a paper / test account. The live loop refuses a real-money
account unless the owner passes --i-understand-real-money.

Classes
    Broker        the interface (every method raises NotImplementedError)
    FakeBroker    in memory, deterministic fills against the quotes you give it. For tests and dry runs. Never touches a network.
    WebullBroker  STUB for the owner's Webull PAPER account, built on the helpers of src/webull_sanity.py. The Webull SDK
                  is imported lazily (only when the first real call is made), so importing this file never needs the SDK.
                  Unfinished on purpose: see the "NOT CONFIRMED" list in the class docstring.
"""
from __future__ import annotations

import hashlib
import math
import time
import uuid
from pathlib import Path

import pandas as pd

import src  # noqa: F401  (puts this process under the memory guard, see src/_memguard.py)

SIDES = ("BUY", "SELL")
BIG = 10 ** 9                      # "unlimited" displayed size for a fake quote that gives no size

# Webull order-detail reply (trade.order_v3.get_order_detail, called in src/webull_sanity.py --test-order). The docs pages could
# not be read, so the field names are NOT CONFIRMED: these are the candidates, first one present wins.
FILLED_QTY_KEYS = ("filled_quantity", "filled_qty", "total_filled_quantity", "executed_quantity", "cum_qty")
FILLED_PX_KEYS = ("filled_price", "avg_filled_price", "avg_price", "average_price", "filled_avg_price")
FEE_KEYS = ("fee", "fees", "commission", "total_fee")
STATUS_KEYS = ("status", "order_status")
FINAL_STATUS = ("FILLED", "CANCELLED", "CANCELED", "REJECTED", "EXPIRED", "FAILED")


class BrokerError(Exception):
    """Any failure at the broker: bad input, rejected order, connection problem, SDK missing. `order_id` is set when an order
    may have been accepted although the call failed; `http_status` is the broker's own answer code, if there was one."""

    order_id = None
    http_status = None


def utc(ts) -> pd.Timestamp:
    """Any timestamp -> tz-aware UTC Timestamp. A naive timestamp is taken as UTC."""
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def number(x):
    """Number or numeric string -> float; anything else (None, NaN, text) -> None."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def check_order_input(stock, side, shares, limit):
    """Shared sanity check for place_limit. Returns (side upper-case, shares as int, limit as float)."""
    side = str(side).upper()
    if side not in SIDES:
        raise BrokerError("side must be BUY or SELL, got %r" % (side,))
    try:
        whole = not isinstance(shares, bool) and int(shares) == shares and int(shares) >= 1
    except (TypeError, ValueError, OverflowError):
        whole = False
    if not whole:
        raise BrokerError("shares must be a whole number >= 1, got %r" % (shares,))
    lim = number(limit)
    if lim is None or lim <= 0:
        raise BrokerError("limit must be a positive price, got %r" % (limit,))
    if not stock:
        raise BrokerError("no stock given")
    return side, int(shares), lim


# ---------------------------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------------------------
class Broker:
    """Contract K1. Subclasses fill in the methods. is_paper = False marks a real-money account."""

    is_paper = True
    fills_confirmed = True      # False = fills_since() is a best guess (the loop then allows only the one-shot 'touch' executor)
    fills_missing = ()          # ids of our orders whose fills could not be read at the last fills_since() call
    fills_estimated = False     # True = the fills are only worked out from positions(), so they cannot check a late positions() reply

    def account_key(self):
        """Short text saying WHICH account this is. The live loop tags its day log with it, so the starting equity and the
        loss-limit halt of one account are never applied to another one (e.g. a fake smoke test vs the Webull paper
        account on the same day). Not secret. A subclass with a real account id adds a hash of it."""
        return "%s:%s" % (type(self).__name__.lower(), "paper" if self.is_paper else "real")

    def quotes(self, stocks):
        raise NotImplementedError

    def positions(self):
        raise NotImplementedError

    def cash(self):
        raise NotImplementedError

    def place_limit(self, stock, side, shares, limit, tag):
        raise NotImplementedError

    def cancel(self, order_id):
        raise NotImplementedError

    def open_orders(self):
        raise NotImplementedError

    def fills_since(self, ts):
        raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# FakeBroker: in memory, deterministic
# ---------------------------------------------------------------------------------------------
class FakeBroker(Broker):
    """
    A pretend account. You feed it quotes with set_quotes(quotes, ts); it fills orders against them:
      * a BUY fills at the ask if ask <= limit, a SELL fills at the bid if bid >= limit (the touch, never worse than the limit);
      * with partial_fills=True (default) an order can only take the displayed size at the touch (bid_size / ask_size);
        that size is used up by the fills of the same quote moment, so two orders cannot both take the same shares;
      * what is not filled rests as an open order and is tried again at the next set_quotes();
      * fee = fee_per_share * shares; cash moves by price * shares (+/- fee); positions may go negative (short).
    Test helpers: fail_next('quotes', 3) makes the next 3 quotes() calls raise BrokerError; `calls` lists every
    place_limit / cancel call that was made, in order.
    """

    def __init__(self, quotes=None, positions=None, cash=1_000_000.0, fee_per_share=0.0, paper=True,
                 partial_fills=True, now=None):
        self.is_paper = bool(paper)
        self.fee_per_share = float(fee_per_share)
        self.partial_fills = bool(partial_fills)
        self.now = utc(now) if now is not None else None     # the pretend clock; set_quotes(..., ts) moves it
        self._cash = float(cash)
        self._pos = {s: int(n) for s, n in (positions or {}).items()}
        self._quotes = {}
        self._avail = {}              # (stock, side) -> shares still displayed at the touch in this quote moment
        self._orders = {}             # order_id -> open order dict
        self._fills = []
        self._next_id = 1
        self._fail = {}               # method name -> number of upcoming calls that must raise
        self.calls = []
        if quotes:
            self.set_quotes(quotes, now)

    # --- test helpers
    def fail_next(self, method, times=1):
        """The next `times` calls of `method` ('quotes', 'positions', 'cash', 'place_limit', ...) raise BrokerError."""
        self._fail[method] = int(times)

    def _enter(self, method):
        if self._fail.get(method, 0) > 0:
            self._fail[method] -= 1
            raise BrokerError("injected failure in %s()" % method)

    def _now(self):
        return self.now if self.now is not None else pd.Timestamp.now(tz="UTC")

    def set_quotes(self, quotes, ts=None):
        """New market: quotes = {stock: {'bid','ask', optional 'bid_size','ask_size','last','ts'}}. Resting orders are tried."""
        if ts is not None:
            self.now = utc(ts)
        for stock, q in quotes.items():
            bid, ask = number(q.get("bid")), number(q.get("ask"))
            mid = (bid + ask) / 2 if bid is not None and ask is not None else None
            self._quotes[stock] = {
                "bid": bid, "ask": ask,
                "bid_size": q["bid_size"] if q.get("bid_size") is not None else BIG,
                "ask_size": q["ask_size"] if q.get("ask_size") is not None else BIG,
                "last": number(q.get("last")) if q.get("last") is not None else mid,
                "ts": utc(q["ts"]) if q.get("ts") is not None else self._now()}
        self._avail = {}
        for stock, q in self._quotes.items():
            self._avail[(stock, "BUY")] = int(q["ask_size"])
            self._avail[(stock, "SELL")] = int(q["bid_size"])
        for order in list(self._orders.values()):       # oldest first
            self._try_fill(order)

    # --- K1
    def quotes(self, stocks):
        self._enter("quotes")
        return {s: dict(self._quotes[s]) for s in stocks if s in self._quotes}

    def positions(self):
        self._enter("positions")
        return {s: n for s, n in self._pos.items() if n != 0}

    def cash(self):
        self._enter("cash")
        return self._cash

    def place_limit(self, stock, side, shares, limit, tag):
        self._enter("place_limit")
        side, shares, limit = check_order_input(stock, side, shares, limit)
        if stock not in self._quotes:
            raise BrokerError("no quote for %s" % stock)
        order_id = "F%d" % self._next_id
        self._next_id += 1
        order = {"order_id": order_id, "stock": stock, "side": side, "shares": shares, "limit": limit,
                 "tag": tag, "ts": self._now()}
        self._orders[order_id] = order
        self.calls.append(("place_limit", stock, side, shares, limit, tag))
        self._try_fill(order)
        return order_id

    def cancel(self, order_id):
        self._enter("cancel")
        self.calls.append(("cancel", order_id))
        return self._orders.pop(order_id, None) is not None

    def open_orders(self):
        self._enter("open_orders")
        return [dict(o) for o in self._orders.values()]

    def fills_since(self, ts):
        self._enter("fills_since")
        if ts is None:
            return [dict(f) for f in self._fills]
        cut = utc(ts)
        return [dict(f) for f in self._fills if f["ts"] > cut]

    # --- matching
    def _try_fill(self, order):
        q = self._quotes.get(order["stock"])
        if not q:
            return
        buy = order["side"] == "BUY"
        price = q["ask"] if buy else q["bid"]
        if price is None or (price > order["limit"] if buy else price < order["limit"]):
            return                                        # not marketable at this quote
        qty = order["shares"]
        if self.partial_fills:
            key = (order["stock"], order["side"])
            qty = min(qty, self._avail.get(key, 0))
            self._avail[key] = self._avail.get(key, 0) - qty
        if qty <= 0:
            return
        fee = self.fee_per_share * qty
        sign = 1 if buy else -1
        self._pos[order["stock"]] = self._pos.get(order["stock"], 0) + sign * qty
        self._cash += -sign * price * qty - fee
        self._fills.append({"order_id": order["order_id"], "stock": order["stock"], "side": order["side"],
                            "shares": qty, "price": price, "fee": fee, "ts": self._now(), "tag": order["tag"]})
        order["shares"] -= qty
        if order["shares"] <= 0:
            del self._orders[order["order_id"]]


# ---------------------------------------------------------------------------------------------
# WebullBroker: STUB for the paper account
# ---------------------------------------------------------------------------------------------
class WebullBroker(Broker):
    """
    The owner's Webull PAPER account through the official OpenAPI SDK, using the helpers of src/webull_sanity.py
    (read_env_file, load_sdk, connect, pick_account, get_json, scrub). Same rules as src/bot/webull_paper.py:
      * the .env file must say WEBULL_ACCOUNT_TYPE=paper (or WEBULL_ENV=sandbox); otherwise is_paper is False and the
        broker refuses to connect unless allow_real=True. It also refuses if Webull's own account row says live or real;
      * a positions or open-orders reply that cannot be read raises (webull_sanity.share_rows / order_rows), it never counts
        as 'flat' or 'no orders'. Option rows are not shares; several rows of one stock are added up;
      * the SDK is imported lazily on the first call that needs Webull. No SDK = BrokerError with the install hint;
      * every SDK error text goes through scrub(), so a key can never reach the screen or a log.
    For tests, pass clients=(trade, data, account_id) to skip the SDK and the connection entirely.

    Webull calls (same names as webull_paper.py / webull_sanity.py):
      data.market_data.get_snapshot(symbols, "US_STOCK")  trade.account_v2.get_account_position / get_account_balance
      trade.order_v3.place_order / cancel_order / get_order_open

    NOT CONFIRMED / UNFINISHED (a person must check these at integration, on the paper account):
      * fills_since(): NEEDS PAPER-ACCOUNT CHECK. It asks trade.order_v3.get_order_detail (the call webull_sanity.py already
        uses after its test order) for every order THIS object placed and turns each rise of the filled quantity into one
        fill (price = the reply's average fill price, else the order's limit; time = when we saw it, the reply's own fill
        time is not confirmed; fee 0 unless the reply has one). The reply's field names are guesses (FILLED_QTY_KEYS ...);
        if an order detail has none of them, it falls back to an ESTIMATE from positions() against the positions seen before
        the first order (FIFO over our orders, priced at their limits, each fill flagged 'estimated': True). If the SDK has no
        get_order_detail at all it raises NotImplementedError (the loop then logs "fills unknown"; positions are the truth).
        An order whose detail cannot be read is listed in `fills_missing` and asked again next time; the others still count.
        `fills_note` says which way it worked; `fills_confirmed` stays False until the owner has compared it with the Webull
        app and put WEBULL_FILLS_CONFIRMED=yes in .env -- until then the live loop refuses the twap / participation
        executors (they decide how much is left from these fills) and only allows the one-shot 'touch' mode.
      * open_orders(): the field names of get_order_open rows (client_order_id, quantity, limit_price) are a best guess, and
        only the first page of the reply is read (Webull's default page is 10 orders).
      * quote 'ts' is the local time of the call (the snapshot's own time field is not confirmed); bid_size / ask_size
        are assumed to be shares (webull_sanity assumes the same, and prints it).
      * the sign of `quantity` for a short position (assumed negative; negative market_value also counts as short).
      * cancel() returns False on ANY failure, including a lost connection; the loop re-reads open_orders() afterwards.
    """

    def __init__(self, env_path=None, results_dir=None, sdk_loader=None, clients=None, paper=None,
                 allow_real=False, pause_s=None, now_fn=None):
        self.env_path = Path(env_path) if env_path else None
        self.results_dir = Path(results_dir) if results_dir else None
        self._sdk_loader = sdk_loader
        self._clients = clients                 # (trade, data, account_id) once connected
        self._paper_given = paper
        self.allow_real = bool(allow_real)
        self.pause_s = pause_s                  # None = webull_sanity.PAUSE_S (rate limit); tests pass 0
        self._now_fn = now_fn                   # the clock for quote / order / fill stamps (None = the wall clock; tests give one)
        self._env = None
        self._tags = {}                         # client_order_id -> our tag
        self._placed = {}                       # client_order_id -> what we sent + what the order detail showed so far
        self._fills = []                        # fills found so far (K1 dicts)
        self._fills_mode = None                 # None (not decided) | 'detail' | 'estimate'
        self._pos_base = None                   # positions before our first order (the estimate's baseline)
        self._est_assigned = {}                 # stock -> signed shares already turned into estimated fills
        self.fills_note = "fills_since not used yet (needs paper-account check)"

    # --- settings from .env (read only, no network, no SDK)
    def _ws(self):
        from src import webull_sanity as ws     # lazy: keeps this module light
        return ws

    def env(self):
        if self._env is None:
            ws = self._ws()
            from src.config import ROOT
            self._env = ws.read_env_file(self.env_path or (ROOT / ".env"))
        return self._env

    def _secrets(self):
        e = self.env()
        return [e.get("WEBULL_APP_KEY"), e.get("WEBULL_APP_SECRET"), e.get("WEBULL_ID"), e.get("WEBULL_ACCOUNT_ID"),
                str(self._clients[2]) if self._clients else None]          # the SDK puts the account id into URLs and errors

    @property
    def is_paper(self):
        if self._paper_given is not None:
            return bool(self._paper_given)
        e = self.env()
        sandbox = e.get("WEBULL_ENV", "prod").lower() in ("sandbox", "uat", "test")
        return e.get("WEBULL_ACCOUNT_TYPE", "").lower() == "paper" or sandbox

    @property
    def fills_confirmed(self):
        """True only when the owner has checked fills_since() on the paper account and set WEBULL_FILLS_CONFIRMED=yes in .env."""
        try:
            return str(self.env().get("WEBULL_FILLS_CONFIRMED", "")).lower() in ("1", "yes", "true")
        except Exception:
            return False

    @property
    def fills_estimated(self):
        return self._fills_mode == "estimate"

    def account_key(self):
        """webull:<paper|real>:<first 8 hex of a hash of the account id>. The id is the connected account's, else
        WEBULL_ACCOUNT_ID from .env, else 'default'. Needs no network and no SDK, and only the hash leaves this method,
        so no account id text can reach a log. (If WEBULL_ACCOUNT_ID is added to .env later, the key changes once.)"""
        acct = ""
        try:
            acct = str(self._clients[2]) if self._clients else (self.env().get("WEBULL_ACCOUNT_ID") or "")
        except Exception:                                   # no .env file etc.: fall back to 'default'
            acct = ""
        try:
            kind = "paper" if self.is_paper else "real"
        except Exception:
            kind = "unknown"
        tag = hashlib.sha256(acct.encode("utf-8")).hexdigest()[:8] if acct else "default"
        return "webull:%s:%s" % (kind, tag)

    def _now(self):
        return utc(self._now_fn()) if self._now_fn else pd.Timestamp.now(tz="UTC")

    # --- connection
    def _connect(self):
        """(trade, data, account_id). Connects once (this is where a 2FA approval may be asked for)."""
        if self._clients is not None:
            return self._clients
        if not self.is_paper and not self.allow_real:
            raise BrokerError("REFUSED: .env does not say WEBULL_ACCOUNT_TYPE=paper, so this would be a real-money account")
        ws = self._ws()
        sdk, why = (self._sdk_loader or ws.load_sdk)()
        if sdk is None:
            raise BrokerError("Webull SDK not available (%s). Install: %s" % (why, ws.PIP_INSTALL))
        e = self.env()
        missing = [n for n in ("WEBULL_APP_KEY", "WEBULL_APP_SECRET") if not e.get(n)]
        if missing:
            raise BrokerError("keys missing in .env: " + ", ".join(missing))
        from src.config import RESULTS
        region = (e.get("WEBULL_REGION") or "us").lower()
        sandbox = e.get("WEBULL_ENV", "prod").lower() in ("sandbox", "uat", "test")
        try:
            trade, data = ws.connect(sdk, e["WEBULL_APP_KEY"], e["WEBULL_APP_SECRET"], region, sandbox,
                                     (self.results_dir or RESULTS) / "webull_token")
            accounts = ws.as_list(ws.get_json(trade.account_v2.get_account_list()))
        except Exception as err:
            raise BrokerError("connect failed: " + ws.scrub(err, self._secrets()))
        account_id, why = ws.pick_account(accounts, e.get("WEBULL_ACCOUNT_ID"))
        if account_id is None:
            raise BrokerError("no account chosen: %s" % why)
        row = next(a for a in accounts if isinstance(a, dict) and str(a.get("account_id")) == account_id)
        if ws.account_says_real(row) and not self.allow_real:
            raise BrokerError("REFUSED: .env says paper, but this account's own type/class says it is a LIVE / REAL account")
        self._clients = (trade, data, account_id)
        return self._clients

    def _call(self, what, fn, read=None):
        """Run one SDK call: pause for the rate limit, return its JSON (through `read`, if given), turn any error into a
        scrubbed BrokerError."""
        ws = self._ws()
        time.sleep(ws.PAUSE_S if self.pause_s is None else self.pause_s)
        try:
            reply = ws.get_json(fn())
            return read(reply) if read else reply
        except BrokerError:
            raise
        except Exception as err:
            out = BrokerError("%s failed: %s" % (what, ws.scrub(err, self._secrets())))
            out.http_status = getattr(err, "http_status", None)
            raise out

    # --- K1
    def quotes(self, stocks):
        trade, data, _ = self._connect()
        ws = self._ws()
        stocks = list(stocks)
        rows = ws.as_list(self._call("get_snapshot", lambda: data.market_data.get_snapshot(stocks, "US_STOCK")))
        snaps = {str(r.get("symbol")): r for r in rows if isinstance(r, dict)}
        now = self._now()
        out = {}
        for s in stocks:
            r = snaps.get(s)
            if r is None:
                continue                                   # no data for this symbol: the loop reports "no quote"
            out[s] = {"bid": number(r.get("bid")), "ask": number(r.get("ask")),
                      "bid_size": number(r.get("bid_size")), "ask_size": number(r.get("ask_size")),
                      "last": number(r.get("price")), "ts": now}
        return out

    def positions(self):
        trade, _, account_id = self._connect()
        ws = self._ws()
        rows, _ = self._call("get_account_position", lambda: trade.account_v2.get_account_position(account_id), ws.share_rows)
        out = {}
        for r in rows:
            qty = number(r["quantity"])
            mv = number(r.get("market_value"))
            negative = qty < 0 or (mv is not None and mv < 0)       # same short rule as webull_paper.position_usd
            out[str(r["symbol"])] = out.get(str(r["symbol"]), 0.0) + (-abs(qty) if negative else abs(qty))
        return out

    def cash(self):
        trade, _, account_id = self._connect()
        bal = self._call("get_account_balance", lambda: trade.account_v2.get_account_balance(account_id))
        value = number(bal.get("total_cash_balance")) if isinstance(bal, dict) else None
        if value is None:
            raise BrokerError("balance reply has no total_cash_balance")
        return value

    def place_limit(self, stock, side, shares, limit, tag):
        side, shares, limit = check_order_input(stock, side, shares, limit)
        trade, _, account_id = self._connect()
        if self._pos_base is None and not self._placed:
            try:                                                      # baseline for the estimated-fills fallback
                self._pos_base = self.positions()
            except BrokerError:
                self._pos_base = None
        client_id = uuid.uuid4().hex                                  # same id style as webull_sanity's test order
        price = self._ws().price_str(limit, side)                     # a half-cent touch stays marketable
        order = {"combo_type": "NORMAL", "client_order_id": client_id, "symbol": stock, "instrument_type": "EQUITY",
                 "market": "US", "order_type": "LIMIT", "limit_price": price,
                 "quantity": str(shares), "support_trading_session": "CORE", "side": side,
                 "time_in_force": "DAY", "entrust_type": "QTY"}
        self._tags[client_id] = tag                                   # before the call: Webull may take the order and its reply get lost
        self._placed[client_id] = {"stock": stock, "side": side, "shares": shares, "limit": float(price), "tag": tag,
                                   "seen": 0.0, "avg": None, "est_filled": 0.0, "cancelled": False, "final": False}
        try:
            self._call("place_order", lambda: trade.order_v3.place_order(account_id, [order]))
        except BrokerError as err:
            if self._ws().refused(err):                               # a clear no: there is no such order
                del self._tags[client_id], self._placed[client_id]
            else:
                err.order_id = client_id
            raise
        return client_id

    def cancel(self, order_id):
        trade, _, account_id = self._connect()
        try:
            self._call("cancel_order", lambda: trade.order_v3.cancel_order(account_id, order_id))
        except BrokerError:
            return False
        if order_id in self._placed:
            self._placed[order_id]["cancelled"] = True               # one last detail read, then it is final
        return True

    def open_orders(self):
        trade, _, account_id = self._connect()
        ws = self._ws()
        out = []
        for r in self._call("get_order_open", lambda: trade.order_v3.get_order_open(account_id), ws.order_rows):
            oid = str(r.get("client_order_id") or r.get("order_id") or "")
            out.append({"order_id": oid, "stock": str(r.get("symbol")), "side": str(r.get("side", "")).upper(),
                        "shares": number(r.get("quantity")), "limit": number(r.get("limit_price")),
                        "tag": self._tags.get(oid, ""), "ts": self._now()})
        return out

    # --- fills (NEEDS PAPER-ACCOUNT CHECK, see the class docstring)
    @staticmethod
    def _detail_row(raw):
        """The order object inside an order-detail reply (a dict, {'orders': [..]}, {'items': [..]} or a list), else None."""
        if isinstance(raw, dict):
            for key in ("orders", "items", "data"):
                if isinstance(raw.get(key), list) and raw[key] and isinstance(raw[key][0], dict):
                    return raw[key][0]
            return raw
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            return raw[0]
        return None

    @staticmethod
    def _first_number(row, keys):
        for k in keys:
            if row.get(k) is not None:
                v = number(row.get(k))
                if v is not None:
                    return v
        return None

    def _add_fill(self, cid, info, shares, price, fee, estimated):
        self._fills.append({"order_id": cid, "stock": info["stock"], "side": info["side"], "shares": int(shares),
                            "price": price, "fee": fee, "ts": self._now(), "tag": info["tag"],
                            "estimated": bool(estimated)})

    def _fills_from_details(self):
        """One get_order_detail per order that may still change. Returns False if the reply has no filled-quantity field.
        An order whose detail cannot be read goes into `fills_missing`; it must not hide the fills of the other orders."""
        trade, _, account_id = self._connect()
        if not callable(getattr(trade.order_v3, "get_order_detail", None)):
            raise NotImplementedError("this Webull SDK has no order_v3.get_order_detail; fills_since needs a paper-account check")
        self.fills_missing, any_read, problem = [], False, None
        for cid, info in self._placed.items():
            if info["final"]:
                continue
            try:
                row = self._detail_row(self._call("get_order_detail", lambda: trade.order_v3.get_order_detail(account_id, cid)))
                if not isinstance(row, dict) or "raw_reply" in row:
                    raise BrokerError("order detail of %s is not an object (needs paper-account check)" % cid)
            except BrokerError as err:
                self.fills_missing.append(cid)
                problem = err
                continue
            any_read = True
            qty = self._first_number(row, FILLED_QTY_KEYS)
            if qty is None and self._fills_mode == "detail":        # had the field before: only this reply is odd
                self.fills_missing.append(cid)
                continue
            if qty is None:
                self.fills_note = ("order detail has no known filled-quantity field (keys seen: %s): fills ESTIMATED from "
                                   "positions, needs paper-account check" % ", ".join(sorted(str(k) for k in row)[:20]))
                return False
            status = ""
            for k in STATUS_KEYS:
                if row.get(k) is not None:
                    status = str(row[k]).upper()
                    break
            if qty > info["seen"]:
                delta, avg = qty - info["seen"], self._first_number(row, FILLED_PX_KEYS)
                if avg is not None and info["avg"] is not None and info["seen"] > 0:      # price of just this new part
                    price = (avg * qty - info["avg"] * info["seen"]) / delta
                else:
                    price = avg if avg is not None else info["limit"]
                self._add_fill(cid, info, delta, price, self._first_number(row, FEE_KEYS) or 0.0, avg is None)
                info["seen"], info["avg"] = qty, avg if avg is not None else info["avg"]
            if status in FINAL_STATUS or qty >= info["shares"] or info["cancelled"]:
                info["final"] = True
        if problem is not None and not any_read and self._fills_mode is None:
            raise problem                                           # not one readable reply yet, so the format is unknown
        self.fills_note = "from order details (needs paper-account check)"
        return True

    def _fills_from_positions(self):
        """FALLBACK ESTIMATE: positions now minus the positions before our first order, given to our orders first-in-first-out."""
        if self._pos_base is None:
            raise BrokerError("no baseline positions, so fills cannot be estimated (needs paper-account check)")
        now = self.positions()
        for stock in sorted({i["stock"] for i in self._placed.values()}):
            total = now.get(stock, 0.0) - self._pos_base.get(stock, 0.0)          # signed shares gained since we started
            new = total - self._est_assigned.get(stock, 0.0)
            side, todo = ("BUY" if new > 0 else "SELL"), abs(new)
            for cid, info in self._placed.items():                               # oldest first
                if todo < 1:
                    break
                if info["stock"] != stock or info["side"] != side:
                    continue
                take = min(info["shares"] - info["est_filled"], todo)
                if take >= 1:
                    take = int(take)
                    self._add_fill(cid, info, take, info["limit"], 0.0, True)    # priced at the limit: never better than real
                    info["est_filled"] += take
                    todo -= take
                    self._est_assigned[stock] = self._est_assigned.get(stock, 0.0) + (take if side == "BUY" else -take)
        self.fills_note = "ESTIMATED from positions (needs paper-account check)"

    def fills_since(self, ts):
        """Fills strictly after ts for the orders this object placed (None = all). NEEDS PAPER-ACCOUNT CHECK, see the class docstring."""
        if self._fills_mode in (None, "detail"):
            ok = self._fills_from_details()
            if self._fills_mode is None and self._placed:
                self._fills_mode = "detail" if ok else "estimate"
        if self._fills_mode == "estimate":
            self._fills_from_positions()
        cut = utc(ts) if ts is not None else None
        return [dict(f) for f in self._fills if cut is None or f["ts"] > cut]
