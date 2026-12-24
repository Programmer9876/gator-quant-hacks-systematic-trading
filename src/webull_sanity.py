"""
webull_sanity.py -- a small SANITY CHECK of the owner's Webull account, built on Webull's OFFICIAL OpenAPI
Python SDK. It answers: "do my keys work, what is in the account, and could a $100k / $500k / $1M order in each
of MGM, WYNN, RRR, BYD be filled at the touch, and are our cost-model spreads realistic?"

It has NO strategy signals and places NO trades from the backtest (decision D37: the live/paper bot stays locked
until the owner is ready). The only order it can ever place is the optional --test-order below.

HOW TO RUN (from the project folder)
    1. Install the official SDK (once). It pins OLDER protobuf / grpcio / cryptography, so a separate venv is safest:
           python -m venv .venv
           .venv\\Scripts\\python -m pip install --upgrade webull-openapi-python-sdk
       (a plain `python -m pip install --upgrade webull-openapi-python-sdk` also works but may downgrade protobuf.)
    2. Put your keys in the gitignored `.env` file in the project folder (see "WHAT GOES IN .env" below).
    3. Read-only check (the default; never places an order; writes results/webull_sanity.md; add --sandbox to use
       Webull's TEST environment instead of your real account):
           .venv\\Scripts\\python -m src.webull_sanity
    4. Optional order-entry proof (ONE 1-share MGM limit buy far below the market, cancelled at once):
           .venv\\Scripts\\python -m src.webull_sanity --test-order --sandbox
       On a REAL-money account it refuses unless you also add --i-understand-real-money (also if .env says paper but
       Webull's own account row says LIVE or REAL).

WHAT GOES IN .env  (no quotes, no spaces around "=")
    WEBULL_APP_KEY=...         required. Created on the Webull website after Webull approves your OpenAPI access.
    WEBULL_APP_SECRET=...      required. Created together with the App Key.
    WEBULL_REGION=us           optional (default us).
    WEBULL_ENV=prod            optional. prod = your real account (default). sandbox = Webull's TEST environment.
    WEBULL_ACCOUNT_ID=...      optional. Only needed for --test-order if you have more than one account.
    WEBULL_ID is NOT used by the SDK. If that value is your App Key, copy it to WEBULL_APP_KEY. If it is an account
    id you do not need it: the script asks Webull for your accounts itself.
    Secrets are never printed (any key or full account id that appears in a reply or an error message is replaced by ***).

SECOND LOGIN STEP (2FA): if your Webull account has 2FA on, the SDK asks you to approve the login in the Webull
mobile app the first time. The script waits up to 2 minutes. The token is saved in results/webull_token/ (gitignored).

OFFICIAL DOCS AND SOURCES USED (all read 2026-10-03)
    SDK on PyPI (package webull-openapi-python-sdk, version 3.0.2, Python 3.8-3.14):
        https://pypi.org/project/webull-openapi-python-sdk/
    SDK source and samples (samples/account, samples/data, samples/trade/trade_client_v3.py):
        https://github.com/webull-inc/webull-openapi-python-sdk
    Docs home, install line, ApiClient / TradeClient sample, sandbox host api.sandbox.webull.com:
        https://developer.webull.com/apis/docs/sdk/
        https://developer.webull.com/apis/docs/getting-started
    Authentication (App Key, signature, 2FA token): https://developer.webull.com/apis/docs/authentication/overview
    Trading API (account list, balance, positions, place / cancel order):
        https://developer.webull.com/apis/docs/trade-api/getting-started
        https://developer.webull.com/apis/docs/trade-api/account
    Market data API (snapshot, quotes with depth; needs a market data subscription for US stocks):
        https://developer.webull.com/apis/docs/market-data-api/getting-started
    Rate limits: https://developer.webull.com/apis/docs/rate-limits
    Response field names (account list, balance, positions, snapshot, quotes bids/asks) were taken from Webull's
    own agent-skills repo, because the endpoint reference pages are rendered by JavaScript and could not be read:
        https://github.com/webull-inc/webull-openapi-skills   (webull_skill/formatters.py)

SDK FUNCTIONS USED (every one exists in SDK 3.0.2)
    ApiClient(app_key, app_secret, region_id, token_check_duration_seconds=, token_check_interval_seconds=),
    ApiClient.add_endpoint, .set_token_dir, .set_stream_logger;  TradeClient(api_client);  DataClient(api_client);
    TradeClient.account_v2.get_account_list / get_account_balance / get_account_position;
    DataClient.market_data.get_snapshot / get_quotes(symbol, category, depth=);
    DataClient.instrument.list_instruments;
    TradeClient.order_v3.place_order / cancel_order / get_order_detail   (--test-order only).

NOT CONFIRMED IN THE DOCS (so the script says so instead of guessing)
    * Whether Webull exposes shortable / borrow / locate data. Nothing in the SDK or docs does; the instrument
      answer is searched for such fields and the field names are listed. Order side SHORT exists, but there is no
      pre-check endpoint.
    * Whether bid_size / ask_size are shares or round lots (assumed shares, printed in the report).
    * Whether Webull's depth is consolidated across venues or one venue's book (our liquidity study showed that one
      venue's book understates the liquidity, so the depth numbers are a lower bound).
    * Whether the account list marks paper accounts. "Test account" therefore means Webull's sandbox environment.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import src  # noqa: F401  (puts this process under the memory guard, see src/_memguard.py)
from src.config import ROOT, RESULTS

# ----------------------------------------------------------------------------------------------- settings
SYMBOLS = ["MGM", "WYNN", "RRR", "BYD"]
SHORT_CHECK = ["RRR", "BYD"]                          # the hedge names, checked for shortability
MODEL_HALF_SPREAD_BPS = {"MGM": 1.26, "WYNN": 1.59}   # our cost model; every other name uses the default
DEFAULT_HALF_SPREAD_BPS = 3.0
ORDER_SIZES_USD = [100_000, 500_000, 1_000_000]       # per name ($1M per side base = $500k in each of 2 names)
BANDS_BPS = [10, 25]                                  # depth bands, bps of mid (same definition as the liquidity study)
DEPTH_LEVELS = 50                                     # US stocks allow up to 50 levels (SDK doc string of get_quotes)

SANDBOX_HOST = "api.sandbox.webull.com"               # Webull's TEST environment (docs: getting-started)
TOKEN_WAIT_S = 120                                    # how long to wait for a 2FA approval in the app
PAUSE_S = 0.5                                         # small pause between account calls (balance/positions: 2 per 2 s)
CANCEL_RETRY_S = 2                                    # wait before the one cancel retry

ROW_KEYS = ("positions", "holdings", "items", "result", "data")     # where Webull (or its own formatter) puts the rows of a reply
SHARE_TYPES = ("EQUITY", "STOCK", "ETF")              # instrument_type of a row whose quantity is shares
CONTRACT_TYPES = ("OPTION", "CALL_OPTION", "PUT_OPTION", "WARRANT", "RIGHT", "UNIT", "FUTURES", "CRYPTO", "EVENT")

TEST_SYMBOL, TEST_QTY, TEST_SIDE = "MGM", 1, "BUY"    # the ONLY order this script can place
TEST_PRICE_FRACTION = 0.5                             # limit = 50% of the bid, so it cannot fill in a few seconds

PIP_INSTALL = "python -m pip install --upgrade webull-openapi-python-sdk"


# ----------------------------------------------------------------------------------------------- small helpers
def read_env_file(path) -> dict:
    """Read NAME=VALUE lines from a .env file. Missing file = empty dict. Comments (#) are skipped."""
    path = Path(path)
    values = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def scrub(text, secrets) -> str:
    """Replace every secret value in `text` by ***, so a key can never reach the screen or a file."""
    text = str(text)
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***")
    return text


def to_float(x):
    """Number or numeric string -> float; anything else -> None."""
    try:
        value = float(x)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def usd(x) -> str:
    """$ amount in a short form: $850, $212k, $1.23M."""
    if x is None:
        return "n/a"
    if x >= 1_000_000:
        return "$%.2fM" % (x / 1e6)
    if x >= 10_000:
        return "$%.0fk" % (x / 1e3)
    if x >= 1_000:
        return "$%.1fk" % (x / 1e3)
    return "$%.0f" % x


def price_text(x) -> str:
    """A share price with 2 decimals (4 below $1)."""
    if not x:
        return "n/a"
    return "%.2f" % x if x >= 1 else "%.4f" % x


def price_str(x, side=None):
    """Limit price text: 2 decimals (4 below $1). A BUY rounds UP and a SELL rounds DOWN, so a sub-penny touch
    can never leave the limit on the wrong side of the quote (it stays marketable)."""
    decimals = 2 if x >= 1 else 4
    scaled = round(x * 10 ** decimals, 6)                  # round() first: 50.02 * 100 = 5002.000000000001
    if side == "BUY":
        scaled = math.ceil(scaled)
    elif side == "SELL":
        scaled = math.floor(scaled)
    return "%.*f" % (decimals, scaled / 10 ** decimals)


def shares(x) -> str:
    return "n/a" if x is None else "{:,.0f}".format(x)


def mask(account_id) -> str:
    """Show only the last 4 characters of an account id."""
    text = str(account_id)
    return "..." + text[-4:] if len(text) > 4 else text


def as_list(data) -> list:
    """The SDK gives a list for most calls; if it is a dict wrapping a list, unwrap it."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("positions", "accounts", "instruments", "items", "result", "data"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data] if data else []
    return []


def strict_rows(data, what, keys=ROW_KEYS) -> list:
    """The rows of a reply that orders depend on: a list of dicts, or a dict with such a list under one of `keys`. Anything
    else raises, because an unreadable reply must never look like 'no positions' or 'no open orders'."""
    rows = data
    if isinstance(data, dict):
        rows = next((data[k] for k in keys if isinstance(data.get(k), list)), None)
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        seen = "keys: " + ", ".join(sorted(str(k) for k in data)[:20]) if isinstance(data, dict) else type(data).__name__
        raise RuntimeError("the %s reply cannot be read (%s)" % (what, seen))
    return rows


def instrument_type(row) -> str:
    """Webull's instrument_type in capitals; a row without one is an ordinary stock row."""
    return str(row.get("instrument_type") or "EQUITY").upper()


def share_rows(data, stocks=SYMBOLS):
    """A positions reply -> (rows whose quantity is shares, all other rows). An option row carries the symbol of its stock,
    so its contracts must not count as shares. Raises if a row has no symbol, if a share row has no numeric quantity, or if
    a row of one of `stocks` has an unknown type or mixes shares and options (a covered call)."""
    found, other = [], []
    for row in strict_rows(data, "positions"):
        symbol, kind = row.get("symbol"), instrument_type(row)
        if not symbol:
            raise RuntimeError("a position row has no symbol (keys: %s)" % ", ".join(sorted(str(k) for k in row)[:20]))
        if kind in SHARE_TYPES:
            if to_float(row.get("quantity")) is None:
                raise RuntimeError("the position of %s has no numeric quantity" % symbol)
            found.append(row)
            continue
        mixed = "STOCK" in str(row.get("option_strategy")).upper() or any(
            isinstance(leg, dict) and str(leg.get("instrument_type")).upper() in SHARE_TYPES for leg in row.get("legs") or [])
        if str(symbol) in stocks and (mixed or kind not in CONTRACT_TYPES):
            raise RuntimeError("cannot tell how many shares the %s position of %s holds" % (kind, symbol))
        other.append(row)
    return found, other


def order_rows(data) -> list:
    """An open-orders reply -> one row per open order in shares (option, futures and crypto orders are left out). Webull's
    published format nests them, {'client_order_id': .., 'orders': [{'symbol': ..}]}: an inner order then gets the outer id,
    which a cancel needs. An order without a symbol raises."""
    rows = []
    for row in strict_rows(data, "open orders", ("orders",) + ROW_KEYS):
        for order in row.get("orders") or [row]:
            if not isinstance(order, dict) or not order.get("symbol"):
                raise RuntimeError("an open order has no symbol (keys: %s)" % ", ".join(sorted(str(k) for k in row)[:20]))
            if instrument_type(order) not in CONTRACT_TYPES:
                rows.append({**order, "client_order_id": order.get("client_order_id") or row.get("client_order_id")})
    return rows


# ----------------------------------------------------------------------------------------------- spread / depth maths
def half_spread_bps(bid, ask):
    """Quoted half-spread in bps of mid: (ask - bid) / 2 / mid * 10000.  None if the quote is not two-sided or is crossed."""
    if bid is None or ask is None or bid <= 0 or ask <= 0 or ask < bid:
        return None
    mid = (bid + ask) / 2
    return (ask - bid) / 2 / mid * 10_000


def clean_levels(raw, side):
    """[{'price':..,'size':..}, ...] -> [(price, size)] best first (bids high to low, asks low to high), junk dropped."""
    levels = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        price, size = to_float(item.get("price")), to_float(item.get("size"))
        if price and size and price > 0 and size > 0:
            levels.append((price, size))
    return sorted(levels, reverse=(side == "bid"))


def depth_usd_within(levels, mid, band_bps, side):
    """$ displayed on one side within band_bps of mid: asks at most band above mid, bids at most band below mid."""
    total = 0.0
    for price, size in levels:
        away = (price - mid) / mid * 10_000 if side == "ask" else (mid - price) / mid * 10_000   # distance from mid, bps
        if away <= band_bps + 1e-9:                                                              # tiny slack for float noise
            total += price * size
    return total


def walk_book(levels, order_usd, mid, side):
    """Fill order_usd by walking the levels best first.  side 'buy' eats asks, 'sell' eats bids.
    Returns the average cost in bps of mid, or None if the displayed book is too small for the order."""
    need, spent, bought = order_usd, 0.0, 0.0
    for price, size in levels:
        take = min(price * size, need)          # $ taken from this level
        spent += take
        bought += take / price                  # shares got
        need -= take
        if need <= 1e-6:
            break
    if need > 1e-6 or bought == 0:
        return None
    avg_price = spent / bought
    cost = (avg_price - mid) / mid if side == "buy" else (mid - avg_price) / mid
    return cost * 10_000


def fill_check(levels, order_usd, mid, side):
    """{'touch': best level alone covers the order, 'walk_bps': average cost walking the book or None, 'shown': $ displayed}"""
    shown = sum(price * size for price, size in levels)
    touch = bool(levels) and levels[0][0] * levels[0][1] >= order_usd
    return {"touch": touch, "walk_bps": walk_book(levels, order_usd, mid, side), "shown": shown}


def verdict_text(check) -> str:
    if check["touch"]:
        return "YES at touch"
    if check["walk_bps"] is not None:
        return "walks the book, avg %.1f bp from mid" % check["walk_bps"]
    return "NO (only %s shown)" % usd(check["shown"])


def model_half_spread(symbol) -> float:
    return MODEL_HALF_SPREAD_BPS.get(symbol, DEFAULT_HALF_SPREAD_BPS)


def model_verdict(symbol, live_bps) -> str:
    model = model_half_spread(symbol)
    if live_bps is None:
        return "no valid two-sided quote right now"
    if live_bps <= model:
        return "live is inside the model (model is not too optimistic right now)"
    return "live is %.1fx WIDER than the model (model too optimistic at this moment)" % (live_bps / model)


# ----------------------------------------------------------------------------------------------- the SDK (imported lazily)
def load_sdk():
    """Import the official Webull SDK. Returns (sdk, None) or (None, why_not).  Nothing is imported at module load."""
    try:
        import webull
        from webull.core.client import ApiClient
        from webull.core.exception.exceptions import ClientException, ServerException
        from webull.data.data_client import DataClient
        from webull.trade.trade_client import TradeClient
    except ImportError as err:
        return None, str(err)
    return SimpleNamespace(ApiClient=ApiClient, ClientException=ClientException, ServerException=ServerException,
                           DataClient=DataClient, TradeClient=TradeClient,
                           version=getattr(webull, "__version__", "?")), None


def sdk_missing_text(why) -> str:
    return "\n".join([
        "WEBULL SDK NOT AVAILABLE -- nothing was called.  (import said: %s)" % why,
        "",
        "Install Webull's official OpenAPI SDK (PyPI package 'webull-openapi-python-sdk'):",
        "    " + PIP_INSTALL,
        "",
        "It pins older protobuf / grpcio / cryptography versions. To leave your normal Python alone, use a venv:",
        "    python -m venv .venv",
        "    .venv\\Scripts\\python -m pip install --upgrade webull-openapi-python-sdk",
        "    .venv\\Scripts\\python -m src.webull_sanity",
        "Then run this script again.",
    ])


def missing_keys_text(missing, env_path, env) -> str:
    lines = [
        "WEBULL KEYS MISSING (%s) -- nothing was called." % ", ".join(missing),
        "",
        "Add these lines to the gitignored file %s  (no quotes, no spaces around '='):" % env_path,
        "    WEBULL_APP_KEY=<your App Key>",
        "    WEBULL_APP_SECRET=<your App Secret>",
        "Optional lines:",
        "    WEBULL_REGION=us            (default us)",
        "    WEBULL_ENV=prod             (prod = your real account, the default; sandbox = Webull's TEST environment)",
        "    WEBULL_ACCOUNT_ID=<id>      (only to pick one account for --test-order)",
        "",
        "Where they come from: apply for OpenAPI access in your Webull account (https://www.webull.com/center#openApiManagement);",
        "Webull says approval takes about 1-2 business days, then you generate the App Key and App Secret there.",
        "Docs: https://developer.webull.com/apis/docs/getting-started",
    ]
    if env.get("WEBULL_ID"):
        lines += ["", "Your .env has WEBULL_ID (value not shown). The SDK has no 'Webull ID' setting: if that value is your",
                  "App Key, copy it to WEBULL_APP_KEY; if it is an account id you do not need it at all."]
    return "\n".join(lines)


def explain_error(sdk, err) -> str:
    """One plain-English hint for the errors a first-time user is likely to meet."""
    text = str(err)
    code = str(getattr(err, "error_code", "") or "")
    status = getattr(err, "http_status", None)
    if code == "NO_AVAILABLE_DEVICE":
        return "Webull has no registered device for the 2FA check: log in to the Webull mobile app once, then re-run."
    if isinstance(err, sdk.ClientException) and ("ERROR_INIT_TOKEN" in text or "ERROR_CHECK_TOKEN" in text):
        return "The 2FA approval did not arrive in time: re-run and approve the login in the Webull mobile app."
    if status == 401:
        return "Keys rejected: check WEBULL_APP_KEY / WEBULL_APP_SECRET, WEBULL_REGION, and that WEBULL_ENV matches where the keys were made."
    if status == 403:
        return "No permission: market data for US stocks needs an OpenAPI market data subscription (see the Market Data getting-started doc)."
    if status == 429:
        return "Rate limit hit: wait a minute and re-run."
    return ""


def refused(err) -> bool:
    """True if Webull answered an order with a clear no (HTTP 4xx), so no such order exists. A time-out, a lost connection or
    a 5xx is not a no: Webull may have taken the order."""
    status = getattr(err, "http_status", None)
    return isinstance(status, int) and 400 <= status < 500 and status != 408


# ----------------------------------------------------------------------------------------------- report
class Report:
    """Collects the lines, prints them as they come, and writes them to a markdown file at the end."""

    def __init__(self, secrets, quiet=False):
        self.lines = []
        self.secrets = secrets
        self.quiet = quiet

    def add(self, text=""):
        text = scrub(text, self.secrets)
        self.lines.append(text)
        if not self.quiet:
            print(text)

    def table(self, header, rows):
        self.add("| " + " | ".join(header) + " |")
        self.add("|" + "|".join("---" for _ in header) + "|")
        for row in rows:
            self.add("| " + " | ".join(str(cell) for cell in row) + " |")
        self.add()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def now_text() -> str:
    return dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def market_status_text() -> str:
    """Is the US stock market probably open right now? (weekends and 09:30-16:00 New York time; holidays are not checked)"""
    try:
        from zoneinfo import ZoneInfo
        ny = dt.datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        return "US market hours could not be checked on this machine."
    open_now = ny.weekday() < 5 and dt.time(9, 30) <= ny.time() < dt.time(16, 0)
    stamp = ny.strftime("%a %H:%M New York time")
    if open_now:
        return "It is %s: the regular session looks OPEN (holidays not checked)." % stamp
    return "It is %s: the regular session looks CLOSED, so quotes may be stale or wide (holidays not checked)." % stamp


# ----------------------------------------------------------------------------------------------- connect
def connect(sdk, app_key, app_secret, region, sandbox, token_dir):
    """Build the ApiClient, then the trade and data clients (this is where the 2FA token is created)."""
    api = sdk.ApiClient(app_key, app_secret, region,
                        token_check_duration_seconds=TOKEN_WAIT_S, token_check_interval_seconds=5)
    api.set_token_dir(str(token_dir))                              # token file goes to a gitignored folder
    api.set_stream_logger(log_level=logging.CRITICAL, stream=sys.stderr)   # keeps the SDK quiet and stops its log files
    if sandbox:
        api.add_endpoint(region, SANDBOX_HOST)                     # Webull's test environment
    trade = sdk.TradeClient(api)
    data = sdk.DataClient(api)
    return trade, data


def get_json(response):
    """SDK calls return a requests.Response. Give back its JSON, or fail loudly if it was not HTTP 200."""
    if response.status_code != 200:
        err = RuntimeError("HTTP %s from Webull: %s" % (response.status_code, str(response.text)[:200]))
        err.http_status = response.status_code
        raise err
    try:
        return response.json()
    except ValueError:                                             # 200 but no JSON body
        return {"raw_reply": str(response.text)[:200]}


def pick_account(accounts, wanted_id):
    """The account for --test-order: WEBULL_ACCOUNT_ID if given, else the only account. Returns (account_id, why_not)."""
    ids = [str(a.get("account_id")) for a in accounts if isinstance(a, dict) and a.get("account_id")]
    if wanted_id:
        if str(wanted_id) in ids:
            return str(wanted_id), None
        return None, "WEBULL_ACCOUNT_ID is not one of your accounts (%s)." % ", ".join(mask(i) for i in ids)
    if len(ids) == 1:
        return ids[0], None
    if not ids:
        return None, "Webull returned no accounts."
    return None, "You have several accounts (%s): put WEBULL_ACCOUNT_ID=<id> in .env." % ", ".join(mask(i) for i in ids)


def account_says_real(row):
    """True when the chosen account's own fields say it is a LIVE / REAL account (best effort, second line of defence
    behind the .env declaration; Webull's exact wording for a paper account is not documented)."""
    text = " ".join(str(row.get(k, "")) for k in ("account_type", "account_class", "account_label")).upper()
    return any(word in text.replace("_", " ").split() for word in ("LIVE", "REAL"))


def hide_account_ids(accounts, report):
    """From here on no full account id can be printed: replies and error texts of Webull may contain it."""
    ids = [str(a["account_id"]) for a in accounts if isinstance(a, dict) and a.get("account_id")]
    report.secrets = [*getattr(report, "secrets", ()), *ids]


# ----------------------------------------------------------------------------------------------- read-only parts
def show_accounts(trade, report):
    """(a)+(b): list accounts, then cash / buying power / positions of each."""
    accounts = as_list(get_json(trade.account_v2.get_account_list()))
    hide_account_ids(accounts, report)
    report.add("## 1. Auth and accounts")
    report.add("Connected and authenticated: Webull answered the account-list call with HTTP 200 (%d account(s))." % len(accounts))
    report.add()
    report.table(["account", "type", "class", "label"],
                 [[mask(a.get("account_id")), a.get("account_type", "n/a"), a.get("account_class", "n/a"),
                   a.get("account_label", "n/a")] for a in accounts])
    report.add("## 2. Cash, buying power and positions")
    for acct in accounts:
        account_id = str(acct.get("account_id"))
        report.add("**Account %s**" % mask(account_id))
        time.sleep(PAUSE_S)
        try:
            bal = get_json(trade.account_v2.get_account_balance(account_id))
            rows = []
            for label, key in (("net liquidation", "total_net_liquidation_value"), ("cash balance", "total_cash_balance"),
                               ("market value", "total_market_value"), ("unrealized P&L", "total_unrealized_profit_loss")):
                if bal.get(key) is not None:
                    rows.append([label, bal[key], bal.get("total_asset_currency", "")])
            for ccy in bal.get("account_currency_assets") or []:
                rows.append(["buying power", ccy.get("buying_power", "n/a"), ccy.get("currency", "")])
                rows.append(["settled cash", ccy.get("settled_cash", "n/a"), ccy.get("currency", "")])
            report.table(["item", "value", "currency"], rows or [["(no balance fields returned)", "", ""]])
        except Exception as err:                                   # one failing call must not hide the rest
            report.add("Balance call failed: %s" % err)
        time.sleep(PAUSE_S)
        try:
            positions = as_list(get_json(trade.account_v2.get_account_position(account_id)))
            if positions:
                report.table(["symbol", "quantity", "cost price", "last price", "unrealized P&L"],
                             [[p.get("symbol", "n/a"), p.get("quantity", "n/a"), p.get("cost_price", "n/a"),
                               p.get("last_price", "n/a"), p.get("unrealized_profit_loss", "n/a")] for p in positions])
            else:
                report.add("No open positions.")
                report.add()
        except Exception as err:
            report.add("Positions call failed: %s" % err)
    return accounts


def fetch_quotes(data, symbols):
    """Snapshot for all names, then the depth book for each. Returns {symbol: dict} (never raises for one bad name)."""
    out = {s: {"bids": [], "asks": [], "error": None, "note": ""} for s in symbols}
    snaps = {}
    try:
        for snap in as_list(get_json(data.market_data.get_snapshot(symbols, "US_STOCK"))):
            snaps[str(snap.get("symbol"))] = snap
    except Exception as err:
        for s in symbols:
            out[s]["error"] = "snapshot failed: %s" % err
    for s in symbols:
        q = out[s]
        snap = snaps.get(s, {})
        q.update(bid=to_float(snap.get("bid")), ask=to_float(snap.get("ask")),
                 bid_size=to_float(snap.get("bid_size")), ask_size=to_float(snap.get("ask_size")),
                 last=to_float(snap.get("price")))
        book, first_error = None, None
        for depth in (DEPTH_LEVELS, 1):                            # ask for deep depth; fall back to top of book
            try:
                book = get_json(data.market_data.get_quotes(s, "US_STOCK", depth=depth))
                if first_error:
                    q["note"] = "deep depth was refused (%s); using the top level only" % first_error
                break
            except Exception as err:
                first_error = first_error or str(err)
                q["note"] = "depth call failed (%s)" % first_error
        if isinstance(book, dict):
            q["bids"] = clean_levels(book.get("bids"), "bid")
            q["asks"] = clean_levels(book.get("asks"), "ask")
            q["quote_time"] = book.get("quote_time")
            if q["bids"] and q["asks"]:                            # the book's top level is the best bid / ask
                q["bid"], q["bid_size"] = q["bids"][0]
                q["ask"], q["ask_size"] = q["asks"][0]
        if not q["bids"] and q["bid"] and q["bid_size"]:           # no depth at all: use the snapshot's top of book
            q["bids"] = [(q["bid"], q["bid_size"])]
        if not q["asks"] and q["ask"] and q["ask_size"]:
            q["asks"] = [(q["ask"], q["ask_size"])]
        time.sleep(PAUSE_S)
    return out


def show_quotes(quotes, report):
    """(c)(d)(e): the quote table, the comparison with our cost model, and the fillability table."""
    rows, model_rows, fill_rows, notes = [], [], [], []
    for s in SYMBOLS:
        q = quotes[s]
        bid, ask = q.get("bid"), q.get("ask")
        hs = half_spread_bps(bid, ask)
        bid_usd = bid * q["bid_size"] if bid and q.get("bid_size") else None
        ask_usd = ask * q["ask_size"] if ask and q.get("ask_size") else None
        mid = (bid + ask) / 2 if hs is not None else None
        deep = len(q["bids"]) > 1 or len(q["asks"]) > 1
        depth_cells = []
        for band in BANDS_BPS:
            if mid is not None and deep:
                depth_cells.append("%s / %s" % (usd(depth_usd_within(q["bids"], mid, band, "bid")),
                                                usd(depth_usd_within(q["asks"], mid, band, "ask"))))
            else:
                depth_cells.append("n/a")
        rows.append([s, price_text(bid), price_text(ask), "n/a" if hs is None else "%.2f" % hs,
                     shares(q.get("bid_size")), usd(bid_usd), shares(q.get("ask_size")), usd(ask_usd)] + depth_cells)
        model_rows.append([s, "n/a" if hs is None else "%.2f" % hs, model_half_spread(s), model_verdict(s, hs)])
        if mid is not None:
            for side, book in (("buy (hits the ask)", q["asks"]), ("sell (hits the bid)", q["bids"])):
                checks = [fill_check(book, size, mid, "buy" if side.startswith("buy") else "sell") for size in ORDER_SIZES_USD]
                fill_rows.append([s, side] + [verdict_text(c) for c in checks])
        else:
            fill_rows.append([s, "both", "no valid quote"] + [""] * (len(ORDER_SIZES_USD) - 1))
        if q["error"] or q["note"]:
            notes.append("%s: %s %s" % (s, q["error"] or "", q["note"]))
        elif not deep:
            notes.append("%s: only the top level came back, so depth and walk-the-book are unavailable "
                         "(Level 2 depth may need a subscription)." % s)
        if q.get("quote_time"):
            notes.append("%s: quote_time reported by Webull = %s" % (s, q["quote_time"]))
    report.add("## 3. Quotes and displayed liquidity")
    report.add(market_status_text())
    report.add()
    report.table(["name", "bid", "ask", "half-spread bp", "bid sh", "bid $", "ask sh", "ask $",
                  "depth <=%d bp (bid / ask)" % BANDS_BPS[0], "depth <=%d bp (bid / ask)" % BANDS_BPS[1]], rows)
    report.add("Half-spread = (ask - bid) / 2 / mid. Depth = $ displayed on that side within the band of mid "
               "(same definition as results/liquidity_study.md).")
    report.add()
    report.add("## 4. Versus our cost model")
    report.table(["name", "live half-spread bp", "model half-spread bp", "verdict"], model_rows)
    report.add("Spreads depend strongly on the time of day (our liquidity study found them far wider in the first "
               "minute than near the close), so compare at the time you would really trade.")
    report.add()
    report.add("## 5. Would a $100k / $500k / $1M order per name fill at the touch?")
    report.add("Per name. A $1M-per-side base is $500k in each of the two names on a side. 'YES at touch' = the best level alone "
               "covers the order; 'walks the book' = it needs deeper levels (average cost shown, compare with the model's "
               "half-spread above); 'NO' = the displayed book is smaller than the order.")
    report.add()
    report.table(["name", "side"] + [usd(size) for size in ORDER_SIZES_USD], fill_rows)
    for note in notes:
        report.add("- " + note.strip())
    if notes:
        report.add()


def show_shortable(data, report):
    """(f): look for shortable / borrow information. The docs do not promise any, so we search and say what we found."""
    report.add("## 6. Shortable / borrow (RRR, BYD)")
    try:
        items = as_list(get_json(data.instrument.list_instruments(SHORT_CHECK, "US_STOCK")))
    except Exception as err:
        report.add("Instrument call failed: %s" % err)
        items = []
    found = False
    items = [item for item in items if isinstance(item, dict)]
    for item in items:
        hits = {k: v for k, v in item.items() if any(w in k.lower() for w in ("short", "borrow", "locate"))}
        if hits:
            found = True
            report.add("- %s: %s" % (item.get("symbol", "?"), hits))
    if items and not found:
        report.add("The instrument answer has NO short / borrow / locate field. Fields returned: %s." % ", ".join(sorted(items[0].keys())))
    if not found:
        report.add("Webull's OpenAPI docs do not document a shortable / borrow-rate endpoint, so this cannot be checked "
                   "through the API. The order API does accept side SHORT (margin accounts), but there is no pre-check: "
                   "look at the stock's page in the Webull app or ask Webull support whether RRR and BYD are shortable and what the borrow fee is.")
    report.add()


def run_readonly(trade, data, report):
    """The default mode. Calls only read endpoints; there is no order call anywhere in this function."""
    show_accounts(trade, report)
    quotes = fetch_quotes(data, SYMBOLS)
    show_quotes(quotes, report)
    show_shortable(data, report)
    report.add("## 7. Caveats")
    report.add("- bid_size / ask_size are treated as SHARES; the docs I could read do not state the unit. If the sizes look about 100x too small, they are round lots.")
    report.add("- Not known whether Webull's depth is consolidated across venues or one venue's book. Our liquidity study showed one venue's book understates liquidity, so treat depth as a LOWER bound.")
    report.add("- Hidden and off-exchange liquidity is not counted. A snapshot is one moment; run it at 09:31 and 15:59 ET for the times the strategy trades.")
    report.add("- No strategy signals and no 2025+ strategy numbers are used here (decision D37).")


# ----------------------------------------------------------------------------------------------- --test-order
def test_order_allowed(sandbox, real_money_ok, paper=False):
    """(allowed, why). Without the extra flag only Webull's sandbox (test) environment or a PAPER account may be used.
    paper = the owner declared in .env (WEBULL_ACCOUNT_TYPE=paper) that these keys belong to a paper-trading account."""
    if sandbox:
        return True, "Webull TEST (sandbox) environment."
    if paper:
        return True, "PAPER account (declared by the owner in .env: WEBULL_ACCOUNT_TYPE=paper)."
    if real_money_ok:
        return True, "REAL-MONEY environment, allowed only because --i-understand-real-money was given."
    return False, ("REFUSED: this would be a REAL-money account (production environment). The test order is only allowed in "
                   "Webull's sandbox (add --sandbox, or WEBULL_ENV=sandbox in .env with test keys), or on a real account if you "
                   "also pass --i-understand-real-money. No connection was made and nothing was sent.")


def build_test_order(ref_price, symbol=TEST_SYMBOL, side=TEST_SIDE):
    """One 1-share limit order that cannot fill: a BUY at 50% of the bid, or (short test) a SELL at 150% of the ask.
    On the owner's paper account, selling a stock you do not hold opens a SHORT, so the SELL tests short entry."""
    if not ref_price or ref_price < 1:
        raise ValueError("no usable reference price for %s (got %r)" % (symbol, ref_price))
    if side == "BUY":
        limit = round(ref_price * TEST_PRICE_FRACTION, 2)
        if limit < 0.01 or limit > ref_price * 0.8:
            raise ValueError("limit %.2f is not far enough below the market %.2f" % (limit, ref_price))
    else:
        limit = round(ref_price * (2 - TEST_PRICE_FRACTION), 2)   # 150% of the ask
        if limit < ref_price * 1.2:
            raise ValueError("limit %.2f is not far enough above the market %.2f" % (limit, ref_price))
    return {"combo_type": "NORMAL", "client_order_id": uuid.uuid4().hex, "symbol": symbol,
            "instrument_type": "EQUITY", "market": "US", "order_type": "LIMIT", "limit_price": "%.2f" % limit,
            "quantity": str(TEST_QTY), "support_trading_session": "CORE", "side": side,
            "time_in_force": "DAY", "entrust_type": "QTY"}


def run_test_order(trade, data, wanted_account, report, symbol=TEST_SYMBOL, side=TEST_SIDE, real_ok=False):
    """Place ONE tiny limit order that cannot fill, cancel it at once, show order id and cancel result. Returns an exit code.
    Default: BUY 1 MGM far below the market. Short test: SELL 1 RRR far above the market (opens a short on a paper account).
    An account that Webull itself calls LIVE or REAL is refused (exit code 2), whatever .env says, unless real_ok."""
    accounts = as_list(get_json(trade.account_v2.get_account_list()))
    hide_account_ids(accounts, report)
    account_id, why_not = pick_account(accounts, wanted_account)
    if account_id is None:
        report.add("No order placed: " + why_not)
        return 1
    row = next(a for a in accounts if isinstance(a, dict) and str(a.get("account_id")) == account_id)
    if account_says_real(row) and not real_ok:
        report.add("REFUSED: .env says paper, but this account's own type/class says it is a LIVE / REAL account. No order was placed.")
        return 2
    snap = (as_list(get_json(data.market_data.get_snapshot([symbol], "US_STOCK"))) or [{}])[0]
    ref = to_float(snap.get("bid" if side == "BUY" else "ask")) or to_float(snap.get("price"))
    try:
        order = build_test_order(ref, symbol, side)
    except ValueError as err:
        report.add("No order placed: %s" % err)
        return 1
    report.add("Account %s. %s reference price %.2f, so the limit %s is %s for %d share%s." %
               (mask(account_id), symbol, ref, side, order["limit_price"], TEST_QTY,
                " (a SHORT sale if the account holds no shares)" if side != "BUY" else ""))
    client_order_id = order["client_order_id"]
    placed = None
    try:
        placed = get_json(trade.order_v3.place_order(account_id, [order]))
    except Exception as err:
        if refused(err):
            report.add("PLACE FAILED (no order is open): %s" % err)
            return 1
        report.add("PLACE FAILED without a clear answer, so the order MAY be open; cancelling it (client_order_id = %s): %s"
                   % (client_order_id, err))
    else:
        order_id = placed.get("order_id") if isinstance(placed, dict) else None
        report.add("ORDER PLACED. client_order_id = %s, order_id = %s" % (client_order_id, order_id or "(not in reply)"))
        report.add("Reply: %s" % json.dumps(placed)[:400])
    cancelled = None
    for attempt in (1, 2):                                         # one retry, in case the order is not yet visible
        try:
            cancelled = get_json(trade.order_v3.cancel_order(account_id, client_order_id))
            break
        except Exception as err:
            report.add("Cancel attempt %d failed: %s" % (attempt, err))
            time.sleep(CANCEL_RETRY_S)
    if cancelled is None:
        report.add("!! THE ORDER MAY STILL BE OPEN. Cancel it by hand in the Webull app (%s, %s 1, limit %s, client id %s)." %
                   (symbol, side.lower(), order["limit_price"], client_order_id))
        return 1
    report.add("CANCEL RESULT: %s" % json.dumps(cancelled)[:400])
    if placed is None:
        return 1
    try:
        detail = get_json(trade.order_v3.get_order_detail(account_id, client_order_id))
        report.add("Order detail after cancel: %s" % json.dumps(detail)[:600])
    except Exception as err:
        report.add("(could not read the order detail afterwards: %s)" % err)
    report.add("Order entry works: one order placed and cancelled. Nothing else was sent.")
    return 0


# ----------------------------------------------------------------------------------------------- main
def main(argv=None, env_path=None, sdk_loader=None, results_dir=None) -> int:
    """Exit codes: 0 = done (also when the SDK or keys are missing), 1 = a Webull call failed, 2 = --test-order refused."""
    parser = argparse.ArgumentParser(description="Read-only sanity check of the Webull account (official OpenAPI SDK).")
    parser.add_argument("--sandbox", action="store_true", help="use Webull's TEST environment (also WEBULL_ENV=sandbox in .env)")
    parser.add_argument("--test-order", action="store_true",
                        help="place ONE 1-share MGM limit buy far below the market and cancel it at once")
    parser.add_argument("--test-short", action="store_true",
                        help="place ONE 1-share RRR limit SELL far above the market (a short on a paper account) and cancel it")
    parser.add_argument("--i-understand-real-money", action="store_true",
                        help="allow --test-order / --test-short on a real-money (production) account")
    args = parser.parse_args(argv)
    if args.test_short:                       # the short test is a test order too, just a different symbol and side
        args.test_order = True

    env_path = Path(env_path) if env_path else ROOT / ".env"
    results_dir = Path(results_dir) if results_dir else RESULTS
    env = read_env_file(env_path)
    secrets = [env.get("WEBULL_APP_KEY"), env.get("WEBULL_APP_SECRET"), env.get("WEBULL_ID")]
    report = Report(secrets)
    sandbox = args.sandbox or env.get("WEBULL_ENV", "prod").lower() in ("sandbox", "uat", "test")
    paper = env.get("WEBULL_ACCOUNT_TYPE", "").lower() == "paper"     # owner: these keys are a paper account

    # 1. the --test-order safety rule is checked first, before anything is imported or connected
    if args.test_order:
        allowed, why = test_order_allowed(sandbox, args.i_understand_real_money, paper)
        if not allowed:
            report.add(why)
            return 2

    # 2. SDK installed? keys present? If not, say exactly what to do and stop (exit 0)
    sdk, why_not = (sdk_loader or load_sdk)()
    missing = [name for name in ("WEBULL_APP_KEY", "WEBULL_APP_SECRET") if not env.get(name)]
    if sdk is None:
        report.add(sdk_missing_text(why_not))
    if missing:
        if sdk is None:
            report.add()
        report.add(missing_keys_text(missing, env_path, env))
    if sdk is None or missing:
        return 0

    # 3. connect
    region = (env.get("WEBULL_REGION") or "us").lower()
    report.add("# Webull sanity check")
    report.add("Generated %s | environment: %s | region: %s | SDK webull-openapi-python-sdk %s" %
               (now_text(), "SANDBOX (test)" if sandbox else "PRODUCTION (real account)", region, sdk.version))
    if args.test_order and paper:
        report.add("Account declared PAPER in .env (WEBULL_ACCOUNT_TYPE=paper).")
    elif args.test_order and not sandbox:
        report.add("WARNING: this is a REAL-money account. One 1-share limit order will be placed far below the market and cancelled at once.")
    report.add("Mode: %s" % ("TEST ORDER (one order, cancelled at once)" if args.test_order else "read-only, no orders are placed"))
    report.add()
    report.add("Connecting. If your Webull app asks you to approve this login (2FA), approve it now (waiting up to %d s)." % TOKEN_WAIT_S)
    try:
        trade, data = connect(sdk, env["WEBULL_APP_KEY"], env["WEBULL_APP_SECRET"], region, sandbox, results_dir / "webull_token")
    except Exception as err:
        report.add("CONNECT FAILED: %s" % err)
        hint = explain_error(sdk, err)
        if hint:
            report.add(hint)
        return 1

    # 4. do the work
    try:
        if args.test_order:
            real_ok = sandbox or args.i_understand_real_money
            if args.test_short:
                code = run_test_order(trade, data, env.get("WEBULL_ACCOUNT_ID"), report, symbol="RRR", side="SELL", real_ok=real_ok)
            else:
                code = run_test_order(trade, data, env.get("WEBULL_ACCOUNT_ID"), report, real_ok=real_ok)
            report.save(results_dir / "webull_test_order.md")
            return code
        run_readonly(trade, data, report)
    except Exception as err:
        report.add("WEBULL CALL FAILED: %s" % err)
        hint = explain_error(sdk, err)
        if hint:
            report.add(hint)
        report.save(results_dir / "webull_sanity.md")
        return 1
    report.save(results_dir / "webull_sanity.md")
    print("\nSaved: %s" % (results_dir / "webull_sanity.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
