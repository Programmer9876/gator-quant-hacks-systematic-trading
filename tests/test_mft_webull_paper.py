"""
test_mft_webull_paper.py -- independent verifier tests for src/bot/webull_paper.py.

Focus: (1) DRY RUN is the default, (2) a non-paper .env is refused before anything is imported or connected,
(3) the orders come from src.bot.inventory.step (contract C1) and nothing else, (4) the SDK-missing path,
(5) no secret is ever printed or saved.
Everything is local: the Webull SDK is a recording fake, the events table is a tiny parquet in pytest's tmp folder,
the hour volume is a constant. No network, no real .env, no real account.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

import src  # noqa: F401  (memory guard)
import src.bot.webull_paper as wp
from src import webull_sanity as ws

NOW = pd.Timestamp("2026-09-23 11:00", tz="America/New_York")     # a Wednesday, inside the quiet window
KEY, SECRET, WID = "VKEY-aaaa1111bbbb", "VSECRET-cccc2222dddd", "VWID-eeee3333"   # fake secrets
ACCT = "ACC-99887766"
QUOTES = {"MGM": (49.98, 50.02, 50.00), "WYNN": (99.98, 100.02, 100.00),
          "RRR": (19.99, 20.01, 20.00), "BYD": (59.98, 60.02, 60.00)}


# ----------------------------------------------------------------------------------------------- fakes
class Resp:
    """requests.Response look-alike."""
    def __init__(self, payload, status=200):
        self.status_code, self._p, self.text = status, payload, json.dumps(payload)

    def json(self):
        return self._p


def fake_sdk(rec, positions=None, fail_with=None, reject_with=None, accounts=None, quotes=None, balance_fail=None,
             open_orders=None):
    """A recording fake of the Webull SDK. rec.calls lists every call; rec.placed every order payload."""
    positions = positions or []
    quotes = quotes or QUOTES
    accounts = accounts if accounts is not None else [{"account_id": ACCT}]

    class Api:
        def __init__(self, *a, **k): rec.calls.append("ApiClient")
        def set_token_dir(self, d): pass
        def set_stream_logger(self, **k): pass
        def add_endpoint(self, *a): pass

    class Account:
        def get_account_list(self):
            rec.calls.append("get_account_list")
            if fail_with:
                raise RuntimeError(fail_with)
            return Resp(accounts)
        def get_account_balance(self, a):
            rec.calls.append("get_account_balance")
            if balance_fail:
                raise RuntimeError(balance_fail)
            return Resp({"total_net_liquidation_value": "1000000", "total_cash_balance": "1000000",
                         "total_market_value": "0", "total_unrealized_profit_loss": "0",
                         "account_currency_assets": [{"buying_power": "4000000"}]})
        def get_account_position(self, a):
            return Resp(positions)

    class Order:
        def get_order_open(self, a): return Resp({"orders": open_orders or []})
        def place_order(self, a, orders):
            rec.calls.append("place_order")
            rec.placed.append(orders[0])
            if reject_with:
                raise RuntimeError(reject_with)
            return Resp({"order_id": "X"})

    class Market:
        def get_snapshot(self, symbols, cat):
            return Resp([{"symbol": s, "bid": str(quotes[s][0]), "ask": str(quotes[s][1]), "price": str(quotes[s][2])}
                         for s in symbols])

    class Trade:
        def __init__(self, api): self.account_v2, self.order_v3 = Account(), Order()

    class Data:
        def __init__(self, api): self.market_data = Market()

    return SimpleNamespace(ApiClient=Api, TradeClient=Trade, DataClient=Data, ClientException=Exception,
                           ServerException=Exception, version="fake")


class SpyInventory:
    """Only step() may be used; it returns a FIXED order list unrelated to the events, so any order the script
    sends that is not in this list would come from somewhere else."""
    def __init__(self, real):
        self.DEFAULTS = real.DEFAULTS
        self.calls = []

    def step(self, state, inputs, params=None):
        self.calls.append((state, inputs, params))
        orders = [{"stock": "MGM", "usd": 10_000.0}, {"stock": "RRR", "usd": -5_000.0}]
        log = {"sig": {}, "desired_after_risk": {}, "net": {s: 0.0 for s in wp.STOCKS},
               "limits": {s: 1.0 for s in wp.STOCKS}, "targets": {"MGM": 10_000.0, "RRR": -5_000.0}}
        return state, orders, log

    def __getattr__(self, name):                                  # any other C1 function = the script did its own maths
        raise AssertionError("script called inventory.%s directly instead of step()" % name)


def events_frame(now=NOW):
    """Two sources, hedged rows on all four stocks (+ the unhedged copies on MGM/WYNN), public before now."""
    rows = []
    for src_, eid, ts, strength in [("A", "A:1", now - pd.Timedelta(days=3), 0.8),
                                    ("weekly", "w:1", now - pd.Timedelta(days=1), 0.5)]:
        for variant, legs in [("hedged", [("MGM", 1), ("WYNN", 1), ("RRR", -1), ("BYD", -1)]),
                              ("unhedged", [("MGM", 1), ("WYNN", 1)])]:
            for stock, d in legs:
                rows.append({"source": src_, "event_id": eid, "info_ts": ts.tz_convert("UTC"), "stock": stock,
                             "direction": d, "strength": strength, "planned_exit": ts.tz_convert("UTC"),
                             "period": "test2025", "variant": variant})
    return pd.DataFrame(rows)


@pytest.fixture
def box(tmp_path, monkeypatch):
    monkeypatch.setattr(wp, "PAUSE_S", 0)
    monkeypatch.setattr(wp, "AFTER_SEND_WAIT_S", 0)
    envf = tmp_path / ".env"
    envf.write_text("WEBULL_APP_KEY=%s\nWEBULL_APP_SECRET=%s\nWEBULL_ID=%s\nWEBULL_ACCOUNT_TYPE=paper\n" % (KEY, SECRET, WID))
    evp = tmp_path / "ev.parquet"
    events_frame().to_parquet(evp)
    rec = SimpleNamespace(calls=[], placed=[], deps_loaded=0, sdk_loaded=0)
    return SimpleNamespace(tmp=tmp_path, env=envf, events=evp, rec=rec)


def real_deps(rec=None, volume=2_000_000.0, kill=True):
    import src.bot.inventory as inv
    if rec is not None:
        rec.deps_loaded += 1
    return SimpleNamespace(inventory=inv, hour_volume=lambda s, ts: volume,
                           daily_vol=lambda s, ts: 0.02, kill_active=(lambda s, ts: False) if kill else None)


def go(b, *argv, sdk=None, deps=None, now=NOW, sdk_loader=None):
    rec = b.rec

    def loader():
        rec.sdk_loaded += 1
        return (sdk or fake_sdk(rec)), None

    def dloader():
        rec.deps_loaded += 1
        return (deps or real_deps()), []
    return wp.main(list(argv), env_path=b.env, sdk_loader=sdk_loader or loader, deps_loader=dloader,
                   events_path=b.events, results_dir=b.tmp / "res", out_dir=b.tmp / "out", now=now)


def all_saved_text(b):
    out = b.tmp / "out"
    return "".join(p.read_text(encoding="utf-8") for p in out.glob("*.md")) if out.exists() else ""


# ----------------------------------------------------------------------------------------------- 1. dry run default
def test_default_is_dry_run_and_never_places(box, capsys):
    rc = go(box)
    out = capsys.readouterr().out
    assert rc == 0
    assert "place_order" not in box.rec.calls and box.rec.placed == []
    assert "DRY RUN" in out and "nothing was sent" in out
    assert "| MGM | BUY |" in out                                  # the order list is printed


def test_send_places_only_with_flag(box):
    rc = go(box, "--send")
    assert rc == 0
    assert box.rec.placed, "--send must place the orders"
    for o in box.rec.placed:                                       # marketable limits at the touch
        bid, ask, _ = QUOTES[o["symbol"]]
        assert o["order_type"] == "LIMIT" and o["time_in_force"] == "DAY"
        assert float(o["limit_price"]) == (ask if o["side"] == "BUY" else bid)


# ----------------------------------------------------------------------------------------------- 2. non-paper refused
@pytest.mark.parametrize("line", ["", "WEBULL_ACCOUNT_TYPE=live\n", "WEBULL_ACCOUNT_TYPE=real\n",
                                  "WEBULL_ACCOUNT_TYPE=paper_trading\n", "# WEBULL_ACCOUNT_TYPE=paper\n"])
@pytest.mark.parametrize("send", [False, True])
def test_non_paper_refused_before_sdk_or_modules(box, capsys, monkeypatch, line, send):
    monkeypatch.setenv("WEBULL_ACCOUNT_TYPE", "paper")               # a process env var must NOT count, only .env
    box.env.write_text("WEBULL_APP_KEY=%s\nWEBULL_APP_SECRET=%s\n%s" % (KEY, SECRET, line))
    rc = go(box, *(["--send"] if send else []))
    out = capsys.readouterr().out
    assert rc == 2 and "REFUSED" in out
    assert box.rec.sdk_loaded == 0 and box.rec.deps_loaded == 0 and box.rec.calls == []
    assert KEY not in out and SECRET not in out


def test_paper_value_case_and_spaces_accepted(box):
    box.env.write_text("WEBULL_APP_KEY=%s\nWEBULL_APP_SECRET=%s\n WEBULL_ACCOUNT_TYPE = Paper \n" % (KEY, SECRET))
    assert go(box) == 0


# ----------------------------------------------------------------------------------------------- 3. orders = inventory.step
def test_orders_come_only_from_inventory_step(box, capsys):
    import src.bot.inventory as inv
    spy = SpyInventory(inv)
    deps = SimpleNamespace(inventory=spy, hour_volume=lambda s, ts: 2_000_000.0, kill_active=lambda s, ts: False,
                           daily_vol=lambda s, ts: 0.02)
    rc = go(box, "--send", deps=deps)
    assert rc == 0 and len(spy.calls) == 1
    state, inputs, params = spy.calls[0]
    assert state["current"] == {s: 0.0 for s in wp.STOCKS}         # flat fake account
    assert pd.Timestamp(inputs["now_ts"]) == NOW
    assert not any(inputs["stop_hit"].values()) and inputs["kill_active"] == {s: False for s in wp.STOCKS}
    # MGM +$10,000 at the ask 50.02 -> 199 shares; RRR -$5,000 at the bid 19.99 -> 250 shares; nothing else
    got = sorted((o["symbol"], o["side"], o["quantity"], o["limit_price"]) for o in box.rec.placed)
    assert got == [("MGM", "BUY", "199", "50.02"), ("RRR", "SELL", "250", "19.99")]


def test_plan_equals_c1_functions_chained_by_hand(box):
    """The real inventory through the script equals decayed_signal -> ... -> allocate -> orders done by hand."""
    import src.bot.inventory as inv
    deps = real_deps(volume=2_000_000.0)
    events = wp.load_events(box.events, "hedged", NOW)
    current = {"MGM": 20_000.0, "WYNN": 0.0, "RRR": -3_000.0, "BYD": 0.0}
    p = dict(inv.DEFAULTS)
    got = wp.plan(events, current, NOW, deps, p)
    sig = inv.decayed_signal(events, NOW, p)
    desired = inv.risk_overrides(inv.desired_from_signal(sig, p), {}, {s: False for s in wp.STOCKS})
    net = inv.net_by_stock(desired)
    net = {s: net.get(s, 0.0) for s in wp.STOCKS}
    vol = {s: 2_000_000.0 for s in wp.STOCKS}
    limits = inv.liquidity_limits(vol, p)
    target = inv.allocate(net, current, limits, p)
    orders = inv.orders(current, target, vol, p)
    assert got["target"] == target
    assert got["orders"] == orders
    assert len(orders) > 0                                         # a non-trivial case


def test_event_at_now_is_not_used(box):
    """info_ts == now is not public yet; 1 second earlier is."""
    df = events_frame()
    df = df[df["source"] == "A"].copy()
    df["info_ts"] = NOW.tz_convert("UTC")
    p = box.tmp / "e2.parquet"
    df.to_parquet(p)
    assert len(wp.load_events(p, "hedged", NOW)) == 0
    assert len(wp.load_events(p, "hedged", NOW + pd.Timedelta(seconds=1))) == 4


def test_kill_switch_zeroes_that_stock(box):
    import src.bot.inventory as inv
    deps = SimpleNamespace(inventory=inv, hour_volume=lambda s, ts: 2_000_000.0, kill_active=lambda s, ts: s == "MGM")
    events = wp.load_events(box.events, "hedged", NOW)
    got = wp.plan(events, {s: 0.0 for s in wp.STOCKS}, NOW, deps, dict(inv.DEFAULTS))
    assert got["net"]["MGM"] == 0.0 and got["target"]["MGM"] == 0.0


def test_unhedged_variant_produces_a_long_book(box, capsys):
    """--variant unhedged is offered by the script; with a positive MGM/WYNN signal it should buy something.
    The C1 docstring says neutral_tol >= 1 is needed for a long-only book; if the script keeps the default
    0.05 every unhedged target is scaled to zero."""
    rc = go(box, "--variant", "unhedged")
    out = capsys.readouterr().out
    assert rc == 0
    assert "| MGM | BUY |" in out or "| WYNN | BUY |" in out, out


# ----------------------------------------------------------------------------------------------- 4. SDK missing
def test_sdk_missing_real_loader_prints_venv_and_exits_zero(box, capsys):
    if ws.load_sdk()[0] is not None:
        pytest.skip("the Webull SDK is installed here")
    rc = go(box, "--send", sdk_loader=ws.load_sdk)
    out = capsys.readouterr().out
    assert rc == 0
    assert "python -m venv .venv" in out
    assert ".venv\\Scripts\\python -m pip install webull-openapi-python-sdk" in out
    assert box.rec.deps_loaded == 0 and box.rec.calls == []
    assert KEY not in out and SECRET not in out


# ----------------------------------------------------------------------------------------------- 5. secrets
def test_secrets_scrubbed_from_sdk_errors(box, capsys):
    rec = box.rec
    sdk = fake_sdk(rec, fail_with="bad signature for key %s secret %s id %s" % (KEY, SECRET, WID))
    rc = go(box, sdk=sdk)
    out = capsys.readouterr()
    assert rc == 1
    for s in (KEY, SECRET, WID):
        assert s not in out.out and s not in out.err


def test_secrets_and_account_id_not_in_send_output_or_log(box, capsys):
    sdk = fake_sdk(box.rec, reject_with="rejected: app_key=%s secret=%s" % (KEY, SECRET))
    rc = go(box, "--send", sdk=sdk)
    out = capsys.readouterr()
    assert rc == 1                                                 # rejected orders -> exit 1
    text = out.out + out.err + all_saved_text(box)
    for s in (KEY, SECRET, WID, ACCT):
        assert s not in text
    assert ws.mask(ACCT) in out.out


def test_lt32_a_lost_reply_is_not_called_a_rejection(box, capsys):
    """After a time-out nobody knows whether the order exists. 'REJECTED' told the owner that there is none."""
    assert go(box, "--send", sdk=fake_sdk(box.rec, reject_with="Read timed out")) == 1
    out = capsys.readouterr().out
    assert out.count("MAY be open") == len(box.rec.placed) > 0 and "REJECTED" not in out


def test_dry_run_log_has_no_secrets(box, capsys):
    assert go(box) == 0
    text = capsys.readouterr().out + all_saved_text(box)
    assert all_saved_text(box)                                     # the run log was saved
    for s in (KEY, SECRET, WID, ACCT):
        assert s not in text


def test_unhedged_root_cause_is_neutral_tol(box):
    """Round 1 finding, kept as a regression: plan() with the C1 default neutral_tol 0.05 flattens a long-only book
    (and sells a held long); the script's build_params() turns the balance rule off for unhedged only."""
    import src.bot.inventory as inv
    deps = real_deps(volume=2_000_000.0)
    events = wp.load_events(box.events, "unhedged", NOW)
    held = {"MGM": 20_000.0, "WYNN": 0.0, "RRR": 0.0, "BYD": 0.0}
    bad = wp.plan(events, held, NOW, deps, dict(inv.DEFAULTS))
    assert bad["target"]["MGM"] == 0.0                            # the C1 rule itself is unchanged
    good = wp.plan(events, held, NOW, deps, wp.build_params(inv.DEFAULTS, variant="unhedged"))
    assert good["target"]["MGM"] > 0 and good["target"]["WYNN"] > 0
    assert all(o["usd"] > 0 for o in good["orders"])


# ======================================================================================= round 2
# ----------------------------------------------------------------------------------------------- params
def test_build_params_per_variant_and_defaults_untouched():
    import src.bot.inventory as inv
    before = json.dumps(inv.DEFAULTS, sort_keys=True)
    h = wp.build_params(inv.DEFAULTS, 123_000.0, 7_000.0, "hedged")
    u = wp.build_params(inv.DEFAULTS, None, None, "unhedged")
    assert h["neutral_tol"] == inv.DEFAULTS["neutral_tol"] == 0.05
    assert h["gross_cap_usd"] == 123_000.0 and h["base_usd"] == 7_000.0
    assert u["neutral_tol"] == 1.0 and u["gross_cap_usd"] == inv.DEFAULTS["gross_cap_usd"]
    u["tau_sessions"]["A"] = 999                                   # a deep copy: mutating it leaves DEFAULTS alone
    assert json.dumps(inv.DEFAULTS, sort_keys=True) == before


@pytest.mark.parametrize("variant,tol", [("hedged", 0.05), ("unhedged", 1.0)])
def test_main_passes_variant_params_to_step(box, variant, tol):
    import src.bot.inventory as inv
    spy = SpyInventory(inv)
    deps = SimpleNamespace(inventory=spy, hour_volume=lambda s, ts: 2_000_000.0, kill_active=lambda s, ts: False,
                           daily_vol=lambda s, ts: 0.02)
    assert go(box, "--variant", variant, "--gross-cap", "50000", deps=deps) == 0
    _, inputs, params = spy.calls[0]
    assert params["neutral_tol"] == tol and params["gross_cap_usd"] == 50_000.0
    stocks = set(inputs["events"]["stock"])
    assert stocks == ({"MGM", "WYNN"} if variant == "unhedged" else set(wp.STOCKS))
    assert not inputs["events"].duplicated(["source", "event_id", "stock"]).any()   # hedged+unhedged not double-counted


def test_unhedged_send_with_held_mgm_buys_only(box):
    """Real inventory, account already long $20k MGM: unhedged --send must not sell anything."""
    pos = [{"symbol": "MGM", "quantity": "400", "last_price": "50.00", "market_value": "20000"}]
    sdk = fake_sdk(box.rec, positions=pos)
    assert go(box, "--variant", "unhedged", "--no-stops", "--send", sdk=sdk) == 0      # (nobody knows the start price of the held MGM)
    assert box.rec.placed
    assert all(o["side"] == "BUY" and o["symbol"] in ("MGM", "WYNN") for o in box.rec.placed), box.rec.placed


def test_variant_rows_not_mixed(box):
    """hedged rows win over the unhedged copies of the same (source, event, stock) and vice versa."""
    df = events_frame()
    df.loc[df["variant"] == "unhedged", "strength"] = 9.0          # make the copies distinguishable
    p = box.tmp / "e3.parquet"
    df.to_parquet(p)
    h = wp.load_events(p, "hedged", NOW)
    u = wp.load_events(p, "unhedged", NOW)
    assert (h["strength"] != 9.0).all() and (u["strength"] == 9.0).all()


# ----------------------------------------------------------------------------------------------- limit price rounding
@pytest.mark.parametrize("x,side,want", [(50.013, "BUY", "50.02"), (50.013, "SELL", "50.01"), (50.02, "BUY", "50.02"),
                                         (50.02, "SELL", "50.02"), (19.99, "SELL", "19.99"), (0.12345, "BUY", "0.1235"),
                                         (0.12345, "SELL", "0.1234")])
def test_price_str_rounds_toward_marketable(x, side, want):
    assert wp.price_str(x, side) == want


def test_subpenny_touch_gives_marketable_limits_in_payload(box):
    q = dict(QUOTES, MGM=(49.987, 50.013, 50.0), RRR=(19.987, 20.013, 20.0))
    import src.bot.inventory as inv
    spy = SpyInventory(inv)
    deps = SimpleNamespace(inventory=spy, hour_volume=lambda s, ts: 2_000_000.0, kill_active=lambda s, ts: False,
                           daily_vol=lambda s, ts: 0.02)
    assert go(box, "--send", sdk=fake_sdk(box.rec, quotes=q), deps=deps) == 0
    got = {o["symbol"]: (o["side"], float(o["limit_price"])) for o in box.rec.placed}
    assert got["MGM"][0] == "BUY" and got["MGM"][1] >= 50.013
    assert got["RRR"][0] == "SELL" and got["RRR"][1] <= 19.987


# ----------------------------------------------------------------------------------------------- non-paper account / guards
@pytest.mark.parametrize("row", [{"account_type": "LIVE"}, {"account_class": "REAL_MONEY"}, {"account_label": "live trading"}])
def test_account_marked_live_is_refused_before_orders(box, capsys, row):
    acc = dict(row, account_id=ACCT)
    rc = go(box, "--send", sdk=fake_sdk(box.rec, accounts=[acc]))
    out = capsys.readouterr().out
    assert rc == 2 and "REFUSED" in out
    assert "place_order" not in box.rec.calls and "get_account_balance" not in box.rec.calls


def test_ordinary_account_fields_accepted(box):
    acc = {"account_id": ACCT, "account_type": "MARGIN", "account_class": "INDIVIDUAL", "account_label": "Paper Trading"}
    assert go(box, sdk=fake_sdk(box.rec, accounts=[acc])) == 0


@pytest.mark.parametrize("argv,now", [(["--send", "--now", "2026-09-23 11:00"], NOW),
                                      (["--send"], pd.Timestamp("2026-09-23 09:45", tz="America/New_York")),
                                      (["--send"], pd.Timestamp("2026-09-23 15:45", tz="America/New_York")),
                                      (["--send"], pd.Timestamp("2026-09-26 11:00", tz="America/New_York"))])
def test_send_refused_outside_window_or_with_now_before_connecting(box, argv, now):
    rc = go(box, *argv, now=now)
    assert rc == 2
    assert box.rec.calls == []                                     # never connected


def test_send_refused_without_kill_switch(box):
    rc = go(box, "--send", deps=real_deps(kill=False))
    assert rc == 2 and box.rec.calls == []


def test_dry_run_allowed_without_kill_switch_and_with_now(box, capsys):
    rc = go(box, "--now", "2026-09-23 11:00", deps=real_deps(kill=False))
    assert rc == 0 and box.rec.placed == []
    assert "NOT AVAILABLE" in capsys.readouterr().out


def test_open_orders_block_send(box):
    oo = [{"symbol": "MGM", "side": "BUY", "order_id": "1"}]
    rc = go(box, "--send", sdk=fake_sdk(box.rec, open_orders=oo))
    assert rc == 2 and box.rec.placed == []


def test_unknown_volume_stops_the_run_not_a_sell(box):
    pos = [{"symbol": "MGM", "quantity": "400", "last_price": "50.00", "market_value": "20000"}]
    rc = go(box, "--send", sdk=fake_sdk(box.rec, positions=pos), deps=real_deps(volume=float("nan")))
    assert rc == 1 and box.rec.placed == []


# ----------------------------------------------------------------------------------------------- order conversion
def test_flip_only_closes_and_reduce_capped_at_held(box):
    """Spy step asks BUY MGM $10k while short 100 MGM ($5k): closes 100 shares only. Asks SELL RRR $5k while long
    50 RRR ($1k): sells the 50 held, not 250."""
    import src.bot.inventory as inv
    spy = SpyInventory(inv)
    deps = SimpleNamespace(inventory=spy, hour_volume=lambda s, ts: 2_000_000.0, kill_active=lambda s, ts: False,
                           daily_vol=lambda s, ts: 0.02)
    pos = [{"symbol": "MGM", "quantity": "-100", "last_price": "50.00", "market_value": "-5000"},
           {"symbol": "RRR", "quantity": "50", "last_price": "20.00", "market_value": "1000"}]
    assert go(box, "--send", sdk=fake_sdk(box.rec, positions=pos), deps=deps) == 0
    state, _, _ = spy.calls[0]
    assert state["current"]["MGM"] == -5000.0 and state["current"]["RRR"] == 1000.0
    got = sorted((o["symbol"], o["side"], o["quantity"]) for o in box.rec.placed)
    assert got == [("MGM", "BUY", "100"), ("RRR", "SELL", "50")]


# ----------------------------------------------------------------------------------------------- SDK missing (fake loader)
@pytest.mark.parametrize("send", [False, True])
def test_sdk_missing_fake_loader(box, capsys, send):
    rc = go(box, *(["--send"] if send else []), sdk_loader=lambda: (None, "No module named 'webull'"))
    out = capsys.readouterr().out
    assert rc == 0
    for line in wp.VENV_LINES[:2]:
        assert line in out
    assert "webull-openapi-python-sdk" in out
    assert box.rec.deps_loaded == 0 and box.rec.calls == []
    assert KEY not in out and SECRET not in out


# ----------------------------------------------------------------------------------------------- secrets / account id
def test_account_id_scrubbed_from_error_after_choice(box, capsys):
    sdk = fake_sdk(box.rec, balance_fail="account %s not authorised (key %s)" % (ACCT, KEY))
    rc = go(box, sdk=sdk)
    out = capsys.readouterr()
    assert rc == 1
    assert ACCT not in out.out + out.err and KEY not in out.out + out.err
    assert ws.mask(ACCT) in out.out


def test_account_id_scrubbed_from_order_rejection_and_log(box, capsys):
    sdk = fake_sdk(box.rec, reject_with="account %s: insufficient buying power" % ACCT)
    rc = go(box, "--send", sdk=sdk)
    text = capsys.readouterr().out + all_saved_text(box)
    assert rc == 1 and ACCT not in text


def test_env_account_id_not_printed_when_not_found(box, capsys):
    box.env.write_text(box.env.read_text() + "WEBULL_ACCOUNT_ID=ACC-55554444\n")
    rc = go(box)
    out = capsys.readouterr().out
    assert rc == 1 and "ACC-55554444" not in out and ACCT not in out
