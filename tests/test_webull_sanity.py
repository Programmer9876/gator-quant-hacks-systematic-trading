"""
tests/test_webull_sanity.py -- tests for src/webull_sanity.py (the Webull account sanity check).

Run:  python -m pytest tests/test_webull_sanity.py -q

Everything is offline: the Webull SDK is replaced by small fakes (MagicMock), so no network call is made and the
real SDK does not need to be installed. The "keys" below are made-up words, not real credentials.
"""
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src import webull_sanity as ws

KEY, SECRET, WID = "fakekey1234567", "fakesecret7654321", "fakeid-0001"
ACCOUNT = "ACC123456789"


# ----------------------------------------------------------------------------------------------- fakes
class FakeResponse:
    def __init__(self, data, status=200):
        self._data, self.status_code, self.text = data, status, json.dumps(data)

    def json(self):
        return self._data


class FakeClientException(Exception):
    pass


class FakeServerException(Exception):
    def __init__(self, msg, http_status=None, error_code=""):
        super().__init__(msg)
        self.http_status, self.error_code = http_status, error_code


def book_for(symbol, bid, ask):
    """A made-up depth book: 1000 shares at the best bid, 500 at the best ask, plus a deeper level on each side."""
    return {"symbol": symbol, "quote_time": "t0",
            "bids": [{"price": str(bid), "size": "1000"}, {"price": str(round(bid - 0.01, 2)), "size": "5000"}],
            "asks": [{"price": str(ask), "size": "500"}, {"price": str(round(ask + 0.01, 2)), "size": "8000"}]}


QUOTES = {"MGM": (30.00, 30.02), "WYNN": (90.00, 90.05), "RRR": (45.00, 45.10), "BYD": (60.00, 60.04)}


def make_world(accounts=None):
    """(trade, data) fakes that answer like Webull would."""
    trade = MagicMock()
    trade.account_v2.get_account_list.return_value = FakeResponse(
        accounts or [{"account_id": ACCOUNT, "account_type": "MARGIN", "account_class": "INDIVIDUAL_MARGIN",
                      "account_label": "Individual"}])
    trade.account_v2.get_account_balance.return_value = FakeResponse(
        {"total_asset_currency": "USD", "total_cash_balance": "1234.5", "total_net_liquidation_value": "5000",
         "account_currency_assets": [{"currency": "USD", "buying_power": "9999", "settled_cash": "1234.5"}]})
    trade.account_v2.get_account_position.return_value = FakeResponse([])
    trade.order_v3.place_order.return_value = FakeResponse({"client_order_id": "c1", "order_id": "O1"})
    trade.order_v3.cancel_order.return_value = FakeResponse({"client_order_id": "c1"})
    trade.order_v3.get_order_detail.return_value = FakeResponse({"status": "CANCELLED"})

    data = MagicMock()
    data.market_data.get_snapshot.side_effect = lambda symbols, category, **kw: FakeResponse(
        [{"symbol": s, "price": str(QUOTES[s][0]), "bid": str(QUOTES[s][0]), "ask": str(QUOTES[s][1]),
          "bid_size": "1000", "ask_size": "500"} for s in symbols])
    data.market_data.get_quotes.side_effect = lambda symbol, category, depth=None, **kw: FakeResponse(
        book_for(symbol, *QUOTES[symbol]))
    data.instrument.list_instruments.return_value = FakeResponse(
        [{"symbol": "RRR", "name": "Red Rock", "status": "TRADABLE"}, {"symbol": "BYD", "name": "Boyd", "status": "TRADABLE"}])
    return trade, data


def make_sdk(trade, data):
    """A stand-in for the SDK namespace that load_sdk() returns; `seen` records how ApiClient was used."""
    seen = {"endpoints": []}

    class FakeApiClient:
        def __init__(self, app_key, app_secret, region, **kw):
            seen["args"], seen["kw"] = (app_key, app_secret, region), kw

        def add_endpoint(self, region, host):
            seen["endpoints"].append((region, host))

        def set_token_dir(self, path):
            seen["token_dir"] = path

        def set_stream_logger(self, **kw):
            seen["logger"] = kw

    sdk = SimpleNamespace(ApiClient=FakeApiClient, ClientException=FakeClientException,
                          ServerException=FakeServerException, TradeClient=lambda api: trade,
                          DataClient=lambda api: data, version="9.9.9")
    return sdk, seen


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(ws, "PAUSE_S", 0)
    monkeypatch.setattr(ws, "CANCEL_RETRY_S", 0)


def write_env(tmp_path, text):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


FULL_ENV = "WEBULL_APP_KEY=%s\nWEBULL_APP_SECRET=%s\nWEBULL_ID=%s\n" % (KEY, SECRET, WID)


def run_main(tmp_path, argv, env_text=FULL_ENV, world=None):
    """Run ws.main() against fakes. Returns (exit_code, world, seen)."""
    trade, data = world or make_world()
    sdk, seen = make_sdk(trade, data)
    code = ws.main(argv, env_path=write_env(tmp_path, env_text), sdk_loader=lambda: (sdk, None),
                   results_dir=tmp_path / "results")
    return code, (trade, data), seen


def never_loaded():
    raise AssertionError("the SDK must not be loaded for this case")


# ----------------------------------------------------------------------------------------------- missing SDK / keys
def test_missing_sdk_message(tmp_path, capsys):
    path = write_env(tmp_path, FULL_ENV)
    code = ws.main([], env_path=path, sdk_loader=lambda: (None, "No module named 'webull'"), results_dir=tmp_path / "r")
    out = capsys.readouterr().out
    assert code == 0
    assert "python -m pip install --upgrade webull-openapi-python-sdk" in out
    assert "venv" in out
    assert not (tmp_path / "r").exists()                       # nothing written
    for secret in (KEY, SECRET, WID):
        assert secret not in out


def test_load_sdk_reports_when_not_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "webull", None)           # makes `import webull` fail
    sdk, why = ws.load_sdk()
    assert sdk is None and why


def test_missing_keys_message(tmp_path, capsys):
    code, _, seen = run_main(tmp_path, [], env_text="WEBULL_ID=%s\n" % WID)
    out = capsys.readouterr().out
    assert code == 0
    assert "WEBULL_APP_KEY=" in out and "WEBULL_APP_SECRET=" in out and ".env" in out
    assert "WEBULL_ID" in out and WID not in out               # explained, value never shown
    assert "args" not in seen                                  # no connection was attempted


def test_one_key_missing_names_it(tmp_path, capsys):
    code, _, seen = run_main(tmp_path, [], env_text="WEBULL_APP_KEY=%s\n" % KEY)
    out = capsys.readouterr().out
    assert code == 0 and "(WEBULL_APP_SECRET)" in out and KEY not in out and "args" not in seen


def test_no_env_file_and_no_sdk_prints_both(tmp_path, capsys):
    code = ws.main([], env_path=tmp_path / "missing.env", sdk_loader=lambda: (None, "no module"), results_dir=tmp_path)
    out = capsys.readouterr().out
    assert code == 0 and "pip install" in out and "WEBULL_APP_KEY=" in out


# ----------------------------------------------------------------------------------------------- spread / depth maths
def test_half_spread_bps():
    assert ws.half_spread_bps(99.99, 100.01) == pytest.approx(1.0)       # 0.01 / 100 = 1 bp
    assert ws.half_spread_bps(30.00, 30.02) == pytest.approx(0.02 / 2 / 30.01 * 1e4)
    assert ws.half_spread_bps(10.0, 10.0) == 0.0                         # locked market
    for bad in [(None, 10.0), (10.0, None), (0, 10.0), (10.0, 0), (10.02, 10.0)]:
        assert ws.half_spread_bps(*bad) is None                          # missing, zero, or crossed


def test_clean_levels_sorts_and_drops_junk():
    raw = [{"price": "10.01", "size": "100"}, {"price": "10.03", "size": "50"}, {"price": "x", "size": "5"},
           {"price": "10.02", "size": "0"}, "junk", {"price": "10.02", "size": "70"}]
    assert ws.clean_levels(raw, "ask") == [(10.01, 100.0), (10.02, 70.0), (10.03, 50.0)]
    assert ws.clean_levels(raw, "bid") == [(10.03, 50.0), (10.02, 70.0), (10.01, 100.0)]
    assert ws.clean_levels(None, "ask") == []


def test_depth_within_bands():
    asks = [(10.01, 100), (10.02, 200), (10.10, 1000)]
    bids = [(9.99, 100), (9.98, 200), (9.90, 1000)]
    assert ws.depth_usd_within(asks, 10.0, 25, "ask") == pytest.approx(10.01 * 100 + 10.02 * 200)   # asks <= 10.025
    assert ws.depth_usd_within(bids, 10.0, 25, "bid") == pytest.approx(9.99 * 100 + 9.98 * 200)     # bids >= 9.975
    assert ws.depth_usd_within(asks, 10.0, 10, "ask") == pytest.approx(10.01 * 100)                 # asks <= 10.010
    assert ws.depth_usd_within([], 10.0, 10, "ask") == 0


def test_walk_the_book():
    asks = [(10.01, 100), (10.02, 200), (10.10, 1000)]
    assert ws.walk_book(asks, 1001, 10.0, "buy") == pytest.approx(10.0)         # exactly the first level: 10 bp over mid
    spent = 10.01 * 100 + 10.02 * 200
    avg = spent / (100 + 200)
    assert ws.walk_book(asks, spent, 10.0, "buy") == pytest.approx((avg - 10.0) / 10.0 * 1e4)
    assert ws.walk_book(asks, 10_000_000, 10.0, "buy") is None                  # more than is displayed
    bids = [(9.99, 100)]
    assert ws.walk_book(bids, 999, 10.0, "sell") == pytest.approx(10.0)         # selling below mid also costs bps


def test_fill_check_and_verdict_text():
    asks = [(30.02, 500), (30.03, 8000)]                                         # $15,010 at the touch, $255,250 in all
    small = ws.fill_check(asks, 10_000, 30.01, "buy")
    mid_size = ws.fill_check(asks, 100_000, 30.01, "buy")
    big = ws.fill_check(asks, 500_000, 30.01, "buy")
    assert small["touch"] and ws.verdict_text(small) == "YES at touch"
    assert not mid_size["touch"] and mid_size["walk_bps"] is not None and "walks the book" in ws.verdict_text(mid_size)
    assert big["walk_bps"] is None and ws.verdict_text(big) == "NO (only $255k shown)"
    assert ws.verdict_text(ws.fill_check([], 100_000, 30.01, "buy")) == "NO (only $0 shown)"


def test_model_assumptions_and_verdict():
    assert ws.model_half_spread("MGM") == 1.26 and ws.model_half_spread("WYNN") == 1.59
    assert ws.model_half_spread("RRR") == 3.0 and ws.model_half_spread("BYD") == 3.0
    assert "inside the model" in ws.model_verdict("MGM", 1.0)
    assert "WIDER" in ws.model_verdict("MGM", 2.52)                              # 2x the model
    assert "no valid" in ws.model_verdict("MGM", None)


# ----------------------------------------------------------------------------------------------- small helpers
def test_scrub_and_mask():
    assert ws.scrub("key=%s and %s" % (KEY, SECRET), [KEY, SECRET, None, ""]) == "key=*** and ***"
    assert ws.mask("ACC123456789") == "...6789"


def test_read_env_file(tmp_path):
    path = tmp_path / ".env"
    path.write_bytes("﻿# comment\nA=1\nB = \"two words\"\n\nbad line\nC='x'\nD=a=b\n".encode("utf-8"))
    assert ws.read_env_file(path) == {"A": "1", "B": "two words", "C": "x", "D": "a=b"}
    assert ws.read_env_file(tmp_path / "nope") == {}


# ----------------------------------------------------------------------------------------------- read-only run
def test_readonly_run_places_no_order_and_writes_report(tmp_path, capsys):
    code, (trade, data), seen = run_main(tmp_path, [])
    out = capsys.readouterr().out
    report = (tmp_path / "results" / "webull_sanity.md").read_text(encoding="utf-8")
    assert code == 0
    trade.order_v3.place_order.assert_not_called()
    trade.order_v3.cancel_order.assert_not_called()
    assert seen["args"] == (KEY, SECRET, "us") and seen["endpoints"] == []         # production host, no sandbox override
    assert "results" in seen["token_dir"] and seen["kw"]["token_check_duration_seconds"] == ws.TOKEN_WAIT_S
    # the report has a timestamp, the quote table and the other sections
    assert "Generated 20" in report and "PRODUCTION" in report
    for symbol in ws.SYMBOLS:
        assert "| %s |" % symbol in report
    assert "3.33" in report                                  # MGM half-spread: 0.02 / 2 / 30.01 * 1e4 = 3.33 bp
    assert "NO (only $255k shown)" in report and "YES at touch" in report and "walks the book" in report
    assert "Shortable" in report and "## 7. Caveats" in report
    # secrets and the full account id never appear on screen or in the file
    for secret in (KEY, SECRET, WID, ACCOUNT):
        assert secret not in out and secret not in report
    assert "...6789" in report


def test_readonly_depth_refused_falls_back_to_top_level(tmp_path):
    trade, data = make_world()

    def quotes(symbol, category, depth=None, **kw):
        if depth and depth > 1:
            raise FakeServerException("Level 2 not enabled", http_status=403)
        return FakeResponse({"symbol": symbol, "bids": [{"price": "30.00", "size": "1000"}],
                             "asks": [{"price": "30.02", "size": "500"}]})

    data.market_data.get_quotes.side_effect = quotes
    code, _, _ = run_main(tmp_path, [], world=(trade, data))
    report = (tmp_path / "results" / "webull_sanity.md").read_text(encoding="utf-8")
    assert code == 0
    assert "deep depth was refused" in report and "n/a" in report            # depth cells are n/a without Level 2


def test_auth_failure_gives_hint_and_hides_key(tmp_path, capsys):
    trade, data = make_world()
    trade.account_v2.get_account_list.side_effect = FakeServerException("bad key " + KEY, http_status=401)
    code, _, _ = run_main(tmp_path, [], world=(trade, data))
    out = capsys.readouterr().out
    assert code == 1 and "Keys rejected" in out and KEY not in out and "***" in out


def test_shortable_section_without_and_with_a_field(tmp_path):
    code, (trade, data), _ = run_main(tmp_path, [])
    report = (tmp_path / "results" / "webull_sanity.md").read_text(encoding="utf-8")
    assert "NO short / borrow / locate field" in report and "name, status, symbol" in report
    data.instrument.list_instruments.return_value = FakeResponse([{"symbol": "RRR", "shortable": "Y"}])
    run_main(tmp_path, [], world=(trade, data))
    report = (tmp_path / "results" / "webull_sanity.md").read_text(encoding="utf-8")
    assert "'shortable': 'Y'" in report


def test_explain_error():
    sdk = SimpleNamespace(ClientException=FakeClientException)
    assert "2FA" in ws.explain_error(sdk, FakeClientException("ERROR_CHECK_TOKEN pending"))
    assert "device" in ws.explain_error(sdk, FakeServerException("x", error_code="NO_AVAILABLE_DEVICE"))
    assert "subscription" in ws.explain_error(sdk, FakeServerException("x", http_status=403))
    assert "Rate limit" in ws.explain_error(sdk, FakeServerException("x", http_status=429))
    assert ws.explain_error(sdk, FakeServerException("x", http_status=500)) == ""


# ----------------------------------------------------------------------------------------------- --test-order
def test_test_order_allowed_truth_table():
    assert ws.test_order_allowed(True, False)[0] is True        # sandbox: fine
    assert ws.test_order_allowed(True, True)[0] is True
    assert ws.test_order_allowed(False, True)[0] is True        # real money only with the extra flag
    allowed, why = ws.test_order_allowed(False, False)
    assert allowed is False and "REFUSED" in why and "--i-understand-real-money" in why


def test_build_test_order_is_one_share_far_below_market():
    order = ws.build_test_order(30.00)
    assert order["symbol"] == "MGM" and order["side"] == "BUY" and order["quantity"] == "1"
    assert order["order_type"] == "LIMIT" and order["time_in_force"] == "DAY" and order["instrument_type"] == "EQUITY"
    assert float(order["limit_price"]) == 15.00                 # 50% of the market, far below it
    assert len(order["client_order_id"]) <= 32 and order["client_order_id"].isalnum()
    assert ws.build_test_order(30.0)["client_order_id"] != order["client_order_id"]
    for bad in (None, 0, 0.5):                                  # no price, or too cheap to be safe
        with pytest.raises(ValueError):
            ws.build_test_order(bad)


def test_test_order_refused_on_real_money_without_flag(tmp_path, capsys):
    trade, data = make_world()
    sdk, seen = make_sdk(trade, data)
    code = ws.main(["--test-order"], env_path=write_env(tmp_path, FULL_ENV), sdk_loader=never_loaded,
                   results_dir=tmp_path / "results")
    out = capsys.readouterr().out
    assert code == 2 and "REFUSED" in out
    assert "args" not in seen                                   # never connected
    trade.order_v3.place_order.assert_not_called()


def test_test_order_in_sandbox_places_one_order_then_cancels_it(tmp_path, capsys):
    code, (trade, data), seen = run_main(tmp_path, ["--test-order", "--sandbox"])
    out = capsys.readouterr().out
    assert code == 0
    assert seen["endpoints"] == [("us", ws.SANDBOX_HOST)]       # connected to the test environment
    assert trade.order_v3.place_order.call_count == 1           # exactly ONE order, ever
    account_id, orders = trade.order_v3.place_order.call_args[0]
    assert account_id == ACCOUNT and len(orders) == 1
    order = orders[0]
    assert (order["symbol"], order["side"], order["quantity"], order["order_type"]) == ("MGM", "BUY", "1", "LIMIT")
    assert float(order["limit_price"]) < 0.6 * 30.00            # far below the 30.00 bid
    trade.order_v3.cancel_order.assert_called_once_with(ACCOUNT, order["client_order_id"])
    assert "order_id = O1" in out and order["client_order_id"] in out and "CANCEL RESULT" in out
    assert (tmp_path / "results" / "webull_test_order.md").exists()
    assert not (tmp_path / "results" / "webull_sanity.md").exists()            # no read-only report in this mode
    for secret in (KEY, SECRET, WID, ACCOUNT):
        assert secret not in out


def test_test_order_sandbox_from_env_file(tmp_path):
    code, (trade, _), seen = run_main(tmp_path, ["--test-order"], env_text=FULL_ENV + "WEBULL_ENV=sandbox\n")
    assert code == 0 and trade.order_v3.place_order.call_count == 1 and seen["endpoints"][0][1] == ws.SANDBOX_HOST


def test_test_order_on_real_money_needs_the_flag(tmp_path, capsys):
    code, (trade, _), seen = run_main(tmp_path, ["--test-order", "--i-understand-real-money"])
    out = capsys.readouterr().out
    assert code == 0 and seen["endpoints"] == []                # production host
    assert "REAL-money" in out and trade.order_v3.place_order.call_count == 1
    trade.order_v3.cancel_order.assert_called_once()


def test_test_order_cancel_failure_tells_owner_to_cancel_by_hand(tmp_path, capsys):
    trade, data = make_world()
    trade.order_v3.cancel_order.side_effect = FakeServerException("boom", http_status=500)
    code, _, _ = run_main(tmp_path, ["--test-order", "--sandbox"], world=(trade, data))
    out = capsys.readouterr().out
    assert code == 1 and trade.order_v3.cancel_order.call_count == 2          # one retry, then give up loudly
    assert "Cancel it by hand" in out and "MGM" in out


def test_test_order_place_failure_leaves_nothing_open(tmp_path, capsys):
    trade, data = make_world()
    trade.order_v3.place_order.side_effect = FakeServerException("rejected", http_status=417)
    code, _, _ = run_main(tmp_path, ["--test-order", "--sandbox"], world=(trade, data))
    out = capsys.readouterr().out
    assert code == 1 and "PLACE FAILED" in out
    trade.order_v3.cancel_order.assert_not_called()


def test_test_order_with_several_accounts_needs_account_id(tmp_path, capsys):
    accounts = [{"account_id": "AAAA1111"}, {"account_id": "BBBB2222"}]
    trade, data = make_world(accounts)
    code, _, _ = run_main(tmp_path, ["--test-order", "--sandbox"], world=(trade, data))
    assert code == 1 and "WEBULL_ACCOUNT_ID" in capsys.readouterr().out
    trade.order_v3.place_order.assert_not_called()
    code, _, _ = run_main(tmp_path, ["--test-order", "--sandbox"], env_text=FULL_ENV + "WEBULL_ACCOUNT_ID=BBBB2222\n",
                          world=(trade, data))
    assert code == 0 and trade.order_v3.place_order.call_args[0][0] == "BBBB2222"
