# Bot demo: replay 2024 on real prices, then read the result

This page shows you how to **watch the trading bot trade a whole year** (2024) with real prices, real fees,
real positions and a real profit-and-loss line, and how to read what it prints. Everything below is
copy-paste into Windows PowerShell. The numbers quoted are from the run saved in `results/bot/replay/`.

**What is switched on and what is locked (decision D37):**

| Mode | Command | Today |
|---|---|---|
| **replay** (the demo) | `python -m src.bot.run_bot --mode replay --start 2024-01-01 --end 2024-12-31` | **works**: replays the 2024 development year day by day, as if live |
| **paper** on today's date (any date after 2024-12-31) | `python -m src.bot.run_bot --mode paper` | **LOCKED**: prints a "LOCKED" banner, computes no signal, sends no order, writes nothing |
| **paper** on a past development date | `... --mode paper --now "2024-02-21 17:00" --out-dir results\bot\paper_demo` | works, as a one-day illustration (section 8) |
| **live** | `... --mode live --i-understand-real-money` | **refuses**: needs Webull keys that this project never sets, and even then it is only a stub (section 8) |

Why locked: 2025-01 to 2026-09 is the held-out test period. You said to only touch it "when we're ready for
an actual paper trade", so the bot never computes a signal there until you say so (D20, D37 in
`docs/DECISIONS.md`).

---

## 1. Run the replay

Open **Windows PowerShell**, then paste:

```powershell
cd "C:\Users\ftc16\Downloads\backtesting for casino jets"
python -m src.bot.run_bot --mode replay --start 2024-01-01 --end 2024-12-31
```

It takes about **2 minutes** on this laptop (100 to 145 seconds in our runs) and stays under 1 GB of memory;
the project's memory guard would stop it with a `MemoryError` before it could hurt the machine. You will see:

1. `replaying 2024-01 ...` one line per month while it runs.
2. A header: window, start capital, the cost model, the risk limits.
3. **One block for every day the bot placed an order** (31 of the 252 sessions): the live signals, the orders
   with the fee split, the positions at the close and the account line (section 3 explains each part).
   Add `--all-days` to also get a one-line summary for the quiet days.
4. **The result block** (section 4) and the **parity check** against the backtest (section 5).
5. The list of files it wrote.

Then open the results:

```powershell
Start-Process "results\bot\replay\replay_report.html"     # charts + tables (needs internet for the chart library)
notepad "results\bot\replay\daily_report.txt"             # every one of the 252 sessions, in words
Start-Process "results\bot\replay\paper_ledger_fills.csv" # the order blotter, opens in Excel
```

Git Bash users: the `python ...` line is identical; use `cd "/c/Users/ftc16/Downloads/backtesting for casino jets"`
and `start results/bot/replay/replay_report.html`.

Optional switches: `--out-dir some\folder` writes the files somewhere else (the replay never touches your
paper ledger); `--all-days` prints the quiet days too.

---

## 2. What it wrote (`results\bot\replay\`)

| File | What it is |
|---|---|
| `replay_report.html` | The report: KPI cards, cumulative P&L, drawdown, exposure, cumulative costs, monthly P&L, every signal, every fill, and the parity tables |
| `daily_report.txt` | The daily report for all 252 sessions: signals, orders, positions, account |
| `paper_ledger_fills.csv` | **The ledger's order blotter**: one row per symbol per moment, with price, shares and the fee split |
| `paper_ledger_account.csv` | **The account, one row per session**: cash, equity, P&L, fees, exposure, drawdown |
| `paper_ledger_positions_history.csv` | The positions held at every close |
| `paper_ledger_positions.csv` | The final book (flat at the end of 2024) |
| `replay_trades.csv` | One row per signal: sleeve, month, z, weight, entry and exit day, what the backtest engine did with it |
| `reconciliation_by_leg.csv` | Engine vs ledger for every leg of every trade (section 5) |
| `replay_summary.json` / `replay_summary.txt` | The headline numbers and the parity verdict, for machines / for people |

---

## 3. How to read the output

Here is the day with the most exposure, 2024-04-23, exactly as the bot printed it:

```
2024-04-23 Tue
  Live signals:
    sleeve signal_month     z weight     enters      exits                    status
         A      2024-03 -2.34 -2.000 2024-04-23 2024-04-26 enters today (09:30 open)
         B      2024-03 -1.71 -1.711 2024-04-01 2024-04-26                      held
  Orders (open call = 09:30 entry price, close call = that session's close):
     time symbol  side  shares   price notional commission spread   impact fee_total priced_by
    09:40    BYD   BUY +15,691 63.7300  999,987     100.00 300.00 1,356.18  1,756.18        1m
    09:30    MGM SHORT -23,532 42.4950 -999,992     100.00 126.06   981.63  1,207.69        1m
    09:30    RRR   BUY +16,986 58.8700  999,966     100.00 299.99 2,594.35  2,994.34        1m
    09:30   WYNN SHORT -10,212 97.9200 -999,959     100.00 158.95   909.75  1,168.70        1m
  Positions at the close:
    symbol  shares avg_cost   close market_value unrealized
       BYD +28,302  65.4900 63.6000    1,800,007    -53,492
       MGM -41,579  44.7889 42.8500   -1,781,660     80,618
       RRR +31,066  59.9555 58.9300    1,830,719    -31,859
      WYNN -18,518 101.6273 98.8200   -1,829,949     51,985
  Account at the close:
    cash $10,013,154 | equity $10,032,271 | net P&L after costs +$32,271
    realized +$27,256 | unrealized +$47,252 | fees to date $41,012 | borrow $1,751 | dividends +$527
    exposure: gross $7,242,335 (7.24x base) | long $3,630,727 | short $3,611,609 | net +$19,118 | drawdown -0.49%
```

**Live signals.** The three sleeves ("strategies") are *A = crowd* (Las Vegas private-jet traffic vs the rest
of the country, FAA OPSNET [3]), *B = whales* (long-range jets, FAA TFMSC [4]) and *C = hold-luck reversal*
(Strip baccarat luck, Nevada Gaming Control Board [5]). `z` is how unusual the month was; `weight` is the size
(`z` capped at plus or minus 2; sleeve C is plus or minus 1). A negative weight means *short* the casinos
(MGM, WYNN) and *buy* the hedge (RRR, BYD), dollar for dollar. `enters` / `exits` are the trade's first and
last day; `status` says what is happening today.

**Orders.** One row per stock.

* `side`: `BUY` and `SELL` open and close longs; `SHORT` and `COVER` open and close shorts. In the CSV and the
  HTML table you will also see `SELL+SHORT` and `COVER+BUY`: one *net* order that closes the old position and
  opens the opposite one in a single go. The daily report lists those as two rows because a real broker needs
  a sale and a short sale.
* `shares`: plus means bought, minus means sold or shorted. `notional` is shares times price.
* `price` and `priced_by`: `1m` is the open of the first 1-minute bar at or after 09:30 (Databento [1]; here
  BYD's first bar was 09:40); `close` is that day's closing price (Yahoo Finance daily data [2]; early-close
  days end at 13:00 [6]); `daily_open` would be a fallback when no minute bar exists within 30 minutes, and
  `quote` is the last printed close, used only by paper mode.
* **Fee split.** `commission` is 1 basis point (0.01%) of the notional. `spread` is the half bid-ask spread:
  1.26 bp for MGM and 1.59 bp for WYNN (measured from Databento quotes on 20 days, decision D7), 3 bp for
  RRR and BYD. `impact` is the price you move by trading: 0.7 times the stock's daily volatility times
  the square root of (order size / average daily dollar volume), the square-root impact law [7]. `fee_total` is
  the three added up. Thin stocks cost more: RRR's impact above is 26 bp, MGM's 10 bp.

**Positions.** `avg_cost` is the average price paid (moving average); `unrealized` is what the position would
make or lose if closed at today's `close`. Shorts show minus shares and minus market value.

**Account.**

* `equity = cash + value of longs - value of shorts`. It starts at $10,000,000.
* **`net P&L after costs = equity - $10,000,000 = realized + unrealized - fees - borrow + dividends.`** Every
  number in this line is after every cost.
* `realized` is locked-in profit on closed trades; `unrealized` is the paper profit on open ones.
* `fees to date` is the running sum of `fee_total`. `borrow` is the cost of being short: 0.5% a year on the
  short value, charged per calendar day. `dividends` are cash: a long receives them, **a short pays them**.
* `exposure`: `gross = longs + |shorts|`, `net = longs - |shorts|` (near zero, because each trade is
  dollar-neutral), `x base` divides by the $1,000,000 base notional. `drawdown` is how far equity is below its
  highest point so far.

---

## 4. What 2024 looked like

Window 2024-01-02 (the first session; Jan 1 is a holiday) to 2024-12-31, 252 sessions, $10,000,000 start,
$1,000,000 per side at weight 1:

| | 2024 replay |
|---|---|
| **Net P&L after all costs** | **+$23,913** (+0.24% of start capital) |
| Trading P&L before costs | +$183,808 |
| Fees | $142,085 = commission $8,262 + half-spread $18,254 + market impact $115,569 |
| Borrow on shorts | $5,853 |
| Dividends | -$11,956 (the shorts pay) |
| Max drawdown | -5.35% (-$540,223) |
| Peak gross exposure | 7.24x base notional (2024-04-23 to 04-25) |
| Activity | 27 trades (A 11, B 11, C 5), none skipped; 152 net fills, 100 on 1-minute bars and 52 at the close |
| Sharpe of daily equity changes | 0.07 (one year of data; a demonstration, not evidence) |

Read it with these five points in mind:

1. **Costs are the story.** The bot made $183,808 before costs and gave back $159,894 of it (87%): fees
   $142,085 (77%), dividends paid on the shorts $11,956, borrow $5,853. Market impact is $115,569 of the fees,
   two thirds of it on the two thinly traded hedge stocks (RRR 25 bp and BYD 14 bp per trade, against 10 bp for
   MGM and 8 bp for WYNN). That is the capacity problem the thesis discusses.
2. **One day did the damage.** On 2024-04-26 BYD closed -15.4% and RRR -8.6%. The book was long both (they
   are the hedge when the weight is negative), so the account lost $389,521 in one session; the drawdown low
   is 2024-07-23 (equity $9,558,707, -5.35% from the 2024-04-24 peak). Nothing was wrong with the bot: this is
   the data. (We did not research why those stocks fell.)
3. **The bot is cheaper than the backtest, because it nets.** The bot holds *one* position per stock. When
   two sleeves trade the same stock at the same moment their orders net into one. If they point in opposite
   directions most of the two cancel and only the small remainder pays costs (market impact grows faster than
   size, so that saves a lot); if they point the same way the combined order costs a little more than the two
   apart. In 2024 the opposite case dominated: the bot paid $17,446 less in fees and $1,673 less in borrow
   than the same trades booked one by one. **Do not quote $23,913 as the strategy's backtest result**: the
   per-trade backtest books say +$5,407 (ledger) and +$4,452 (engine) for the same window. Section 5 shows the
   bridge line by line.
4. **The first day is busy on purpose.** Sleeve C's trade from the 2023-12-28 signal is still open on
   2024-01-02. A bot started that morning would see it and buy it at the open, so the replay does too (it is
   marked `carried in` in the report). The backtest bought it on 2023-12-29, so the first days differ
   slightly: -$612 of trading P&L, shown in the bridge.
5. **The book is flat from 2024-12-05.** A trade that would still be open on 2025-01-01 belongs to the
   held-out period, so the sleeves do not build it (decision D20).

---

## 5. Does the bot reproduce the backtest? (the parity check)

The point of a replay is to prove the live mechanism does exactly what the backtest assumed. After the
2024 loop the program builds the *official* backtest for the same trades (`src.lib.engine.run_trades`, then the
share-level ledger `src.lib.ledger.build_ledger`) and compares:

| Check | Result for 2024 |
|---|---|
| Every fill: time, symbol, shares and price (backtest fills netted per stock and moment, as the bot does) | **identical**: all 152 bot fills match one for one (the backtest books 212 per-trade fills in the window) |
| Holdings at the end of every one of the 252 sessions | **identical** |
| Bot P&L vs the netted accounting of the backtest's fills | **gap $0.0000** (4.7e-8) |
| Verdict | **PASS** |

The program exits with an error code if any check fails, so a look-ahead bug (the replay seeing something the
backtest timing would not allow) cannot hide.

**Engine vs ledger.** The engine works in continuous dollars; the ledger buys whole shares and books cash
dividends. For the 27 trades that closed in 2024 the engine says -$2,102 and the ledger -$1,147: a gap of
**+$955 (0.95 bp of capital)**, which splits exactly (unexplained: 1e-10) into:

| Part | Amount | Why |
|---|---|---|
| Whole-share rounding | -$27 | $3,204 of target dollars could not be spent (108 legs, about $30 each) |
| Fees and borrow on real instead of target notionals | +$89 | the ledger charges the exit fee on the true exit value |
| Cash dividends vs adjusted prices | +$893 | the engine marks with adjusted closes (dividend reinvested), the ledger books the cash |

The legs re-add to the engine's own per-trade P&L and to the ledger's own fills to within 1e-9 dollars
(`reconciliation_by_leg.csv`). Be aware that the gap is mostly the dividend convention, not share rounding:
the engine treats a dividend as reinvested on the ex-date, the ledger books it as cash and keeps the share
count, and the two differ by the dividend times the price move that follows it (largest for RRR and BYD, whose
regular dividends fell in months when they moved 4 to 13%).

Whole-share rounding is tiny in every period (-$88 over all 163 trades of the 2017-2024 development sample). The
fee base is not: over those 163 trades the ledger ends $14,485 below the engine (-14.5 bp of capital). That is
-$16,269 because the ledger charges the exit fee on what the position is *worth on exit day* while the engine
charges it on the entry notional (a leg that moved a lot changes that fee a lot; about two thirds of the total
comes from the 20 most-moved legs, such as the January 2019 rally and the March 2020 crash), and +$1,872 from the
dividend convention. 2024 is quiet for the fee term (+$89).

**Ledger vs bot** (same window, Jan 2 to Dec 31):

| Line | Backtest ledger | Bot replay | Bot minus ledger |
|---|---|---|---|
| Trading P&L (realized + unrealized) | +$184,420 | +$183,808 | -$612 (the carried-in trade) |
| Fees | $159,531 | $142,085 | -$17,446 (netting) |
| Borrow | $7,526 | $5,853 | -$1,673 (netting) |
| Dividends | -$11,956 | -$11,956 | $0 |
| **Net P&L after costs** | **+$5,407** | **+$23,913** | **+$18,507** |

To re-run the proof as tests: `python -m pytest tests/test_ledger_bot_demo.py -q` (about 40 seconds, includes
a short replay on the real price files; the older `tests/test_ledger_bot.py` and
`tests/test_ledger_bot_review.py` take about 10 minutes).

---

## 6. Reset the ledger

* **The replay needs no reset.** Every run starts from an empty book and overwrites its own files. To clear the
  folder anyway: `Remove-Item -Recurse "results\bot\replay"`.
* **The paper ledger** lives in `results\bot\paper_ledger_fills.csv`, `paper_ledger_account.csv` and
  `paper_ledger_positions.csv`. It is empty today (nothing is allowed to write to it while paper mode is
  locked). To wipe a paper ledger later: `Remove-Item "results\bot\paper_ledger_*.csv"`. A throw-away demo
  ledger (`--out-dir results\bot\paper_demo`) is removed with `Remove-Item -Recurse "results\bot\paper_demo"`.

---

## 7. The risk limits, one by one

They are enforced by **paper** mode before it sends an order. A replay does **not** enforce them (the backtest
has none, and the replay's job is to copy the backtest) but prints them and counts the days they would have bitten.

| Limit | Default | What it does | Change it |
|---|---|---|---|
| Max gross exposure | **4x** base notional ($4,000,000) | If the planned book (sum of the absolute value of every stock's net position) is above it, every order that would *add* risk is refused. Orders that reduce risk always go through | `--max-gross-mult 6` |
| Per-name cap | **2x** ($2,000,000) | Refuses an order that would take one stock's position above it | `--per-name-cap-mult 3` |
| Stale data | **3 sessions** | If some stock has no close in the last 3 completed sessions, no new entries (exits still allowed) | not a flag |
| Daily loss kill-switch | -5% of base notional | **Not enforced**: a placeholder for a future variant | - |

In the 2024 replay the gross exposure was above 4x on **18 sessions**: 2024-04-23 to 04-25 (peak 7.24x), 08-21 to
08-28 (peak 5.28x) and 11-21 to 12-04 (peak 4.61x), each time because sleeve A entered while sleeve B was already
open in the same direction. Paper mode would have refused those three sleeve-A entries unless you raised the limit; you can
see its message with the one-day illustration in section 8:

```
Risk checks: planned gross exposure 7,420,882 vs limit 4x base notional = 4,000,000; per-name cap 2x = 2,000,000
  -> gross exposure 7,420,882 exceeds 4.0x base notional (4,000,000)
  (orders that would raise exposure past a limit were NOT sent; ...)
```

---

## 8. Paper and live: locked until you are ready for real paper trading

* **`--mode paper` today** prints `PAPER / LIVE MODES ARE LOCKED`, explains why and stops. It builds no signal,
  loads no prices, creates no folder and writes no ledger. The sleeves read the development sample only (through
  2024-12), so on today's date the bot could not have a signal anyway; the lock says it out loud.
* **`--mode live`** checks, before anything else, that you passed `--i-understand-real-money` *and* that the
  `WEBULL_APP_KEY` and `WEBULL_APP_SECRET` environment variables exist; otherwise it prints `REFUSED` and exits
  with code 2. This project never sets either. Even with both it only *plans* the day (no paper broker, no ledger
  is read or written) and then reaches an order-routing stub that raises "not implemented" (exit code 3).
* **A past development date still works**, to show you what one paper day looks like (it writes only to
  the folder you name):

  ```powershell
  python -m src.bot.run_bot --mode paper --now "2024-02-21 17:00" --out-dir "results\bot\paper_demo"
  ```

  Paper mode prices an order at the **last close already printed** and **never at a close that printed before
  the signal behind the order**. Sleeve A's signal for 2024-02-21 became public at 17:00 on 2024-02-20, so a run at
  `10:00` on the 21st holds the order back ("waiting for the first close at/after it") and the `17:00` run fills
  it at that day's close. Run both with the same `--out-dir` to see it.
* **How it will be unlocked:** by you saying you are ready (D37). The AI session then lifts both layers on purpose
  (the `RUN_HOLDOUT=1` switch in `src/config.py` and feeding the post-2024 months to the signal builders) and
  starts a fresh paper ledger that day. Nothing to do now.

---

## 9. If something looks wrong

| You see | Meaning / fix |
|---|---|
| `No module named src` | You are not in the project folder. `cd "C:\Users\ftc16\Downloads\backtesting for casino jets"` first |
| `MemoryError` | The memory guard stopped it (4 GB cap per Python process). Close other programs and run again |
| `REFUSED: replay window ends ... after the development sample` | `--end` is after 2024-12-31. That period is locked (D20, D37) |
| `LOCKED` | Paper mode on today's date. Expected (section 8) |
| The HTML page has no charts | The chart library (plotly.js) is loaded from the internet; connect and reload. The tables and `daily_report.txt` work offline |
| `PARITY ... FAIL` | A real discrepancy between the bot and the backtest. The output lists the first mismatching fills. Tell the AI session; do not use the numbers |
| It takes much longer than 5 minutes | The 1-minute price files are read from disk on first use; other programs (or another Python job) competing for the CPU slow it down. Let it finish |

---

## References

Accessed 2026-10-03.

[1] Databento, Inc. *Databento historical market data: Nasdaq TotalView-ITCH (`XNAS.ITCH`), 1-minute OHLCV bars and top-of-book quotes.* https://databento.com (used here for the 09:30 entry prices and the measured half-spreads; Nasdaq-venue bars are used for timing only).

[2] Yahoo! Finance, via the open-source `yfinance` Python package (Ran Aroussi). *Daily open, close, adjusted close, volume and dividends for MGM, WYNN, RRR, BYD.* https://finance.yahoo.com/ ; https://github.com/ranaroussi/yfinance

[3] Federal Aviation Administration, Air Traffic Activity System. *OPSNET: Operations Network, Airport Operations Standard Report (LAS, HND, VGT and national).* https://aspm.faa.gov/opsnet/sys/

[4] Federal Aviation Administration, Aviation Performance Metrics. *TFMSC: Traffic Flow Management System Counts, airport report.* https://www.aspm.faa.gov/tfms/sys/Airport.asp

[5] Nevada Gaming Control Board. *Gaming Revenue Information (monthly Strip win, handle and hold).* https://www.gaming.nv.gov/about-us/gaming-revenue-information-gri/

[6] New York Stock Exchange (Intercontinental Exchange). *Holidays and trading hours (early closes at 13:00 ET).* https://www.nyse.com/markets/hours-calendars

[7] Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. and Bouchaud, J.-P. (2011). "Anomalous price impact and the critical nature of liquidity in financial markets." *Physical Review X* 1, 021006, DOI 10.1103/PhysRevX.1.021006 (the publisher's site refuses scripted link checks); preprint: https://arxiv.org/abs/1105.1694

[8] Sharpe, W. F. (1994). "The Sharpe Ratio." *The Journal of Portfolio Management* 21(1), 49-58. https://doi.org/10.3905/jpm.1994.409501

[9] Plotly Technologies Inc. *plotly.js: open-source JavaScript graphing library* (draws the charts in `replay_report.html`). https://plotly.com/javascript/

[10] This project's decision log: `docs/DECISIONS.md` (D3 signal timing, D6 sizing, D7 half-spreads, D19 and D28 fill rules, D20 and D37 development sample and lock), `notes/ENGINE_SPEC.md` (engine and ledger contract) and `docs/engine.md`. Internal records, no URL.

Where the numbers come from: the signals are cited in [3]-[5]; prices in [1], [2] and the calendar in [6]; the cost model's impact term in [7]; the Sharpe figure follows [8]; the charts use [9]; the rules and the trade sizing are in [10].
