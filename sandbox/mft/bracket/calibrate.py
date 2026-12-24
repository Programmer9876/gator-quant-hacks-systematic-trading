"""
calibrate.py -- D61 job 2: turn a score into a probability, then into a half-Kelly trade, then judge it with the D60 scorecard.

QUESTION (owner): "the model says this got x% to do this or points at some number; how do we turn that number into an actual
trade for 1:1: it's a bet it goes here before it goes there".

Run (project root):   python sandbox/mft/bracket/calibrate.py            # everything -> sandbox/mft/bracket/*.csv|parquet|txt
Tests:                python -m pytest -q tests/test_mft_bracket_calibrate.py        (or tests/test_mft_bracket.py)

INPUT   labels.parquet (job 1): one row per entry x k x H, outcome 'target' | 'stop' | 'timeout', gross return, d = k x sigma_h.
        Labels or predictions made with other code or data than today's are refused: run labels.py or src.mft.ml again.
SCORES  s1 = |decayed signal strength z| of the entry's own (source, stock) at the decision minute (src.bot.inventory.decayed_signal,
             default taus, only events with info_ts < decision minute).
        s2 = out-of-fold ML prediction (sandbox/mft/ml/oof_predictions.parquet column pred_ridge_h5: the PRIMARY ridge of the ML study,
             target = 5-session forward return in bp) at the same stock and decision minute, times the trade side (so + means "the
             model agrees with the trade direction"). Only entries with an OOF row have s2 (coverage is reported). ONE model, fixed
             before looking at results, so no extra trials.
WIN     target-first = 1 if the target was touched first; a timeout counts as a win iff its gross return > 0 (stops are losses).
CALIBRATION  isotonic (non-decreasing) regression of WIN on the score, fitted ONLY on entries of years < Y whose exit was before
        1 Jan of Y (so no outcome from the test year, or from a hold running into it, is ever seen); applied to year Y.
        Test years = those with enough entries after the v1 COVID rule: 2022, 2023, 2024 (2020 and 2021 have 50 and 16 entries).
TRADE RULE (D61)  c = round-trip cost as a FRACTION of notional at the planned size (2 x the one-way point-in-time cost of
        src.mft.costs at the decision minute, impact from the point-in-time daily dollar volume). Trade only if p > 0.5 + c / (2 d)
        and d > c. Half-Kelly: x* = p/(d+c) - (1-p)/(d-c); dollars = 0.5 x* x C where C = book capacity =
        sum over the 4 stocks of tier x ADV_W (tier 5 %, W 20: D59 defaults; ADV = consolidated $ volume, mean of the W sessions
        before the entry day), capped at tier x ADV_W of the stock MINUS what the stock already holds in open brackets.
        The planned size and the cost depend on each other: start from a base size (BASE_USD), c at the base -> size -> c at that
        size -> final size (ONE iteration, as in D61).
        Because half-Kelly is a share of the WHOLE book capacity, that second size is often millions of dollars, its impact cost fails
        the hurdle and the trade is dropped instead of made smaller: the registered rule trades large or not at all.
P&L     trade = side x (exit - entry)/entry x size + dividends gone ex while held (a short pays them) - borrow of a short - costs at
        that size (entry leg at the entry bar, exit leg at the exit bar, each with its own point-in-time cost; trades of one stock on
        the same day in the same direction are priced as one order). The bracket levels are not moved on an ex-date. Book daily P&L
        by exit day. D60 scorecard (src/mft/scorecard.py), then Sharpe and drawdown at the end.
EXTRA VARIANTS (added in December 2026 after a review; scorecards_extra_sizing.csv). Each changes ONE thing in the registered rule. They
        are shown next to it, are not in the D60 pick and not in the deflated Sharpe, and are further trials.
        best_size  the size with the highest expected profit after cost (plan_best_size), so a cleared trade is made smaller, not dropped.
        payoff     the registered rule with the distance d in the hurdle and in Kelly multiplied by payoff_ratio() of the training
                   years: a bracket that runs out of time counts as a win or a loss but pays less than d.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (HERE, ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import src  # noqa: E402,F401  (first project import: memory guard)

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import labels  # noqa: E402  (labels.py next to this file)

NY = "America/New_York"
STOCKS = ("MGM", "WYNN", "RRR", "BYD")
SOURCES = ("A", "B_live", "C20", "weekly")
LABELS = HERE / "labels.parquet"
LABELS_2025 = HERE / "labels_test2025.parquet"
OOF = ROOT / "sandbox" / "mft" / "ml" / "oof_predictions.parquet"
SIZING_REPORT = ROOT / "sandbox" / "mft" / "sizing" / "REPORT.md"

OOF_COL = "pred_ridge_h5"
SCORES = ("s1", "s2")
TEST_YEARS = (2022, 2023, 2024)
TIER, ADV_W = 0.05, 20            # D59 defaults (see sizing_setting())
KELLY_FRACTION = 0.5
BASE_USD = 100_000.0              # the base size the first cost is evaluated at
N_ITER = 1                        # one iteration cost -> size -> cost (D61)
MIN_TRADE_USD = 1_000.0           # a position smaller than this is not worth opening
FIXED_USD = 20_000.0              # "fixed small size" comparison (trade every entry, no calibration)
MIN_ADV_PERIODS = 5


# ============================================================================================ pure rules (unit-tested)
def kelly_fraction(p, d, c):
    """Kelly fraction x* = p/(d+c) - (1-p)/(d-c) for a bracket that wins d - c and loses d + c (d = bracket distance and c =
    round-trip cost, both as fractions of the notional). NaN when d <= c (a win would not even pay the cost)."""
    if not (d > c):
        return float("nan")
    return p / (d + c) - (1.0 - p) / (d - c)


def hurdle_p(d, c):
    """Smallest win probability worth trading: p > 0.5 + c/(2d). (1.0 when d <= c: never.)"""
    if not (d > c):
        return 1.0
    return 0.5 + c / (2.0 * d)


def clears_hurdle(p, d, c):
    return bool(d > c and p > hurdle_p(d, c))


def plan_size(p, d, cost_frac_fn, capacity_usd, cap_left_usd, base_usd=BASE_USD, n_iter=N_ITER,
              kelly_fraction_used=KELLY_FRACTION, min_usd=MIN_TRADE_USD):
    """Size one bracket. cost_frac_fn(usd) -> round-trip cost as a fraction of notional at that dollar size.
    Start at base_usd (never above the room left under the stock's cap), evaluate c, apply the hurdle, size = 0.5 x* x capacity
    capped at cap_left; repeat n_iter more times with the cost at the new size. Returns a dict (trade bool, size, c, hurdle,
    kelly, capped, why)."""
    out = dict(trade=False, size=0.0, c=float("nan"), hurdle=float("nan"), kelly=float("nan"), capped=False, why="", cleared=False)
    if not (cap_left_usd >= min_usd):
        out["why"] = "no_room"
        return out
    size = min(base_usd, cap_left_usd)
    for _ in range(n_iter + 1):
        c = float(cost_frac_fn(size))
        out.update(c=c, hurdle=hurdle_p(d, c))
        if not np.isfinite(c):
            out["why"] = "no_cost"
            return out
        if not clears_hurdle(p, d, c):
            out["why"] = "below_hurdle"
            return out
        out["cleared"] = True
        x = kelly_fraction(p, d, c)
        out["kelly"] = x
        want = kelly_fraction_used * x * capacity_usd
        size = min(want, cap_left_usd)
        out["capped"] = bool(want >= cap_left_usd)
    if size < min_usd:
        out["why"] = "too_small"
        return out
    out.update(trade=True, size=float(size), why="traded")
    return out


def plan_best_size(p, d, cost_frac_fn, capacity_usd, cap_left_usd, base_usd=BASE_USD, n_iter=N_ITER,
                   kelly_fraction_used=KELLY_FRACTION, min_usd=MIN_TRADE_USD):
    """EXTRA VARIANT, not the registered rule: the size with the highest expected profit after cost. With square-root impact the round
    trip costs a + b sqrt(S) per dollar, so the expected profit S x (e - b sqrt(S)), e = (2p - 1) d - a, peaks at S = (2e / (3b))^2.
    Capped at half-Kelly (with the cost at that size) x capacity and at the room left. Same arguments and result as plan_size
    (n_iter is not needed)."""
    out = dict(trade=False, size=0.0, c=float("nan"), hurdle=float("nan"), kelly=float("nan"), capped=False, why="", cleared=False)
    if not (cap_left_usd >= min_usd):
        out["why"] = "no_room"
        return out
    c1, c4 = float(cost_frac_fn(base_usd)), float(cost_frac_fn(4.0 * base_usd))      # sqrt(4S) - sqrt(S) = sqrt(S)
    if not (np.isfinite(c1) and np.isfinite(c4)):
        out["why"] = "no_cost"
        return out
    b, a = (c4 - c1) / math.sqrt(base_usd), 2.0 * c1 - c4
    e = (2.0 * p - 1.0) * d - a
    if not e > 0:
        out.update(c=a, hurdle=hurdle_p(d, a), why="below_hurdle")
        return out
    size = min((2.0 * e / (3.0 * b)) ** 2 if b > 0 else math.inf, cap_left_usd)
    c = float(cost_frac_fn(size))
    x = kelly_fraction(p, d, c)
    out.update(c=c, hurdle=hurdle_p(d, c), kelly=x, cleared=True, capped=bool(size >= cap_left_usd))
    size = min(size, kelly_fraction_used * x * capacity_usd)
    if size < min_usd:
        out["why"] = "too_small"
        return out
    out.update(trade=True, size=float(size), why="traded")
    return out


def win_flag(outcome, gross_ret):
    """1 = target first; a timeout is a win iff its gross return is > 0; a stop is a loss."""
    outcome, gross_ret = np.asarray(outcome), np.asarray(gross_ret, float)
    return ((outcome == "target") | ((outcome == "timeout") & (gross_ret > 0))).astype(float)


def fit_isotonic(x, y):
    """Increasing isotonic map score -> win probability in [0, 1]; returns a callable on arrays."""
    from sklearn.isotonic import IsotonicRegression
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    ir = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    ir.fit(x[ok], y[ok])
    return lambda z: ir.predict(np.asarray(z, float))


def train_rows(df, score_col, Y):
    """The rows whose outcome was known before test year Y: entered in an earlier year, closed before 1 Jan Y (ET), with a score."""
    return df[(df["entry_session"].dt.year < Y) & (df["exit_ts"] < pd.Timestamp(f"{Y}-01-01", tz=NY)) & df[score_col].notna()]


def payoff_ratio(rows):
    """The share of d that makes  mean return = (2p - 1) x share x d  true for these brackets: mean((r/d)^2) / mean(|r/d|), r = gross
    return. 1 if every bracket ends at d, less if many run out of time. (With a small drift the mean return of a price path grows with
    its mean squared move, 2p - 1 with its mean absolute move.)"""
    r = (rows["gross_ret"] / rows["d"]).abs()
    return float((r ** 2).mean() / r.mean())


def walk_forward_p(df, score_col, test_years, win_col="win"):
    """Out-of-sample probability for every row of df in test_years. df needs entry_session, exit_ts, win_col and the score.
    For test year Y the map is fitted on rows with entry year < Y AND exit_ts before 1 Jan Y (ET) only.
    Returns Series p (NaN outside test years / without score), a dict year -> (n_train, base_rate), and a Series `support`:
    the number of TRAINING rows whose score is at least as extreme as the test row's, on the nearer side (min of "at least this
    high" and "at least this low"). A small number means the p at that score rests on a handful of past entries."""
    p = pd.Series(np.nan, index=df.index)
    support = pd.Series(np.nan, index=df.index)
    info = {}
    yr = df["entry_session"].dt.year
    for Y in test_years:
        tr = train_rows(df, score_col, Y)
        te = df[(yr == Y) & df[score_col].notna()]
        if len(tr) < 30 or len(te) == 0:
            info[Y] = (len(tr), float("nan"))
            continue
        f = fit_isotonic(tr[score_col], tr[win_col])
        p.loc[te.index] = f(te[score_col].to_numpy())
        srt = np.sort(tr[score_col].to_numpy(float))
        x = te[score_col].to_numpy(float)
        n_ge = len(srt) - np.searchsorted(srt, x, side="left")      # training rows with a score at least this high
        n_le = np.searchsorted(srt, x, side="right")                # ... at least this low
        support.loc[te.index] = np.minimum(n_ge, n_le)
        info[Y] = (len(tr), float(tr[win_col].mean()))
    return p, info, support


# ============================================================================================ data: scores, ADV, costs
def sizing_setting():
    """(tier, W, source note). If the sizing search's REPORT.md names a final setting we would read it; today it does not exist."""
    if SIZING_REPORT.exists():
        txt = SIZING_REPORT.read_text(encoding="utf-8", errors="ignore")
        return TIER, ADV_W, f"REPORT.md exists ({len(txt)} bytes) but its final setting is NOT parsed here -> D59 defaults used"
    return TIER, ADV_W, "sandbox/mft/sizing/REPORT.md not present -> D59 defaults (tier 5%, W 20)"


def consolidated_daily_usd(stock):
    """Same convention as sandbox/mft/sizing/sizing_core.py: Nasdaq-bar $ volume / point-in-time venue share."""
    from src.mft import data
    d = data.daily_bars(stock)
    day_ords = ((d.index - data.EPOCH).days).to_numpy(dtype=np.int64)
    share, _ = data.venue_share_series(stock, day_ords)
    return (d["usd"].astype(float) / share).rename(stock)


def adv_table(W=ADV_W):
    """DataFrame(index = session date, columns = STOCKS): mean $ volume of the W sessions strictly BEFORE the date."""
    cols = []
    for s in STOCKS:
        u = consolidated_daily_usd(s)
        cols.append(u.rolling(W, min_periods=min(W, MIN_ADV_PERIODS)).mean().shift(1).rename(s))
    return pd.concat(cols, axis=1)


def read_labels(path, option=""):
    """The labels saved by labels.py; refused if they were made with other code or data than today's."""
    lab = pd.read_parquet(path)
    if "stamp" not in lab or set(lab.pop("stamp")) != {labels.stamp()}:
        raise RuntimeError(f"{path} was made with other code or data: run  python sandbox/mft/bracket/labels.py{option}")
    return lab


def add_scores(lab):
    """Add s1 (|decayed z| of the entry's own source/stock), s1_agree (decayed sign == trade side) and s2 (side x OOF ridge)."""
    from src.bot import inventory as inv
    from src.mft import events, ml
    ev = events.load_events(variant="hedged", sources=list(SOURCES))
    prep = inv.PreparedEvents(ev)
    ent = lab.drop_duplicates(["event_id", "stock"])[["event_id", "stock", "source", "decision_ts", "side"]].copy()
    z = []
    for r in ent.itertuples(index=False):
        sig = inv.decayed_signal(prep, r.decision_ts)
        z.append(sig.get((r.source, r.stock), 0.0))
    ent["z"] = z
    ent["s1"] = ent["z"].abs()
    ent["s1_agree"] = np.sign(ent["z"]) == ent["side"]
    ml.check_oof(OOF)
    oof = pd.read_parquet(OOF, columns=["ts", "stock", OOF_COL])
    oof["ts"] = pd.to_datetime(oof["ts"], utc=True)
    ent["decision_ts"] = pd.to_datetime(ent["decision_ts"], utc=True)
    ent = ent.merge(oof.rename(columns={"ts": "decision_ts", OOF_COL: "ml_pred"}), on=["decision_ts", "stock"], how="left")
    ent["s2"] = ent["side"] * ent["ml_pred"]
    out = lab.merge(ent[["event_id", "stock", "z", "s1", "s1_agree", "ml_pred", "s2"]], on=["event_id", "stock"], how="left")
    out["win"] = win_flag(out["outcome"], out["gross_ret"])
    return out


class Market:
    """Point-in-time costs and ADV, dividends and short borrow, with small caches."""

    def __init__(self):
        from src.mft import backtest, costs, data
        self.costs, self.data = costs, data
        self.adv = adv_table(ADV_W)
        self.sess = data.sessions()["date"].reset_index(drop=True)
        self.dividends, self.borrow_annual = backtest._dividends(), backtest.BORROW_ANNUAL
        self._dv = {}

    def day_vol(self, stock, ts):
        key = (stock, ny_day(ts))
        if key not in self._dv:
            self._dv[key] = self.data.day_usd_volume_5d(stock, ts)
        return self._dv[key]

    def one_way_frac(self, stock, ts, usd, done=0.0):
        """Cost of trading `usd` at ts, per dollar, after `done` dollars in the same direction earlier that day."""
        return self.costs.cost_bps(stock, ts, float(usd), self.day_vol(stock, ts), float(done)) / 1e4

    def carry_frac(self, stock, side, entry_px, entry_day, exit_day):
        """Cash per dollar of entry notional for holding over night, as in backtest.account: dividends with an ex-date after the entry
        day up to the exit day (a long gets them, a short pays them) minus the borrow of a short."""
        d = self.dividends
        d = d[(d["ticker"] == stock) & (d["date"] > entry_day) & (d["date"] <= exit_day)]
        borrow = self.borrow_annual * (exit_day - entry_day).days / 365.0 if side < 0 else 0.0
        return side * float(d["dividend"].sum()) / entry_px - borrow

    def adv_on(self, date):
        """ADV row (known at the prior close) for a session date; NaN if unknown."""
        d = pd.Timestamp(date).tz_localize(None).normalize() if pd.Timestamp(date).tzinfo else pd.Timestamp(date).normalize()
        if d in self.adv.index:
            return self.adv.loc[d]
        i = self.adv.index.searchsorted(d, side="right") - 1
        return self.adv.iloc[i] if i >= 0 else pd.Series(np.nan, index=STOCKS)


# ============================================================================================ the book
def ny_day(ts):
    """The New York calendar date of a tz-aware timestamp."""
    return ts.tz_convert(NY).tz_localize(None).normalize()


def simulate(df, mkt, p=None, fixed_usd=None, n_iter=N_ITER, tier=TIER, support=None, rule=plan_size, payoff=None):
    """Trade the rows of df (one variant: a single k and H) in entry order.
    Calibrated mode (p given: Series aligned with df): hurdle + half-Kelly + caps as in plan_size, open positions of a stock count
    against its cap. Fixed mode (fixed_usd given): every row trades fixed_usd. Returns a DataFrame of decisions (every row) with
    trade flag, size, costs and net P&L. The cost used to PLAN a trade takes it as the first of its day (exits later that day are not
    known yet); the booked cost knows what was traded before. rule and payoff (Series aligned with df, multiplies d) are for the
    EXTRA VARIANTS."""
    rows = []
    open_pos = {s: [] for s in STOCKS}                       # stock -> list of (exit_ts, size)
    done = {}                                                # (stock, day, direction) -> dollars traded so far
    for r in df.sort_values(["entry_ts", "event_id", "stock"], kind="mergesort").itertuples():
        stock, ets = r.stock, r.entry_ts
        dts = r.decision_ts
        adv = mkt.adv_on(r.entry_session)
        rec = dict(idx=r.Index, event_id=r.event_id, stock=stock, source=r.source, side=r.side, k=r.k, h_kind=r.h_kind,
                   h_sessions=r.h_sessions, entry_ts=ets, exit_ts=r.exit_ts, entry_session=r.entry_session, d=r.d,
                   outcome=r.outcome, gross_ret=r.gross_ret, bars_to_exit=r.bars_to_exit, p=np.nan, c=np.nan,
                   support=np.nan, hurdle=np.nan, kelly=np.nan, capped=False, cleared=False, trade=False, size=0.0, why="", capacity=np.nan, cap_stock=np.nan)
        open_pos[stock] = [(t, s) for (t, s) in open_pos[stock] if t > ets]
        if fixed_usd is not None:
            plan = dict(trade=bool(np.isfinite(mkt.one_way_frac(stock, ets, fixed_usd))), size=float(fixed_usd), c=np.nan, hurdle=np.nan,
                        kelly=np.nan, capped=False, why="traded", cleared=True)
            if not plan["trade"]:
                plan["why"] = "no_cost"
        else:
            pi = p.loc[r.Index]
            rec["p"] = pi
            rec["support"] = float(support.loc[r.Index]) if support is not None else np.nan
            if not np.isfinite(pi) or not np.isfinite(adv).all():
                plan = dict(trade=False, size=0.0, c=np.nan, hurdle=np.nan, kelly=np.nan, capped=False, why="no_p_or_adv", cleared=False)
            else:
                cap_stock = tier * float(adv[stock])
                capacity = tier * float(adv.sum())
                rec.update(capacity=capacity, cap_stock=cap_stock)
                held = sum(s for _, s in open_pos[stock])
                d = r.d if payoff is None else r.d * payoff.loc[r.Index]
                plan = rule(pi, d, lambda usd: 2.0 * mkt.one_way_frac(stock, dts, usd), capacity, cap_stock - held, n_iter=n_iter)
        rec.update({k: plan[k] for k in ("trade", "size", "c", "hurdle", "kelly", "capped", "why", "cleared")})
        if rec["trade"]:
            size = rec["size"]
            exit_usd = size * r.exit_px / r.entry_px
            legs = []
            for ts, usd, direction in ((ets, size, r.side), (r.exit_ts, exit_usd, -r.side)):
                key = (stock, ny_day(ts), direction)
                legs.append(usd * mkt.one_way_frac(stock, ts, usd, done.get(key, 0.0)))
                done[key] = done.get(key, 0.0) + usd
            cin, cout = legs
            carry = size * mkt.carry_frac(stock, r.side, r.entry_px, ny_day(ets), ny_day(r.exit_ts))
            gross = size * r.gross_ret + carry
            rec.update(cost_in=cin, cost_out=cout, cost=cin + cout, carry=carry, gross_pnl=gross, pnl=gross - cin - cout)
            open_pos[stock].append((r.exit_ts, size))
        else:
            rec.update(cost_in=0.0, cost_out=0.0, cost=0.0, carry=0.0, gross_pnl=0.0, pnl=0.0)
        rows.append(rec)
    return pd.DataFrame(rows)


def book_frames(tr, sessions, years=None):
    """lots + daily frames (scorecard input) from the traded rows of simulate(). Daily covers every session of `years`."""
    t = tr[tr["trade"]].copy()
    if len(t):
        t["exit_date"] = t["exit_ts"].dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    lots = pd.DataFrame({"pnl": t["pnl"].to_numpy(), "notional": t["size"].to_numpy(), "hold": t["bars_to_exit"].to_numpy(float),
                         "gross_pnl": t["gross_pnl"].to_numpy(), "exit_date": t["exit_date"].to_numpy() if len(t) else []})
    sess = pd.DatetimeIndex(sessions)
    if years is not None:
        sess = sess[sess.year.isin(list(years))]
    daily = pd.DataFrame({"date": sess, "pnl": 0.0, "pnl_before_costs": 0.0, "cost": 0.0, "gross": 0.0})
    if len(t):
        g = t.groupby("exit_date").agg(pnl=("pnl", "sum"), gp=("gross_pnl", "sum"), cost=("cost", "sum"))
        daily = daily.set_index("date")
        common = g.index.intersection(daily.index)
        daily.loc[common, "pnl"] = g.loc[common, "pnl"]
        daily.loc[common, "pnl_before_costs"] = g.loc[common, "gp"]
        daily.loc[common, "cost"] = g.loc[common, "cost"]
        # gross exposure: size of every bracket open on each session (entry session .. exit session inclusive)
        si = np.searchsorted(sess.values, t["entry_session"].to_numpy(dtype="datetime64[ns]"), side="left")
        ei = np.searchsorted(sess.values, t["exit_date"].to_numpy(dtype="datetime64[ns]"), side="left")
        diff = np.zeros(len(sess) + 1)
        np.add.at(diff, np.clip(si, 0, len(sess)), t["size"].to_numpy())
        np.add.at(diff, np.clip(ei + 1, 0, len(sess)), -t["size"].to_numpy())
        daily["gross"] = np.cumsum(diff)[:len(sess)]
        daily = daily.reset_index()
    return lots, daily


def card_row(label, tr, sessions, years, intended):
    from src.mft import scorecard as sc
    lots, daily = book_frames(tr, sessions, years)
    card = sc.compute_scorecard(lots, daily, intended)
    card["label"] = label
    card["n_entries"] = int(len(tr))
    card["n_traded"] = int(tr["trade"].sum())
    return card


# ============================================================================================ analysis helpers
def auc_and_se(score, win):
    """AUC of score for ranking wins above losses (Mann-Whitney) with the Hanley-McNeil standard error."""
    s, w = np.asarray(score, float), np.asarray(win, float)
    ok = np.isfinite(s) & np.isfinite(w)
    s, w = s[ok], w[ok]
    n1, n0 = int((w == 1).sum()), int((w == 0).sum())
    if n1 < 5 or n0 < 5:
        return float("nan"), float("nan")
    r = pd.Series(s).rank().to_numpy()
    auc = (r[w == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    se = math.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc * auc) + (n0 - 1) * (q2 - auc * auc)) / (n1 * n0))
    return float(auc), float(se)


def reliability(p, win, n_bins=10):
    """10 equal-count bins of the predicted p (ties split by order): mean predicted p, actual hit rate, count."""
    d = pd.DataFrame({"p": np.asarray(p, float), "w": np.asarray(win, float)}).dropna().sort_values("p", kind="mergesort")
    if len(d) < n_bins:
        return pd.DataFrame(columns=["bin", "n", "mean_p", "hit_rate"])
    d["bin"] = np.floor(np.arange(len(d)) * n_bins / len(d)).astype(int) + 1
    return d.groupby("bin").agg(n=("w", "size"), mean_p=("p", "mean"), hit_rate=("w", "mean")).reset_index()


def brier(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


def brier_skill(p, y, ref):
    """1 - Brier(model)/Brier(reference): reference = the TRAINING base rate (p array), > 0 means better than the base rate."""
    b0 = brier(ref, y)
    return float(1.0 - brier(p, y) / b0) if b0 > 0 else float("nan")


def brier_skill_ci(df, n_boot=400, seed=7):
    """Bootstrap 90% interval of the Brier skill, resampling decision DAYS (entries on a day move together)."""
    rng = np.random.default_rng(seed)
    days = df["day"].to_numpy()
    uniq, inv_ = np.unique(days, return_inverse=True)
    # per-day sums of squared errors for the model and the reference
    e1 = np.bincount(inv_, weights=(df["p"].to_numpy() - df["win"].to_numpy()) ** 2, minlength=len(uniq))
    e0 = np.bincount(inv_, weights=(df["p0"].to_numpy() - df["win"].to_numpy()) ** 2, minlength=len(uniq))
    cnt = np.bincount(inv_, minlength=len(uniq)).astype(float)
    out = []
    for _ in range(n_boot):
        j = rng.integers(0, len(uniq), len(uniq))
        b1, b0 = e1[j].sum(), e0[j].sum()
        out.append(1.0 - b1 / b0 if b0 > 0 else np.nan)
    return float(np.nanpercentile(out, 5)), float(np.nanpercentile(out, 95))


def score_buckets(df, score_col, q=5):
    """Quintiles of the score: n, win rate, target-first share among decided (target vs stop), mean gross return."""
    d = df[df[score_col].notna()].copy()
    if len(d) < q * 5:
        return pd.DataFrame()
    d["q"] = pd.qcut(d[score_col].rank(method="first"), q, labels=False) + 1
    dec = d[d["outcome"].isin(["target", "stop"])]
    g = d.groupby("q").agg(n=("win", "size"), score_lo=(score_col, "min"), score_hi=(score_col, "max"), win_rate=("win", "mean"),
                           mean_gross_ret=("gross_ret", "mean"), timeout_share=("outcome", lambda x: (x == "timeout").mean()))
    g["target_first_among_decided"] = dec.groupby("q").apply(lambda x: (x["outcome"] == "target").mean(), include_groups=False)
    return g.reset_index()


def daily_stats_for_dsr(daily):
    from scipy import stats
    x = daily["pnl"].to_numpy(float)
    sd = x.std(ddof=1)
    if len(x) < 3 or sd <= 1e-12:
        return dict(sr_daily=float("nan"), n=len(x), skew=float("nan"), kurt=float("nan"))
    return dict(sr_daily=float(x.mean() / sd), n=int(len(x)), skew=float(stats.skew(x)), kurt=float(stats.kurtosis(x, fisher=False)))


# ============================================================================================ the run
def run(skip_boot=False, log=print):
    t0 = time.time()
    tier, W, sizing_note = sizing_setting()
    log(f"[calibrate] sizing setting: tier {tier:.0%}, W {W}: {sizing_note}")
    lab = read_labels(LABELS)
    lab = add_scores(lab)
    mkt = Market()
    sessions = mkt.sess
    log(f"[calibrate] labels {len(lab)} rows, {lab.drop_duplicates(['event_id', 'stock']).shape[0]} entries; ADV table {mkt.adv.shape}; {time.time() - t0:.0f}s")

    cover = lab.drop_duplicates(["event_id", "stock"]).copy()
    cover["year"] = cover["entry_session"].dt.year
    coverage = cover.groupby("year").agg(entries=("event_id", "size"), s1=("s1", lambda x: x.notna().sum()), s2=("s2", lambda x: x.notna().sum()),
                                         s1_sign_agrees=("s1_agree", "mean"))
    coverage.to_csv(HERE / "score_coverage.csv")

    ks, hs = sorted(lab["k"].unique()), ["3s", "plan"]
    variants = [(s, k, h) for s in SCORES for k in ks for h in hs]
    results, cards, rel_rows, brier_rows, p_rows, trade_frames, daily_frames, sel_rows = {}, [], [], [], [], [], [], []
    extra_cards = []
    oos_all = []
    for (s, k, h) in variants:
        sub = lab[(lab["k"] == k) & (lab["h_kind"] == h)].copy()
        p, info, support = walk_forward_p(sub, s, TEST_YEARS)
        sub["p"] = p
        sub["support"] = support
        te = sub[sub["p"].notna()].copy()
        # base-rate reference: the training base rate of the year (what a model with no score would say)
        te["p0"] = te["entry_session"].dt.year.map({Y: v[1] for Y, v in info.items()})
        te["day"] = te["entry_session"]
        label = f"{s}|k={k}|H={h}"
        # ---- reliability + Brier
        rel = reliability(te["p"], te["win"])
        rel.insert(0, "variant", label)
        rel_rows.append(rel)
        lo, hi = (float("nan"), float("nan")) if skip_boot else brier_skill_ci(te)
        auc, auc_se = auc_and_se(te[s], te["win"])
        brier_rows.append(dict(variant=label, score=s, k=k, H=h, n_oos=len(te), brier=brier(te["p"], te["win"]),
                               brier_ref_base_rate=brier(te["p0"], te["win"]), brier_skill=brier_skill(te["p"], te["win"], te["p0"]),
                               skill_lo90=lo, skill_hi90=hi, oos_hit_rate=te["win"].mean(), train_base_rate_mean=te["p0"].mean(),
                               auc_oos=auc, auc_se=auc_se, p_min=te["p"].min(), p_median=te["p"].median(), p_p95=te["p"].quantile(.95),
                               p_max=te["p"].max(), n_p_gt_half=int((te["p"] > 0.5).sum())))
        # ---- trade
        tr = simulate(te, mkt, p=te["p"], n_iter=N_ITER, tier=tier, support=te["support"])
        tr["variant"], tr["score"] = label, s
        intended = float(te["h_sessions"].mean())
        cards.append({**card_row(label, tr, sessions, TEST_YEARS, 3.0 if h == "3s" else intended), "kind": "calibrated", "score": s,
                      "k": k, "H": h, **{f"dsr_{a}": b for a, b in daily_stats_for_dsr(book_frames(tr, sessions, TEST_YEARS)[1]).items()}})
        # ---- the extra sizing variants next to it (module docstring)
        ratio = {Y: payoff_ratio(train_rows(sub, s, Y)) for Y in TEST_YEARS}
        for what, kw in (("registered", {}), ("best_size", {"rule": plan_best_size}), ("payoff", {"payoff": te["entry_session"].dt.year.map(ratio)})):
            tx = simulate(te, mkt, p=te["p"], n_iter=N_ITER, tier=tier, support=te["support"], **kw) if kw else tr
            extra_cards.append({"sizing": what, **card_row(label, tx, sessions, TEST_YEARS, 3.0 if h == "3s" else intended),
                                "n_cleared": int(tx["cleared"].sum()), "median_size_usd": float(tx.loc[tx["trade"], "size"].median())})
        # selection effect: the entries the rule chose, traded at the SAME small fixed size as the baseline (is the choice informative,
        # separate from the huge sizes?), and a permutation test of their gross return against random draws of the same count
        chosen = te.loc[tr.loc[tr["trade"], "idx"].to_numpy()] if tr["trade"].any() else te.iloc[:0]
        sel = dict(variant=label, n_chosen=len(chosen))
        if len(chosen) >= 5:
            fx = simulate(chosen, mkt, fixed_usd=FIXED_USD)
            sel.update(chosen_fixed20k_bps=float(fx["pnl"].sum() / fx["size"].sum() * 1e4), chosen_gross_ret_mean_pct=float(chosen["gross_ret"].mean() * 100),
                       chosen_win_rate=float(chosen["win"].mean()), all_win_rate=float(te["win"].mean()),
                       chosen_r_mult_mean=float(chosen["r_mult"].mean()), all_r_mult_mean=float(te["r_mult"].mean()))
            rng = np.random.default_rng(11)
            allr = te["r_mult"].to_numpy()
            draws = np.array([rng.choice(allr, len(chosen), replace=False).mean() for _ in range(5000)])
            sel["perm_p_r_mult"] = float((draws >= chosen["r_mult"].mean()).mean())
            sel["chosen_stocks"] = ",".join(f"{a}:{b}" for a, b in chosen["stock"].value_counts().items())
        sel_rows.append(sel)
        trade_frames.append(tr)
        p_rows.append(tr[["variant", "p", "support", "hurdle", "c", "d", "trade", "cleared", "why", "capped", "kelly", "size", "cap_stock", "capacity"]])
        oos_all.append(te[["event_id", "stock", "source", "k", "h_kind", "p", s]].assign(variant=label, score_value=te[s]).drop(columns=[s]))
        log(f"[calibrate] {label}: OOS n={len(te)}, traded={int(tr['trade'].sum())}, net ${tr['pnl'].sum():,.0f}  {time.time() - t0:.0f}s")

    # ---- baseline: same brackets, fixed small size, every entry, no calibration (same OOS years and all dev years)
    base_cards = []
    for k in ks:
        for h in hs:
            sub = lab[(lab["k"] == k) & (lab["h_kind"] == h)].drop_duplicates(["event_id", "stock"]).copy()
            for tag, yrs in (("oos2022-24", TEST_YEARS), ("dev2018-24", tuple(range(2018, 2025)))):
                s_ = sub[sub["entry_session"].dt.year.isin(yrs)]
                tr = simulate(s_, mkt, fixed_usd=FIXED_USD)
                label = f"fixed${FIXED_USD:,.0f}|k={k}|H={h}|{tag}"
                tr["variant"] = label
                intended = 3.0 if h == "3s" else float(s_["h_sessions"].mean())
                c = card_row(label, tr, sessions, yrs, intended)
                c.update(kind="fixed_all_entries", score="none", k=k, H=h, years_tag=tag)
                base_cards.append(c)
                if tag == "oos2022-24":
                    trade_frames.append(tr.assign(score="none"))
    cards_df = pd.DataFrame(cards)
    base_df = pd.DataFrame(base_cards)

    # ---- the scorecard comparison rule + DSR
    from src.lib import overfit
    from src.mft import scorecard as sc
    pick = sc.pick_setting(cards_df)
    srs = cards_df["dsr_sr_daily"].fillna(0.0).to_numpy()            # a variant with no trades has Sharpe 0 (counted as a trial)
    best_i = int(np.nanargmax(np.where(cards_df["dsr_sr_daily"].notna(), cards_df["dsr_sr_daily"], -np.inf)))
    b = cards_df.iloc[best_i]
    # the variance of unlike trials counts only up to that of a skill-less Sharpe (as in src/mft/walkforward.dsr_block)
    dsr, dsr_uncapped = (overfit.deflated_sharpe_ratio(sr=float(b["dsr_sr_daily"] * math.sqrt(252)), n_obs=int(b["dsr_n"]), skew=float(b["dsr_skew"]),
                                                       kurt=float(b["dsr_kurt"]), trial_srs=srs * math.sqrt(252), periods_per_year=252,
                                                       cap_trial_variance=cap) for cap in (True, False))
    dsr_info = dict(best_variant_by_sharpe=b["label"], best_sharpe_annual=float(b["dsr_sr_daily"] * math.sqrt(252)), n_trials=int(len(variants)),
                    dsr=float(dsr.dsr), dsr_uncapped=float(dsr_uncapped.dsr), sr0_daily=float(dsr.sr0), var_trial_sr_daily=float(dsr.variance_sr))

    # ---- outputs
    rel_df = pd.concat(rel_rows, ignore_index=True)
    brier_df = pd.DataFrame(brier_rows)
    trades_df = pd.concat(trade_frames, ignore_index=True)
    probs_df = pd.concat(p_rows, ignore_index=True)
    cards_df.to_csv(HERE / "scorecards_calibrated.csv", index=False)
    base_df.to_csv(HERE / "scorecards_fixed_size.csv", index=False)
    pd.DataFrame(extra_cards).to_csv(HERE / "scorecards_extra_sizing.csv", index=False)
    rel_df.to_csv(HERE / "reliability.csv", index=False)
    brier_df.to_csv(HERE / "brier.csv", index=False)
    trades_df.to_parquet(HERE / "trades_oos.parquet", index=False)
    probs_df.to_parquet(HERE / "decisions_oos.parquet", index=False)
    pd.Series({**pick["pick"], "pick_old_se": pick["pick_old_se"]}).to_csv(HERE / "scorecard_pick.csv")   # pick_old_se: see scorecard.py
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(HERE / "selection_effect.csv", index=False)

    # ---- does a higher score mean a higher chance? (all dev years, and OOS years)
    sb = []
    for s in SCORES:
        for k in ks:
            for h in hs:
                sub = lab[(lab["k"] == k) & (lab["h_kind"] == h)]
                for tag, yrs in (("dev_all", range(2018, 2025)), ("oos2022-24", TEST_YEARS)):
                    d = sub[sub["entry_session"].dt.year.isin(list(yrs)) & sub[s].notna()]
                    if len(d) < 50:
                        continue
                    auc, se = auc_and_se(d[s], d["win"])
                    from scipy.stats import spearmanr
                    rho, pv = spearmanr(d[s], d["win"])
                    g = score_buckets(d, s)
                    g.insert(0, "span", tag); g.insert(0, "H", h); g.insert(0, "k", k); g.insert(0, "score", s)
                    g["n_all"] = len(d); g["auc"] = auc; g["auc_se"] = se; g["spearman"] = rho; g["spearman_p"] = pv
                    sb.append(g)
    sb_df = pd.concat(sb, ignore_index=True)
    sb_df.to_csv(HERE / "score_vs_hit.csv", index=False)

    # ---- hurdle summary per variant: how many clear it
    hs_rows = []
    for lbl, g in probs_df.groupby("variant", sort=False):
        c0 = g["c"].dropna()
        hs_rows.append(dict(variant=lbl, n_oos=len(g), n_p_gt_half=int((g["p"] > 0.5).sum()), n_clear_hurdle=int(g["cleared"].sum()),
                            n_traded=int(g["trade"].sum()), n_capped=int(g.loc[g["trade"], "capped"].sum()),
                            median_hurdle_p=float(g["hurdle"].median()), p10_hurdle=float(g["hurdle"].quantile(.1)), max_p=float(g["p"].max()),
                            median_cost_roundtrip_bps=float(c0.median() * 1e4) if len(c0) else float("nan"),
                            median_d_pct=float(g["d"].median() * 100), median_size_usd=float(g.loc[g["trade"], "size"].median()) if g["trade"].any() else float("nan"),
                            median_kelly_half_x_capacity_over_cap=float(((0.5 * g["kelly"] * g["capacity"]) / g["cap_stock"]).median()) if g["kelly"].notna().any() else float("nan"),
                            why_counts=";".join(f"{a}={b}" for a, b in g["why"].value_counts().items())))
    hs_df = pd.DataFrame(hs_rows)
    hs_df.to_csv(HERE / "hurdle_summary.csv", index=False)

    (HERE / "dsr.json").write_text(pd.Series(dsr_info).to_json(indent=1))
    log(f"[calibrate] done {time.time() - t0:.0f}s")
    return dict(sel=sel_df, lab=lab, cards=cards_df, base=base_df, brier=brier_df, rel=rel_df, sb=sb_df, hurdle=hs_df, pick=pick, dsr=dsr_info,
                coverage=coverage, trades=trades_df, mkt=mkt, sizing_note=sizing_note)


# ============================================================================================ one-time 2025-26 description
def describe_2025(res, log=print):
    """Primary setting (k=1, H=3 sessions, s1), isotonic fitted on ALL dev entries whose exit was before 2025-01-01."""
    mkt = res["mkt"]
    dev = res["lab"]
    dev = dev[(dev["k"] == 1.0) & (dev["h_kind"] == "3s")].copy()
    lab25 = read_labels(LABELS_2025, " --period test2025")
    lab25 = add_scores(lab25)
    t25 = lab25[(lab25["k"] == 1.0) & (lab25["h_kind"] == "3s")].copy()
    cutoff = pd.Timestamp("2025-01-01", tz=NY)
    tr_dev = dev[dev["exit_ts"] < cutoff]
    f = fit_isotonic(tr_dev["s1"], tr_dev["win"])
    t25["p"] = f(t25["s1"].to_numpy())
    base_rate = float(tr_dev["win"].mean())
    t25["p0"] = base_rate
    auc, se = auc_and_se(t25["s1"], t25["win"])
    out = dict(n_train=len(tr_dev), n_entries_2025_26=len(t25), train_base_rate=base_rate, hit_rate_2025_26=float(t25["win"].mean()),
               brier=brier(t25["p"], t25["win"]), brier_ref=brier(t25["p0"], t25["win"]),
               brier_skill=brier_skill(t25["p"], t25["win"], t25["p0"]), auc=auc, auc_se=se,
               p_median=float(t25["p"].median()), p_max=float(t25["p"].max()))
    tr = simulate(t25, mkt, p=t25["p"])
    trf = simulate(t25, mkt, fixed_usd=FIXED_USD)
    sess = mkt.sess
    yrs = (2025, 2026)
    c1 = card_row("2025-26 calibrated s1 k=1 H=3s", tr, sess, yrs, 3.0)
    c2 = card_row("2025-26 fixed $20k k=1 H=3s", trf, sess, yrs, 3.0)
    rel = reliability(t25["p"], t25["win"]).assign(variant="2025-26 s1 k=1 H=3s")
    pd.DataFrame([c1, c2]).to_csv(HERE / "scorecard_2025_26_description.csv", index=False)
    rel.to_csv(HERE / "reliability_2025_26.csv", index=False)
    tr.to_parquet(HERE / "trades_2025_26.parquet", index=False)
    out.update(n_traded=int(tr["trade"].sum()), n_clear=int(tr["cleared"].sum()),
               median_hurdle=float(tr["hurdle"].median()), net_pnl=float(tr["pnl"].sum()), fixed_net_pnl=float(trf["pnl"].sum()),
               fixed_n=int(trf["trade"].sum()))
    pd.Series(out).to_csv(HERE / "description_2025_26.csv")
    log(f"[calibrate] 2025-26 description: {out}")
    return out, c1, c2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-boot", action="store_true")
    ap.add_argument("--skip-2025", action="store_true")
    a = ap.parse_args(argv)
    res = run(skip_boot=a.no_boot)
    if not a.skip_2025:
        describe_2025(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
