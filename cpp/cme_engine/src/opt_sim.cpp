#include "opt_sim.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "opt_math.hpp"

namespace cme::opt {
namespace {

std::size_t u(int t) { return static_cast<std::size_t>(t); }

struct Open {                      // one leg we hold
    int ymd = 0, last = 0, strike = 0;
    bool put = false;
    double units = 0;              // shares; negative = sold
    double mark = 0;               // value per share today
    double vol = kNaN;             // yearly volatility the contract was last quoted with
    double basis = 1;              // forward price / (price of the fund plus interest), last known
    double F = 0, sd = 0, D = 1;   // today's inputs of the model
    std::int64_t quote = -1;       // today's quote
    double K() const { return strike / 1000.0; }
};

struct Structure {
    int spec = 0, from = 0;
    double shares = 0, premium = 0;        // premium: dollars received at the start (negative = paid)
    double cash = 0;                       // all cash of its options so far, after costs
    double sold = 0;                       // the part of it that belongs to options sold in a margin call: no matter for take profit and stop loss
    std::size_t trade = 0;
    std::string wish;                      // one letter a session: why it should be closed (d, t, l), or a space
    std::vector<Open> legs;
    double value() const { double v = 0; for (const Open& o : legs) v += o.units * o.mark; return v; }
};

class Account {
public:
    Account(const Smile& s, const std::vector<Spec>& specs, const OptCfg& cfg, const Mat* gear)
        : s_(s), c_(s.chain), specs_(specs), cfg_(cfg), gear_(gear), close_(c_.col("close")), rate_(c_.col("rate")), div_(c_.col("dividend")),
          lower_(u(c_.T), 0), hedge_(specs.size(), 0.0), opened_(specs.size(), -1), again_(specs.size(), 0), cash_(cfg.capital), wait_(gear ? 0 : std::max(cfg.lag - 1, 0)) {
        for (const Spec& k : specs_) {
            stock_goal_ += k.stock;
            for (const auto* list : {&k.start, &k.stay}) for (const Condition& q : *list) if (!signal_.count(q.signal)) signal_[q.signal] = signal(s_, q.signal);
            if (k.calm > 0 && !signal_.count("vix")) signal_["vix"] = c_.col("vix");
            lot_.push_back(cfg_.whole ? smallest(k) : 0);
        }
        if (c_.has_col("strike_cut")) for (std::size_t t = 1; t < lower_.size(); ++t) lower_[t] = static_cast<int>(std::lround(1000 * c_.col("strike_cut")[t]));
    }

    OptResult run(int from, int to) {
        OptResult r;
        for (Vec* v : {&r.excess, &r.total, &r.equity, &r.cost, &r.delta, &r.vega, &r.theta, &r.broker, &r.scan}) v->assign(u(c_.T), kNaN);
        if (cfg_.report) for (Vec* v : {&r.forced_on, &r.modelled_on, &r.marks_on}) v->assign(u(c_.T), 0.0);
        r_ = &r;
        double before = cfg_.capital;
        bool called = false;
        std::fill(again_.begin(), again_.end(), from + wait_);
        for (int t = from; t < to; ++t) {
            t_ = t; S_ = close_[u(t)]; paid_ = 0;
            const int calls = r.calls, modelled = r.modelled, marks = r.marks;
            double bills = 0;
            if (t > from) {
                const double y = (c_.day[u(t)] - c_.day[u(t) - 1]) / 360.0, q = rate_[u(t) - 1];
                bills = q * y;
                double lent = cash_;                                                                       // the hedge is paid from the same cash; what
                for (double h : hedge_) lent -= std::max(h, 0.0) * close_[u(t) - 1];                       // shares sold short bring in stays with the broker
                cash_ += (cash_ * q + std::min(lent, 0.0) * cfg_.loan) * y;                                // 1
                cash_ += stock_ * div_[u(t)];                                                              // 2
                for (double h : hedge_) cash_ += h * (S_ + div_[u(t)] - close_[u(t) - 1] * (1.0 + bills)) + std::min(h, 0.0) * close_[u(t) - 1] * cfg_.borrow * y;
            }
            for (Structure& x : open_) for (Open& o : x.legs) { o.strike -= lower_[u(t)]; value(o); }        // 2
            settle();                                                                                      // 3
            leave();                                                                                       // 4
            if (called && equity() < need(false)) forced();                                                // 5
            if (equity() > 0) { enter(from); hedge(); }                                                    // 6, 7
            const double e = equity();                                                                     // 8
            const auto i = u(t);
            r.equity[i] = e; r.total[i] = e / before - 1.0; r.excess[i] = r.total[i] - bills; r.cost[i] = paid_ / before;
            called = cfg_.margin != OptCfg::Margin::None && e < need(false);
            if (cfg_.report) { if (e > 0) report(r, e); r.forced_on[i] = r.calls - calls; r.modelled_on[i] = r.modelled - modelled; r.marks_on[i] = r.marks - marks; }
            if (e <= 0) {
                r.ruined = true;
                for (int k = t + 1; k < to; ++k) { r.equity[u(k)] = e; r.total[u(k)] = r.excess[u(k)] = r.cost[u(k)] = 0; }
                break;
            }
            before = e;
        }
        for (const Structure& x : open_) r.trades[x.trade].pnl = x.cash + x.value();                       // still open: at market
        return r;
    }

    // Shares of the smallest structure in which every leg is a whole number of contracts: 100, but 200 for a leg of one half.
    static int smallest(const Spec& k) {
        for (int n = 1; n <= 1000; ++n)
            if (std::all_of(k.legs.begin(), k.legs.end(), [n](const Leg& l) { return std::fabs(l.ratio * n - std::round(l.ratio * n)) < 1e-9; })) return 100 * n;
        throw std::runtime_error("strategy " + k.name + ": no size makes all its legs whole contracts");
    }

    std::vector<Picked> pick(int t) {
        OptResult r;
        r_ = &r; t_ = t; S_ = close_[u(t)];
        Structure x;
        std::vector<Picked> p;
        if (start(0, x)) for (const Open& o : x.legs) p.push_back({o.units, o.K(), c_.bid(o.quote), c_.ask(o.quote), o.F, o.sd, o.D, o.last, o.put});
        r_ = nullptr;
        return p;
    }

private:
    int left(const Open& o) const { return o.last - c_.day[u(t_)]; }
    double equity() const { double e = cash_ + stock_ * S_; for (const Structure& x : open_) e += x.value(); return e; }

    void value(Open& o) {
        const Expiry* e = c_.expiry(t_, o.ymd);
        const double years = std::max(left(o), 0) / 365.0;
        o.D = std::exp(-rate_[u(t_)] * years);
        if (e) o.basis = s_.at(e).F * o.D / S_;
        o.F = S_ / o.D * o.basis;
        const std::int64_t call = e ? c_.find(t_, o.ymd, false, o.strike) : -1, put = e ? c_.find(t_, o.ymd, true, o.strike) : -1;
        o.quote = o.put ? put : call;
        if (o.quote >= 0 && years > 0) {
            const double sd = s_.sd_one(e, call, put);
            if (has(sd)) o.vol = sd / std::sqrt(years);
        }
        o.sd = (has(o.vol) ? o.vol : 0.0) * std::sqrt(years);
        o.mark = o.quote >= 0 ? c_.mid(o.quote) : black(o.F, o.K(), o.sd, o.D, o.put);
        ++r_->marks; r_->modelled += o.quote < 0;
    }

    void pay(Structure& x, double dollars) { cash_ += dollars; x.cash += dollars; }

    // What a trade of that many shares of a leg costs: the way from the middle to the side of the quote, and the fee.
    double price_of(const Open& o, double n) const { return cfg_.cost * 0.5 * (c_.ask(o.quote) - c_.bid(o.quote)) * n + cfg_.fee * n / 100.0; }

    // Trade `units` shares of a leg on its quote; returns false if that is not possible today.
    bool trade(Structure& x, Open& o, double units) {
        if (units == 0) return true;
        if (o.quote < 0) return false;
        const double n = std::fabs(units);
        if (units < 0 && c_.bid(o.quote) <= 0) { paid_ += n * o.mark; o.units += units; return true; }      // given away
        const double extra = price_of(o, n);
        pay(x, -units * o.mark - extra);
        paid_ += extra;
        o.units += units;
        return true;
    }

    void finish(Structure& x, char why) {
        Trade& r = r_->trades[x.trade];
        r.to = t_; r.pnl = x.cash; r.why = why;
        x.shares = 0;                                       // marks it as gone
        if (why == 'e' || why == 'x' || why == 'm') again_[u(x.spec)] = t_ + wait_;       // d, t, l and w were decided `wait_` sessions ago already
    }
    void sweep() { std::erase_if(open_, [](const Structure& x) { return x.shares == 0; }); }

    bool close(Structure& x, char why) {
        for (const Open& o : x.legs) if (o.quote < 0) return false;
        for (Open& o : x.legs) trade(x, o, -o.units);
        finish(x, why);
        return true;
    }

    void settle() {
        const double gift = t_ + 1 < c_.T ? div_[u(t_) + 1] - lower_[u(t_) + 1] / 1000.0 : 0.0;             // what holders of calls miss
        for (Structure& x : open_) {
            char why = ' ';
            for (Open& o : x.legs) {
                const double worth = std::max(o.put ? o.K() - S_ : S_ - o.K(), 0.0);
                const bool last = c_.last_day(t_, o.last), early = !last && !o.put && worth > 0 && gift > 0 && o.mark - worth < gift;
                if (!last && !early) continue;
                const bool hedged = specs_[u(x.spec)].hedge >= 0;                                           // its shares are there, or wanted: only the rest is traded, in step 7
                const double cost = worth > 0 && !hedged ? std::fabs(o.units) * cfg_.stock_half : 0.0;      // the shares change hands
                if (early && o.units > 0 && o.quote >= 0 && c_.bid(o.quote) > 0 && o.units * o.mark - price_of(o, o.units) > o.units * (worth + 1e-9) - cost) {      // ours: whatever brings more
                    trade(x, o, -o.units);
                    if (why != 'e') why = 'x';
                    continue;
                }
                pay(x, o.units * worth - cost);
                paid_ += cost;
                if (worth > 0 && hedged) hedge_[u(x.spec)] += o.put ? -o.units : o.units;
                o.units = 0;
                if (why != 'e') why = last ? 'e' : 'x';
            }
            std::erase_if(x.legs, [](const Open& o) { return o.units == 0; });
            if (why == ' ') continue;
            if (x.legs.empty()) finish(x, why); else close(x, why);
        }
        sweep();
    }

    bool holds(const std::vector<Condition>& list) const {
        for (const Condition& q : list) {
            const double v = t_ - cfg_.lag >= 0 ? signal_.at(q.signal)[u(t_ - cfg_.lag)] : kNaN;
            if (!(q.above ? v > q.value : v < q.value)) return false;                                      // a missing value is a no
        }
        return true;
    }

    void leave() {
        for (Structure& x : open_) {
            const Spec& k = specs_[u(x.spec)];
            int near = 1 << 30;
            for (const Open& o : x.legs) near = std::min(near, left(o));
            const double gain = x.cash - x.sold + x.value(), base = std::fabs(x.premium), dust = 1e-9 * x.shares;          // dust: rounding, no money
            x.wish += k.exit > 0 && near <= k.exit ? 'd' : k.tp > 0 && base > dust && gain >= k.tp / 100 * base - dust ? 't'                    // a share of nothing is no limit
                    : k.sl > 0 && base > dust && gain <= -k.sl / 100 * base + dust ? 'l' : ' ';
            const char why = x.wish.size() > u(wait_) ? x.wish[x.wish.size() - 1 - u(wait_)] : ' ';
            if (x.legs.size() < k.legs.size()) close(x, 'x');                                              // the rest of a broken structure
            else if (why != ' ') close(x, why);
            else if (!k.stay.empty() && !holds(k.stay)) close(x, 'w');
        }
        sweep();
    }

    std::vector<Held> held() const {
        std::vector<Held> h;
        for (const Structure& x : open_) for (const Open& o : x.legs) h.push_back({o.units, o.K(), o.put, o.last, o.mark, o.F, o.sd, o.D});
        return h;
    }
    double shares_held() const { double h = stock_; for (double x : hedge_) h += x; return h; }
    double need(bool to_buy) const {
        return cfg_.margin == OptCfg::Margin::Scan ? scan_margin(held(), shares_held(), S_, cfg_.scan) : broker_margin(held(), shares_held(), S_, to_buy);
    }

    void forced() {
        const double keep = clip(0.95 * equity() / need(false), 0.0, 1.0);
        bool any = stock_ != 0;
        for (Structure& x : open_) {
            bool all = true;
            for (const Open& o : x.legs) all &= o.quote >= 0;
            if (!all) continue;
            any = true;
            const double lot = lot_[u(x.spec)], stays = cfg_.whole ? lot * std::trunc(x.shares * keep / lot) : x.shares * keep, part = stays / x.shares, rest = part * (x.cash - x.sold);
            for (Open& o : x.legs) {
                const double left_over = cfg_.whole ? o.units / x.shares * stays : o.units * keep;          // every leg by the same share: the hedge stays complete
                trade(x, o, left_over - o.units);
            }
            x.shares = stays; x.premium *= part; x.sold = x.cash - rest;
            if (keep == 0 || std::all_of(x.legs.begin(), x.legs.end(), [](const Open& o) { return o.units == 0; })) finish(x, 'm');
        }
        sweep();
        r_->calls += any;                                   // without any quote the call stays open: not another one
        trade_stock(stock_ * keep);
        quiet_ = c_.day[u(t_)] + 21;
    }

    // The number of shares of the fund nearest to `goal` that the rules let us buy with an equity of E.
    double affordable(double goal, double E) {
        if (cfg_.margin == OptCfg::Margin::None || goal <= stock_) return goal;
        const double have = stock_, old = need(true);
        stock_ = goal;
        const double now = need(true);
        stock_ = have;
        return now > E * (1 + 1e-9) && now > old + 1e-9 * E ? have + (goal - have) * std::max(0.0, 0.99 * (E - old) / (now - old)) : goal;
    }

    void trade_stock(double goal) {
        if (cfg_.whole) goal = std::trunc(goal);
        const double n = goal - stock_, cost = std::fabs(n) * cfg_.stock_half;
        cash_ -= n * S_ + cost;
        paid_ += cost;
        stock_ = goal;
    }

    // The expiries that fit the term, the nearest first.
    std::vector<const Expiry*> near_expiries(int want, bool monthly, int more_than) const {
        std::vector<const Expiry*> fit;
        const auto listed = c_.expiries(t_);
        // The third Friday; a Thursday only when nothing ends on that Friday (or on the Saturday after it).
        const auto standard = [&](const Expiry& e) {
            const int day = serial(e.ymd);
            return monthly_expiry(e.ymd) && (weekday(day) != 3 || std::none_of(listed.begin(), listed.end(), [&](const Expiry& x) { const int n = serial(x.ymd) - day; return n == 1 || n == 2; }));
        };
        const auto off = [&](const Expiry& e) { return std::abs(e.last - c_.day[u(t_)] - want); };
        for (const Expiry& e : listed) {
            const int d = e.last - c_.day[u(t_)];
            // On the eve of a holiday that is an expiry date these options trade for the last time: too late to open them.
            if (d > more_than && d >= 1 && !c_.last_day(t_, e.last) && (!monthly || standard(e)) && off(e) <= std::max(3, want / 2)) fit.push_back(&e);
        }
        std::reverse(fit.begin(), fit.end());                                                              // equally near: the later one
        std::stable_sort(fit.begin(), fit.end(), [&](const Expiry* a, const Expiry* b) { return off(*a) < off(*b); });
        return fit;
    }

    // The quote whose strike fits the leg; -1 = none is close enough. `net`: premium received so far per share.
    std::int64_t pick_strike(const Expiry* e, const Leg& l, const Open* prev, double net) const {
        std::int64_t best = -1;
        double gap = l.by == Leg::By::Delta ? 0.5 * std::min(l.x, 1 - l.x) : l.by == Leg::By::Free ? kNaN : l.by == Leg::By::Same ? 1e-9 : 0.025 * S_;
        const double want = l.by == Leg::By::Money ? l.x * S_ : l.by == Leg::By::Shift ? prev->K() + l.x * S_ : l.by == Leg::By::Same ? prev->K() : l.x;
        for (std::int64_t i = l.put ? e->put : e->call, n = l.put ? e->end : e->put; i < n; ++i) {
            const double K = c_.strike(i) / 1000.0;
            if ((l.ratio < 0 && c_.bid(i) <= 0) || c_.poor(i, l.ratio < 0)) continue;
            double d;
            if (l.by == Leg::By::Delta) d = std::fabs(std::fabs(s_.delta(e, i)) - want);
            else if (l.by == Leg::By::Free) {
                if (l.put ? K > s_.at(e).F : K < s_.at(e).F) continue;                                     // out of the money only
                d = std::fabs(net - l.ratio * c_.mid(i));
                if (best < 0) gap = d + 1;
            } else {
                if (l.by == Leg::By::Shift && (l.x > 0 ? K <= prev->K() : K >= prev->K())) continue;
                d = std::fabs(K - want);
            }
            if (d < gap) { gap = d; best = i; }                                                            // equally near: the lower strike
        }
        return best;
    }

    // Finds the legs from number i on. Legs of one term share their expiry: the nearest in which every one of them has a strike.
    enum class Found { Yes, No, Never };
    Found find(const Spec& k, std::size_t i, double net, Structure& x) {
        if (i == k.legs.size()) return Found::Yes;
        const Leg& l = k.legs[i];
        const auto term = [&k](const Leg& a) { return a.dte ? a.dte : k.dte; };
        std::vector<const Expiry*> list;
        for (std::size_t j = 0; j < i && list.empty(); ++j) if (term(k.legs[j]) == term(l)) list.push_back(c_.expiry(t_, x.legs[j].ymd));
        if (list.empty()) list = near_expiries(term(l), k.monthly, k.exit);
        for (const Expiry* e : list) {
            const std::int64_t q = pick_strike(e, l, i ? &x.legs.back() : nullptr, net);
            if (q < 0) continue;
            for (std::size_t j = 0; j < i; ++j) if (term(k.legs[j]) != term(l) && x.legs[j].ymd == e->ymd) return Found::Never;      // different terms need different expiries
            Open o;
            o.ymd = e->ymd; o.last = e->last; o.strike = c_.strike(q); o.put = l.put; o.units = l.ratio;
            value(o);
            x.legs.push_back(o);
            if (const Found f = find(k, i + 1, net - l.ratio * o.mark, x); f != Found::No) return f;
            x.legs.pop_back();
        }
        return Found::No;
    }
    bool start(int n, Structure& x) { return find(specs_[u(n)], 0, 0.0, x) == Found::Yes; }

    void enter(int from) {
        const double E = equity();
        bool fresh = t_ == from;
        for (int n = 0; n < static_cast<int>(specs_.size()); ++n) {
            const Spec& k = specs_[u(n)];
            if (k.legs.empty() || c_.day[u(t_)] < quiet_ || t_ < again_[u(n)]) continue;
            const auto mine = std::count_if(open_.begin(), open_.end(), [n](const Structure& x) { return x.spec == n; });
            if (mine >= k.ladder || (mine > 0 && c_.day[u(t_)] - c_.day[u(opened_[u(n)])] < (k.dte - k.exit) / k.ladder)) continue;
            if (!holds(k.start) || !holds(k.stay)) continue;
            double size = k.size * (gear_ ? (*gear_)(t_, n) : 1.0);
            if (k.calm > 0) {
                const double vix = t_ - cfg_.lag >= 0 ? signal_.at("vix")[u(t_ - cfg_.lag)] : kNaN;
                size *= has(vix) ? std::min(2.0, k.calm / vix) : 0.0;
            }
            if (!(size > 0)) continue;
            Structure x;
            x.spec = n; x.from = t_;
            if (!start(n, x)) continue;
            double shares = size * E / (k.ladder * S_);
            const std::vector<Open> unit = x.legs;
            const auto scale = [&](double by) { if (cfg_.whole) by = lot_[u(n)] * std::floor(by / lot_[u(n)]); for (std::size_t i = 0; i < unit.size(); ++i) x.legs[i].units = unit[i].units * by; return by; };
            if (cfg_.most > 0) {
                double held = 0;
                for (const Structure& q : open_) held += q.shares;
                shares = std::min(shares, std::max(cfg_.most * E / S_ - held, 0.0));
            }
            shares = scale(shares);
            if (cfg_.margin != OptCfg::Margin::None && shares > 0) {                                       // no more than the rules allow
                const double have = hedge_[u(n)];
                if (k.hedge >= 0) hedge_[u(n)] = -option_delta(n);                                         // the hedge that follows needs margin as well
                const double old = need(true);
                open_.push_back(x);
                if (k.hedge >= 0) hedge_[u(n)] = -option_delta(n);
                const double now = need(true);
                open_.pop_back();
                hedge_[u(n)] = have;
                if (now > E * (1 + 1e-9) && now > old + 1e-9 * E) shares = scale(shares * std::max(0.0, 0.99 * (E - old) / (now - old)));
            }
            if (!(shares > 0)) continue;
            x.shares = shares;
            for (Open& o : x.legs) { const double units = o.units; o.units = 0; x.premium -= units * o.mark; trade(x, o, units); }
            x.trade = r_->trades.size();
            r_->trades.push_back({n, t_, -1, shares, x.cash / shares, 0.0, E, ' '});
            opened_[u(n)] = t_;
            open_.push_back(std::move(x));
            fresh = true;
        }
        const double goal = stock_goal_ * E / S_;
        if (c_.day[u(t_)] >= quiet_ && (fresh || (open_.empty() && std::fabs(goal - stock_) * S_ > 0.01 * E))) trade_stock(affordable(goal, E));
    }

    double option_delta(int n) const {
        double d = 0;
        for (const Structure& x : open_) if (x.spec == n) for (const Open& o : x.legs) d += o.units * black_delta(o.F, o.K(), o.sd, o.put);
        return d;
    }

    void hedge() {
        for (std::size_t n = 0; n < specs_.size(); ++n) {
            if (specs_[n].hedge < 0) continue;
            const double delta = option_delta(static_cast<int>(n));
            double size = 0;
            for (const Structure& x : open_) if (x.spec == static_cast<int>(n)) size += x.shares;
            if (size > 0 && std::fabs(hedge_[n] + delta) <= specs_[n].hedge * size) continue;
            const double cost = std::fabs(-delta - hedge_[n]) * cfg_.stock_half;
            cash_ -= cost; paid_ += cost;
            hedge_[n] = -delta;
        }
    }

    void report(OptResult& r, double e) const {
        double delta = shares_held() * S_, vega = 0, theta = 0;
        for (const Structure& x : open_) for (const Open& o : x.legs) {
            const double years = std::max(left(o), 0) / 365.0;
            delta += o.units * black_delta(o.F, o.K(), o.sd, o.put) * S_;
            vega += o.units * black_vega(o.F, o.K(), o.sd, o.D) * std::sqrt(years) * 0.01;
            if (years > 0) theta += o.units * (black(o.F, o.K(), o.sd * std::sqrt(std::max(left(o) - 1, 0) / (365.0 * years)), o.D, o.put) - black(o.F, o.K(), o.sd, o.D, o.put));
        }
        const auto i = u(t_);
        r.delta[i] = delta / e; r.vega[i] = vega / e; r.theta[i] = theta / e;
        r.broker[i] = broker_margin(held(), shares_held(), S_) / e;
        r.scan[i] = scan_margin(held(), shares_held(), S_, cfg_.scan) / e;
    }

    const Smile& s_;
    const Chain& c_;
    const std::vector<Spec>& specs_;
    const OptCfg& cfg_;
    const Mat* gear_;
    const Vec &close_, &rate_, &div_;
    std::map<std::string, Vec> signal_;
    std::vector<Structure> open_;
    std::vector<int> lower_;               // on the morning of row t all strikes were lowered by this much, 1/1000 dollar
    std::vector<double> hedge_;            // shares held against each strategy's options
    std::vector<int> opened_;              // row of the last start of each strategy
    std::vector<int> again_;               // first row on which it may start the next one
    std::vector<int> lot_;                 // with whole contracts: a structure is on a multiple of this many shares
    double cash_, stock_ = 0, stock_goal_ = 0, S_ = 0, paid_ = 0;
    int wait_;                             // sessions between a decision that needs no signal and its trade (with `gear` the caller has seen to the lag)
    int t_ = 0, quiet_ = 0;                // no purchases before this day (after a forced sale)
    OptResult* r_ = nullptr;
};

}  // namespace

OptResult run_options(const Smile& smile, const std::vector<Spec>& specs, const OptCfg& cfg, int from, int to, const Mat* gear) {
    if (from < 0 || to > smile.chain.T || from >= to) throw std::runtime_error("options: no days to simulate");
    if (gear && (gear->T != smile.chain.T || gear->N != static_cast<int>(specs.size()))) throw std::runtime_error("options: the size table does not fit");
    if (!(cfg.capital > 0) || cfg.cost < 0 || cfg.fee < 0 || cfg.stock_half < 0 || cfg.lag < 0) throw std::runtime_error("options: settings out of range");
    return Account(smile, specs, cfg, gear).run(from, to);
}

std::vector<Picked> pick_legs(const Smile& smile, const Spec& k, int t) {
    if (t < 0 || t >= smile.chain.T) throw std::runtime_error("options: no such day");
    const std::vector<Spec> one = {k};
    return Account(smile, one, OptCfg(), nullptr).pick(t);
}

}  // namespace cme::opt
