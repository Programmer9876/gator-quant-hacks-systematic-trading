// test_ai.cpp -- the checks of the AI side: the small neural-network kit, what the traders learn from, the arena, and the
// contract every trader signs (nothing from the future, the same result on every computer).
#include "ai.hpp"
#include "arena.hpp"
#include "check.hpp"
#include "nn.hpp"

namespace cme::test {
namespace {

using nn::FVec;
using nn::Weights;

// Slope of `loss` by one weight, measured by moving that weight a little to both sides.
template <class F> double measured(float& w, F loss) {
    const float keep = w, e = 1.0f / 128.0f;
    w = keep + e; const double up = loss();
    w = keep - e; const double down = loss();
    w = keep;
    return (up - down) / (2.0 * static_cast<double>(e));
}

// Every weight: the slope the layer reports against the measured one. The error allowed is large compared with rounding in
// single precision and small compared with a typical slope; a sign or index mistake is far outside.
template <class F> void slopes_fit(Weights& p, F loss, double tol, int line, const std::string& what) {
    double worst = 0.0, size = 0.0;
    for (size_t i = 0; i < p.w.size(); ++i) {
        worst = std::max(worst, std::fabs(measured(p.w[i], loss) - static_cast<double>(p.g[i])));
        size = std::max(size, std::fabs(static_cast<double>(p.g[i])));
    }
    check(worst < tol, line, what + ": worst error of a slope " + std::to_string(worst));
    check(size > 20.0 * tol, line, what + ": the slopes are too small for this test, " + std::to_string(size));
}

FVec noise(int n, Rng& r, double size = 1.0) {
    FVec v;
    for (int i = 0; i < n; ++i) v.push_back(static_cast<float>(size * r.normal()));
    return v;
}

}  // namespace

void neural_kit() {
    Rng r(5);
    {   // One layer: y = W x + b, slope by the weights and by the input.
        Weights p;
        const nn::Dense d(p, 3, 2, r);
        CHECK(p.w.size() == 8 && p.g.size() == 8);
        p.w = {1, 2, 3, 4, 5, 6, 0.5f, -0.5f};
        FVec x = {1, 0, -1}, y(2), dx(3, 0.0f);
        d.run(p, x.data(), y.data());
        CHECK(y[0] == -1.5f && y[1] == -2.5f);           // 1 - 3 + 0.5 and 4 - 6 - 0.5
        const FVec dy = {1, 10};
        d.back(p, x.data(), dy.data(), dx.data());
        CHECK(p.g == (FVec{1, 0, -1, 10, 0, -10, 1, 10}) && dx == (FVec{41, 52, 63}));
        d.back(p, x.data(), dy.data(), nullptr);         // slopes add up until clear()
        CHECK(p.g[3] == 20.0f);
        p.clear();
        CHECK(p.g == FVec(8, 0.0f));
    }
    {   // Several layers, without and with units switched off at random (the same ones in every run).
        Weights p;
        nn::Mlp net(p, 4, {6, 5}, r);
        for (float& w : p.w) w += static_cast<float>(0.3 * r.normal());
        const FVec x = noise(4, r);
        for (double drop : {0.0, 0.4}) {
            auto value = [&] { Rng q(9); return static_cast<double>(net.run(p, x.data(), drop, &q)) * 1.5; };
            p.clear();
            value(); net.back(p, x.data(), 1.5f);
            slopes_fit(p, value, 2e-3, __LINE__, drop > 0.0 ? "several layers, some units off" : "several layers");
        }
        Rng q(1);
        const float a = net.run(p, x.data()), b = net.run(p, x.data(), 0.0, &q);
        CHECK(a == b && q.next() == Rng(1).next());      // no random number is used when nothing is switched off
    }
    {   // A slope that is no number changes no weight, but it is counted: `league` tells of it.
        nn::Weights p;
        p.add(3); p.w = {1.0f, 2.0f, 3.0f}; p.g = {0.1f, INFINITY, 0.1f};
        nn::Adam adam;
        nn::skipped_steps = 0;
        adam.step(p); CHECK((p.w == nn::FVec{1.0f, 2.0f, 3.0f}) && nn::skipped_steps == 1);
        p.g[1] = 0.1f;
        adam.step(p); CHECK(p.w[0] < 1.0f && nn::skipped_steps.exchange(0) == 1);
    }
    {   // Sequence memory: loss = sum of (state x known numbers) over all steps.
        Weights p;
        const int L = 7, H = 3, in = 2;
        nn::Lstm m(p, in, H, r);
        CHECK(p.w.size() == static_cast<size_t>((in + H + 1) * 4 * H));
        for (float& w : p.w) w += static_cast<float>(0.2 * r.normal());
        const FVec x = noise(L * in, r), k = noise(L * H, r);
        auto value = [&] { const float* h = m.run(p, x.data(), L); double s = 0.0; for (int i = 0; i < L * H; ++i) s += static_cast<double>(h[i]) * static_cast<double>(k[static_cast<size_t>(i)]); return s; };
        value(); m.back(p, k.data());
        slopes_fit(p, value, 4e-3, __LINE__, "sequence memory");
        // The state after step t knows steps 0 .. t only.
        const FVec h(m.run(p, x.data(), L), m.run(p, x.data(), L) + L * H);
        FVec late = x;
        for (int i = 4 * in; i < L * in; ++i) late[static_cast<size_t>(i)] += 1.0f;
        const float* g = m.run(p, late.data(), L);
        CHECK(std::equal(h.begin(), h.begin() + 4 * H, g) && !std::equal(h.begin() + 4 * H, h.end(), g + 4 * H));
    }
    {   // The loss: minus the Sharpe ratio of a batch of days.
        Vec x = {0.01, -0.02, 0.015, 0.003, -0.001}, slope, none;
        const double s = nn::sharpe_loss(x, slope);
        const double m = 0.0014, v = (0.0086 * 0.0086 + 0.0214 * 0.0214 + 0.0136 * 0.0136 + 0.0016 * 0.0016 + 0.0024 * 0.0024) / 5.0;
        NEAR(s, m / std::sqrt(v), 1e-6);
        for (size_t i = 0; i < x.size(); ++i) {
            const double keep = x[i], e = 1e-6;
            x[i] = keep + e; const double up = nn::sharpe_loss(x, none);
            x[i] = keep - e; const double down = nn::sharpe_loss(x, none);
            x[i] = keep;
            NEAR(slope[i], -(up - down) / (2.0 * e), 1e-3 * std::fabs(slope[i]) + 1e-6);
        }
    }
    {   // The optimiser: finds the bottom of a bowl; its first step is as long as the learning rate; a broken batch is skipped.
        Weights p;
        p.add(2); p.w = {3.0f, -2.0f};
        nn::Adam a(0.05);
        p.g = {4.0f, -0.001f};
        a.step(p);
        NEAR(p.w[0], 2.95, 1e-6); NEAR(p.w[1], -1.95, 1e-4);
        const FVec before = p.w;
        p.g = {kNaN > 0 ? 0.0f : std::numeric_limits<float>::quiet_NaN(), 1.0f};
        a.step(p);
        CHECK(p.w == before);
        for (int i = 0; i < 2000; ++i) { p.g = {2.0f * (p.w[0] - 1.0f), 20.0f * (p.w[1] - 0.5f)}; a.step(p, 1e9); }
        NEAR(p.w[0], 1.0, 1e-2); NEAR(p.w[1], 0.5, 1e-2);
    }
    {   // All of it together: a network learns "x0 times x1", which no straight line can, and does it the same way twice.
        auto lesson = [](std::uint64_t seed) {
            Rng q(seed);
            Weights p;
            nn::Mlp net(p, 2, {12}, q);
            nn::Adam a(0.02);
            double err = 0.0;
            for (int step = 0; step < 1500; ++step) {
                err = 0.0;
                p.clear();
                for (int i = 0; i < 32; ++i) {
                    const float x[2] = {static_cast<float>(2.0 * q.uniform() - 1.0), static_cast<float>(2.0 * q.uniform() - 1.0)};
                    const float e = net.run(p, x) - x[0] * x[1];
                    net.back(p, x, e / 16.0f);
                    err += static_cast<double>(e * e) / 32.0;
                }
                a.step(p);
            }
            return std::pair{err, p.w};
        };
        const auto one = lesson(3), two = lesson(3);
        CHECK(one.first < 0.01 && one.second == two.second);     // knowing nothing would leave 1/9 = 0.11
    }
}

// ---------------------------------------------------------------------------------------------------- what the traders learn from
void learning_inputs() {
    {   // A target by hand: the move from the close of t+1 to the close of t+1+h, in units of today's volatility x sqrt(h).
        Panel p = blank(40, 2, 20040105);
        for (int t = 0; t < p.T; ++t) p.chg(t, 0) = t;                       // day t gains t points
        Derived d = flat(p, 10.0);
        d.live(7, 1) = 0.0;
        const Mat y = target(Ctx{p, d}, 4);
        NEAR(y(3, 0), (5 + 6 + 7 + 8) / 20.0, 1e-12);                        // days 5, 6, 7, 8; not 4, the day of the trade
        CHECK(y(30, 0) == 4.0);                                              // 32 + 33 + 34 + 35 = 134 -> 6.7, limited
        CHECK(has(y(34, 0)) && !has(y(35, 0)) && !has(y(39, 0)));            // 35 + 1 + 4 = 40 is past the last row, 39
        CHECK(y(6, 1) == 0.0 && !has(y(7, 1)));                              // not live: nothing to learn
        const Mat w = day_weights(Ctx{p, d});
        CHECK(w(6, 0) == 0.5 && w(6, 1) == 0.5 && w(7, 0) == 1.0 && w(7, 1) == 0.0);
    }
    {   // The calendar of the walk-forward: a fit at the last session of each year, forecasts for the whole new year.
        const Panel p = blank(1100, 1, 20031001);
        const Derived d = derive(p);
        const auto f = yearly_folds(Ctx{p, d}, 2005);
        CHECK(f.size() == 3);
        for (size_t i = 0; i < f.size(); ++i) {
            const auto a = static_cast<size_t>(f[i].fit);
            CHECK(f[i].from == f[i].fit + 1 && d.year[a] == 2004 + static_cast<int>(i) && d.year[a + 1] == 2005 + static_cast<int>(i));
            CHECK(f[i].to == (i + 1 < f.size() ? f[i + 1].from : p.T));
        }
        const auto g = yearly_folds(Ctx{p, d}, 2005, 2);
        CHECK(g.size() == 2 && g[0].fit == f[0].fit && g[1].fit == f[2].fit && g[0].to == g[1].from);
    }
    {   // The inputs: nothing from the future, missing where a market may not be held, a flag for every group.
        const Panel p = market(1500, 20000103, 21);
        const int cut = 1100;
        const Panel q = p.scrambled_after(cut, 5), h = p.head(cut + 1);
        const Derived d = derive(p), dq = derive(q), dh = derive(h);
        const Features a = make_features(Ctx{p, d}), b = make_features(Ctx{q, dq}), c = make_features(Ctx{h, dh});
        CHECK(a.K == static_cast<int>(a.names.size()) && a.K == 34 + 4 + 3 && a.T == p.T && a.N == p.N);
        const size_t rows = static_cast<size_t>(cut + 1) * static_cast<size_t>(a.N) * static_cast<size_t>(a.K) * sizeof(float);
        CHECK(std::memcmp(a.x.data(), b.x.data(), rows) == 0 && std::memcmp(a.x.data(), c.x.data(), rows) == 0);
        CHECK(std::memcmp(a.x.data(), b.x.data(), a.x.size() * sizeof(float)) != 0);
        int bad = 0, flags = 0;
        for (int t = 0; t < p.T; ++t) for (int j = 0; j < p.N; ++j) {
            const float* x = a.at(t, j);
            const bool live = d.live(t, j) == 1.0;
            for (int k = 0; k < a.K; ++k) bad += (std::isfinite(x[k]) && (!live || std::fabs(x[k]) > 4.0f)) || std::isinf(x[k]);
            if (live) flags += x[38] + x[39] + x[40] == 1.0f && x[38 + p.group[static_cast<size_t>(j)]] == 1.0f;
            else flags += 1;
        }
        CHECK(bad == 0 && flags == p.T * p.N);
    }
}

// ---------------------------------------------------------------------------------------------------- the arena
void arena_math() {
    {   // Elo by hand, 8 points a game: equal players 4 points; then 8 x (1 - 1 / (1 + 10^(-8/400))) = 3.90791 for the favourite.
        Mat m(4, 2, 0.0);
        m(0, 0) = 1.0; m(1, 0) = 1.0; m(3, 1) = kNaN;                        // win, win, draw, no game
        const Mat e = elo_path(m, 8.0);
        NEAR(e(0, 0), 1504.0, 1e-9);
        const double more = 8.0 * (1.0 - 1.0 / (1.0 + std::pow(10.0, -8.0 / 400.0)));
        NEAR(more, 3.90791, 1e-5);
        NEAR(e(1, 0), 1504.0 + more, 1e-9);
        CHECK(e(2, 0) < e(1, 0) && e(3, 0) == e(2, 0));                      // a draw costs the favourite something
        for (int t = 0; t < 4; ++t) NEAR(e(t, 0) + e(t, 1), 3000.0, 1e-9);
        // In the long run all months count alike: whoever wins three games of five is 400 x log10(3 / 2) = 70.4 points ahead, and
        // it does not matter whether the good years come first or last.
        Mat five(1000, 2, 0.0), first(1000, 2, 0.0), last(1000, 2, 0.0);
        for (int t = 0; t < 1000; ++t) {
            five(t, 0) = t % 5 < 3 ? 1.0 : -1.0;
            first(t, 0) = last(999 - t, 0) = t % 10 < (t < 500 ? 7 : 5) ? 1.0 : -1.0;       // 70% wins, then 50%; and the other way round
        }
        for (const Mat& games : {five, first, last}) { const Mat e2 = elo_path(games); NEAR(e2(999, 0) - e2(999, 1), 70.44, 8.0); }
    }
    {   // The limit of a title fight: other luck, same promise. Attackers with nothing in common beat it in 5% of the contests, all
        // years together; attackers who are compared with the same holder a little less often.
        const Vec limit = title_limits(5);
        CHECK(limit.size() == 41 && limit[4] > 1e299 && limit[5] > limit[6] && limit[39] > limit[40] && title_limits(12)[40] > limit[40]);
        NEAR(limit[5] / limit[40], std::pow(8.0, 0.25), 1e-12);
        int alone = 0, shared = 0;
        const int worlds = 20000;
        for (int w = 0; w < worlds; ++w) {
            Rng r(99, static_cast<std::uint64_t>(w));
            std::array<double, 5> s{};
            double holder = 0.0;
            bool one = false, two = false;
            for (size_t y = 1; y <= 40; ++y) {
                holder += r.normal();
                for (double& v : s) {
                    v += r.normal();
                    if (y < 5) continue;
                    one = one || v / std::sqrt(static_cast<double>(y)) >= limit[y];
                    two = two || (v - holder) / std::sqrt(2.0 * static_cast<double>(y)) >= limit[y];
                }
            }
            alone += one; shared += two;
        }
        CHECK(alone > 0.042 * worlds && alone < 0.058 * worlds && shared < alone && shared > 0.02 * worlds);
    }
    {   // The same with the real thing: six equal traders fight for 29 years (40 days each, to save time).
        const int years = 29, days = 40, worlds = 100;
        Derived d;
        d.z = Mat(years * days + 1, 1, 0.0);
        for (int t = 0; t <= years * days; ++t) d.year.push_back(1990 + t / days);
        const Vec limit = title_limits(5);
        int lost = 0;
        for (int w = 0; w < worlds; ++w) {
            Rng r(5, static_cast<std::uint64_t>(w));
            std::vector<Vec> x(6);
            for (int t = 0; t <= years * days; ++t) { const double all = 0.005 * r.normal(); for (Vec& v : x) v.push_back(0.0003 + all + 0.004 * r.normal()); }
            const auto who = title_holders(d, {&x[0], &x[1], &x[2], &x[3], &x[4], &x[5]}, limit, 0, 60, nullptr);
            lost += std::any_of(who.begin(), who.end(), [](int k) { return k != 0; });
        }
        CHECK(lost <= 13);                                                   // 5% are 5; with 5% every year it would be about 23
    }
    {   // Standard error of a Sharpe difference: two unrelated traders, ten years: sqrt(2 / 10) = 0.447.
        Rng r(12);
        Vec x(2520), y(2520);
        for (double& v : x) v = 0.01 * r.normal();
        for (double& v : y) v = 0.02 * r.normal();
        NEAR(boot_sharpe_diff(x.data(), y.data(), 2520, 1000, 20.0, 3).se, std::sqrt(0.2), 0.05);
        CHECK(boot_sharpe_diff(x.data(), x.data(), 2520, 50, 20.0, 3).se < 1e-12);
    }
    const Panel p = market(2300, 20000103, 31);                              // nearly nine years
    const Derived d = derive(p);
    const Ctx c{p, d};
    const auto n = static_cast<size_t>(p.T);
    Rng r(8);
    std::vector<Vec> net(3, Vec(n));
    for (size_t t = 0; t < n; ++t) { const double x = 0.006 * r.normal(); for (Vec& v : net) v[t] = x + 0.003 * r.normal(); }
    {   // Title fights: nobody takes the title by luck, a clearly better trader does, and only the past counts.
        const std::vector<const Vec*> who = {&net[0], &net[1], &net[2]};
        std::vector<Fight> log;
        const auto even = title_holders(d, who, title_limits(2), 0, 400, &log);
        CHECK(std::count(even.begin(), even.end(), 0) == p.T);
        CHECK(log.size() == 4 && std::none_of(log.begin(), log.end(), [](const Fight& f) { return f.won; }));     // end of 2004 .. 2007
        for (const Fight& f : log) CHECK(d.month[static_cast<size_t>(f.day)] == 12 && d.year[static_cast<size_t>(f.day) + 1] == d.year[static_cast<size_t>(f.day)] + 1);
        Vec good = net[1];
        for (double& x : good) x += 0.0006;                                  // a Sharpe ratio about 1.4 higher
        std::vector<Fight> log2;
        const auto best = title_holders(d, {&net[0], &good, &net[2]}, title_limits(2), 0, 400, &log2);
        const int day = log2[0].day;
        CHECK(log2[0].won && log2[0].attacker == 1 && log2[0].holder == 0 && log2[0].diff > 0.5 && log2[0].p < 0.025);
        CHECK(best[static_cast<size_t>(day)] == 0 && best[static_cast<size_t>(day) + 1] == 1 && best.back() == 1);
        Vec later = good;
        for (size_t t = static_cast<size_t>(log2[2].day) + 1; t < n; ++t) later[t] = -0.01;      // ruin after the third fight
        const auto cut = title_holders(d, {&net[0], &later, &net[2]}, title_limits(2), 0, 400, nullptr);
        CHECK(std::equal(best.begin(), best.begin() + log2[2].day + 2, cut.begin()));
    }
    {   // The councils: equal members give the member itself; weights favour past winners, share a fifth, know only the past.
        const Mat a = forecast(rule("ewmac_16"), c), b = forecast(rule("carry_60"), c);
        Mat same = a;
        scale_forecast(same, d);
        CHECK(gap(council_equal(c, {&a, &a, &a}), same) < 1e-9);
        Vec win = net[0], lose = net[1];
        for (double& x : win) x += 0.0006;
        for (double& x : lose) x -= 0.0006;
        Mat w, w2;
        council_merit(c, {&a, &b}, {&win, &lose}, 2.0, &w);
        int bad = 0;
        for (int t = 0; t < p.T; ++t) bad += std::fabs(w(t, 0) + w(t, 1) - 1.0) > 1e-12 || w(t, 0) < 0.1 - 1e-12 || w(t, 1) < 0.1 - 1e-12 || (t > 0 && w(t, 0) != w(t - 1, 0) && d.month[static_cast<size_t>(t)] == d.month[static_cast<size_t>(t) - 1]);
        CHECK(bad == 0 && w(50, 0) == 0.5 && w(p.T - 1, 0) > 0.8);
        const int cut = 1500;
        for (size_t t = static_cast<size_t>(cut); t < n; ++t) std::swap(win[t], lose[t]);          // from the day itself on
        council_merit(c, {&a, &b}, {&win, &lose}, 2.0, &w2);
        CHECK(same_bits(w, w2, cut + 1) && !same_bits(w, w2, p.T));
    }
}

// ---------------------------------------------------------------------------------------------------- the contract
void every_trader() {
    THROWS(agent("nobody"));
    const Panel p = market(1800, 20000103, 41);                              // seven years, nine markets
    const Derived d = derive(p);
    const Ctx c{p, d};
    AgentCfg g;
    g.first_year = 2003; g.quick = true;
    const auto folds = yearly_folds(c, g.first_year);
    // The last session of a year, a day in summer, and the first session of a year: a day on which monthly learners vote as well.
    const int cuts[] = {folds[1].fit, (folds[2].fit + folds[2].to) / 2, folds[2].from};
    std::vector<Panel> junk, head;
    std::vector<Derived> dj, dh;
    for (int t : cuts) { junk.push_back(p.scrambled_after(t, 77)); head.push_back(p.head(t + 1)); }
    for (size_t i = 0; i < 3; ++i) { dj.push_back(derive(junk[i])); dh.push_back(derive(head[i])); }
    std::set<std::string> names;
    for (const Agent& a : all_agents()) {
        at = a.name;
        CHECK(names.insert(a.name).second && !a.kind.empty() && !a.text.empty());
        const Mat f = finished(a, c, g);
        int opinions = 0, bad = 0;
        for (int t = 0; t < p.T; ++t) for (int j = 0; j < p.N; ++j) {
            const double x = f(t, j);
            bad += std::isinf(x) || std::fabs(x) > kForecastCap || (has(x) && d.live(t, j) != 1.0);
            opinions += has(x) && t >= folds[0].from;
        }
        CHECK(bad == 0 && opinions > 0);
        use_threads(4);
        const Derived fresh = d;                                             // a copy starts without shared results
        CHECK(same_bits(f, finished(a, Ctx{p, fresh}, g), p.T));
        use_threads(1);
        for (size_t i = 0; i < 3; ++i) {
            const Mat q = finished(a, Ctx{junk[i], dj[i]}, g);
            CHECK(same_bits(f, q, cuts[i] + 1) && (a.name == "human_long" || !same_bits(f, q, p.T)));
            CHECK(same_bits(f, finished(a, Ctx{head[i], dh[i]}, g), cuts[i] + 1));       // the length of the data gives nothing away
        }
    }
    at = "";
}

// A trader without a single finished example, or without a single signal, has no opinion. Forecasts of zero would count in its usual size, and all later
// forecasts would come out too large.
void nothing_to_learn_from() {
    const Panel p = market(1500, 20000103, 41);                              // live from the end of 2000 on
    const Derived d = derive(p);
    const Ctx c{p, d};
    AgentCfg g;
    g.quick = true;
    for (const char* name : {"ridge", "trees", "forest", "linear", "mlp"}) {
        at = name;
        g.first_year = 1990; const Mat early = agent(name).trade(c, g);      // the first year is 2001: nothing to learn from
        g.first_year = 2002; const Mat late = agent(name).trade(c, g);
        int live = 0, zero = 0;
        for (int t = 0; t < p.T; ++t) for (int j = 0; j < p.N; ++j) { live += d.live(t, j) == 1.0; zero += early(t, j) == 0.0; }
        CHECK(live > 5000 && zero == 0);
        for (int t = yearly_folds(c, 2002)[0].from; t < p.T; t += 50) for (int j = 0; j < p.N; ++j) CHECK(early(t, j) == late(t, j) || !has(late(t, j)));
    }
    at = "";
}

// every_trader() can miss a learner that peeks two days too far. trees and forest learn from every fifth day or so, and
// whether one of the forbidden days is among them depends on the year: here every year is tried. lstm draws its examples at
// random and seldom gets the newest ones in the few steps of the quick mode: one full training. The junk is wild and begins
// right after the first session of a year, the day of the first forecast after a new training.
void every_first_session() {
    const Panel all = market(2600, 20000103, 43), few = all.head(1400);
    AgentCfg g;
    for (const char* name : {"trees", "forest", "lstm"}) {
        at = name;
        g.quick = at != "lstm";
        g.first_year = g.quick ? 2002 : 2005;
        const Panel& p = g.quick ? all : few;
        const Derived d = derive(p);
        const Mat f = finished(agent(name), Ctx{p, d}, g);
        const auto folds = yearly_folds(Ctx{p, d}, g.first_year);
        CHECK(folds.size() == (g.quick ? 8u : 1u));
        for (const Fold& s : folds) {
            Panel q = p.scrambled_after(s.from, 77);
            for (int t = s.from + 1; t < q.T; ++t) for (int j = 0; j < q.N; ++j) q.chg(t, j) *= 20.0;
            const Derived e = derive(q);
            CHECK(same_bits(f, finished(agent(name), Ctx{q, e}, g), s.from + 1));
        }
    }
    at = "";
}

}  // namespace cme::test
