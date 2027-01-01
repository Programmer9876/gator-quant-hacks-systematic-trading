// test_engine.cpp -- the engine's own checks. No test framework: one line per group, exit code 1 if anything fails.
//
//   build/cme_tests                  everything
//   build/cme_tests luck rules       only the groups with one of these words in their name
//   build/cme_tests fuzz 1000 50     50 wild panels with the seeds 1000..1049 (best with the debug build)
//
// Three kinds of evidence: small cases worked out by hand (the sums are in the comments), numbers from a separate
// calculation in Python (numpy, scipy, the published random generator), and laws that must hold for any input.
// All data are made up, so nothing here says anything about real markets.
#include "check.hpp"

namespace {

using namespace cme;
using namespace cme::test;

// ---------------------------------------------------------------------------------------------------- random numbers
void random_numbers() {
    // "The same on every computer": these values come from the published xoshiro256** and splitmix64, written in Python.
    Rng a(1, 0), b(1, 1), c((1ULL << 63) + 5, 7);
    for (std::uint64_t v : {0x70ae28af59a15ef7ULL, 0x6321896b755030bfULL, 0x15b8817a31f144dULL}) CHECK(a.next() == v);
    for (std::uint64_t v : {0xb2d6ca5eb5e1af80ULL, 0xd17500520c73704cULL, 0x51a1e0cd3ddb0031ULL}) CHECK(b.next() == v);
    for (std::uint64_t v : {0x7c4939ae42b6f71ULL, 0x2511b4c2fc38c53dULL, 0xa4dcbc909f17fd6aULL}) CHECK(c.next() == v);
    Rng u(42, 3), k(42, 3), g(42, 3);
    for (double v : {0.6472705722169665, 0.7610131951925188, 0.16563459497279454}) CHECK(u.uniform() == v);
    for (int v : {6, 7, 1, 5, 3, 5, 7, 2, 2, 3, 2, 2}) CHECK(k.below(10) == v);
    for (double v : {0.06449137386693682, -0.9304958980763818}) NEAR(g.normal(), v, 1e-15);

    // Moments over a million draws; every limit is four standard errors.
    const int n = 1000000;
    Rng r(2024);
    double m = 0.0, q = 0.0, lo = 1.0, hi = 0.0;
    for (int i = 0; i < n; ++i) {
        const double x = r.uniform();
        m += x; q += x * x; lo = std::min(lo, x); hi = std::max(hi, x);
    }
    m /= n;
    NEAR(m, 0.5, 0.0012); NEAR(q / n - m * m, 1.0 / 12.0, 0.0003);
    CHECK(lo >= 0.0 && lo < 1e-5 && hi < 1.0 && hi > 1.0 - 1e-5);
    double s[5] = {}, prev = 0.0, follow = 0.0;
    int out2 = 0, out3 = 0;
    for (int i = 0; i < n; ++i) {
        const double x = r.normal();
        for (int e = 1; e <= 4; ++e) s[e] += std::pow(x, e) / n;
        out2 += std::fabs(x) > 1.959964; out3 += std::fabs(x) > 3.0;
        follow += x * prev / n; prev = x;
    }
    NEAR(s[1], 0.0, 0.004); NEAR(s[2], 1.0, 0.0057); NEAR(s[3], 0.0, 0.0155); NEAR(s[4], 3.0, 0.04); NEAR(follow, 0.0, 0.004);
    NEAR(out2 / 1e6, 0.05, 0.0009); NEAR(out3 / 1e6, 0.0027, 0.0002);

    // below(n): nothing outside 0..n-1 and all numbers equally often (chi-square, limit = 99.99% point)
    for (const auto& [sides, limit] : {std::pair{2, 15.1}, {7, 27.9}, {10, 33.7}, {252, 343.0}}) {
        at = "below(" + std::to_string(sides) + ")";
        std::vector<int> count(static_cast<size_t>(sides), 0);
        const int draws = 1000 * sides;
        bool inside = true;
        for (int i = 0; i < draws; ++i) {
            const int x = r.below(sides);
            inside &= x >= 0 && x < sides;
            ++count[inside ? x : 0];
        }
        double chi = 0.0;
        for (int x : count) chi += (x - 1000.0) * (x - 1000.0) / 1000.0;
        CHECK(inside); CHECK(chi < limit);
    }
    at = "";
    CHECK(r.below(1) == 0);
    std::map<std::vector<int>, int> order;
    for (int i = 0; i < 60000; ++i) { std::vector<int> v = {0, 1, 2}; r.shuffle(v); ++order[v]; }
    double chi = 0.0;
    for (const auto& [v, x] : order) chi += (x - 10000.0) * (x - 10000.0) / 10000.0;
    CHECK(order.size() == 6); CHECK(chi < 25.7);                               // all 6 orders, equally often

    // Streams: the same (seed, stream) repeats, neighbours have nothing in common.
    std::set<std::uint64_t> seen;
    double both = 0.0;
    for (std::uint64_t i = 0; i < 20000; ++i) {
        Rng x(9, i), y(9, i), z(9, i + 1), w(10, i);
        const std::uint64_t v = x.next();
        if (y.next() != v) CHECK(false);
        seen.insert(v); seen.insert(w.next());
        z.next();
        both += (x.uniform() - 0.5) * (z.uniform() - 0.5) * 12.0 / 20000.0;
    }
    CHECK(seen.size() == 40000); NEAR(both, 0.0, 4.0 / std::sqrt(20000.0));
}

// ---------------------------------------------------------------------------------------------------- statistics
void statistics() {
    // scipy.stats.norm.cdf / ppf
    const double x[] = {-8.0, -1.0, 0.0, 0.5, 1.959963984540054, 3.0};
    const double px[] = {6.22096057427174e-16, 0.158655253931457, 0.5, 0.691462461274013, 0.975, 0.99865010196837};
    for (int i = 0; i < 6; ++i) NEAR(norm_cdf(x[i]) / px[i], 1.0, 1e-12);
    const double p[] = {1e-12, 0.025, 0.5, 0.9, 0.999};
    const double xp[] = {-7.03448382530113, -1.95996398454005, 0.0, 1.2815515655446, 3.09023230616781};
    for (int i = 0; i < 5; ++i) NEAR(norm_inv(p[i]), xp[i], 1e-10);
    for (double bad : {0.0, 1.0, -0.1, 1.1, kNaN}) CHECK(std::isnan(norm_inv(bad)));

    // Three made-up track records; every number from numpy / scipy (t: the full matrix of Bartlett weights).
    struct Known { int n; std::uint64_t seed; double mean, sharpe, t, skew, kurt, dd, months; };
    const Known known[] = {
        {750, 7, 0.0004, 1.2595319822, 1.84347888922, -0.374613859225, 4.76754414576, 0.17441471309, 0.628571428571},
        {137, 9, 0.0003, -2.43116065385, -1.67095878636, -0.915886997855, 5.61929634151, 0.162967480521, 0.166666666667},
        {1003, 5, 0.0003, 0.0132975332933, 0.0224380669304, -1.33786771543, 8.26847612197, 0.373226496597, 0.510638297872}};
    for (const Known& k : known) {
        at = "returns(" + std::to_string(k.n) + ")";
        const Vec r = returns(k.n, k.seed, k.mean);
        const Perf q = perf(r.data(), k.n);
        CHECK(q.days == k.n);
        NEAR(q.sharpe, k.sharpe, 1e-9); NEAR(sharpe(r.data(), k.n), k.sharpe, 1e-9); NEAR(q.t_stat, k.t, 1e-9);
        NEAR(q.skew, k.skew, 1e-9); NEAR(q.kurt, k.kurt, 1e-9);
        NEAR(q.max_dd, k.dd, 1e-11); NEAR(q.good_months, k.months, 1e-11);
    }
    at = "";
    const Vec a = returns(750, 7, 0.0004), b = returns(750, 8, 0.0);
    const Perf q = perf(a.data(), 750);
    NEAR(q.mean, 0.124927560547, 1e-11); NEAR(q.vol, 0.0991856993811, 1e-11); NEAR(q.worst_day, -0.0326840433687, 1e-12);
    NEAR(prob_sharpe(q, 0.0), 0.98356822945, 1e-9); NEAR(prob_sharpe(q, 1.0), 0.669911076354, 1e-9);
    NEAR(correlation(a.data(), b.data(), 750), -0.00981634475723, 1e-12);
    NEAR(lucky_sharpe(0.5, 85), 1.23644229099, 1e-9); NEAR(lucky_sharpe(0.3, 2), 0.155926603284, 1e-9);
    NEAR(lucky_sharpe(1.0, 1000), 3.25512151365, 1e-9); CHECK(lucky_sharpe(0.5, 1) == 0.0);

    // By hand. Sum so far: 1, -1, -2, 1, -0.5 (%): deepest fall 1 - (-2) = 3. A loss on the first day counts too.
    const double fall[] = {0.01, -0.02, -0.01, 0.03, -0.015}, start[] = {-0.02, 0.01};
    NEAR(perf(fall, 5).max_dd, 0.03, 1e-15); CHECK(perf(fall, 5).worst_day == -0.02);
    NEAR(perf(start, 2).max_dd, 0.02, 1e-15);
    const Vec zero(100, 0.0);
    CHECK(sharpe(zero.data(), 100) == 0.0 && perf(zero.data(), 100).t_stat == 0.0 && perf(zero.data(), 100).max_dd == 0.0);
    for (double same : {0.0001, -0.0003, 0.0007}) {                             // the same amount every day: no risk, whatever rounding leaves
        const Vec v(1500, same);
        CHECK(sharpe(v.data(), 1500) == 0.0 && perf(v.data(), 1500).sharpe == 0.0 && perf(v.data(), 1500).t_stat == 0.0);
        CHECK(boot_sharpe(v.data(), 1500, 50, 20.0, 1).hi == 0.0 && boot_sharpe(v.data(), 1500, 50, 20.0, 1).p_zero == 1.0);
        Mat two(1500, 2);                                                       // beside a strategy without an edge: neither of the two is called good
        Rng r(21);
        for (int t = 0; t < 1500; ++t) { two(t, 0) = same; two(t, 1) = 0.01 * (r.uniform() - 0.5); }
        const Vec lucky = stepdown_pvalues(two, 200, 20.0, 1);
        CHECK(lucky[0] == 1.0 && lucky[1] > 0.05 && spa_pvalue(two, 200, 20.0, 1) > 0.05);
    }
    CHECK(std::isnan(sharpe(fall, 1)) && std::isnan(perf(fall, 1).sharpe) && std::isnan(perf(fall, 0).sharpe));

    // Bootstrap, SPA and PBO, repeated in Python with the same random days (400 resamples, blocks of 10 days, seed 11).
    const Boot o = boot_sharpe(a.data(), 300, 400, 10.0, 11);
    NEAR(o.lo, -0.822263002253, 1e-9); NEAR(o.mid, 1.68288569358, 1e-9); NEAR(o.hi, 4.1255367721, 1e-9);
    NEAR(o.p_zero, 34.0 / 401.0, 1e-12);
    const BootDiff e = boot_sharpe_diff(a.data(), b.data(), 300, 400, 10.0, 11);
    NEAR(e.diff, 3.05479916372, 1e-9); NEAR(e.lo, -0.267085747419, 1e-9); NEAR(e.hi, 6.28470220074, 1e-9);
    NEAR(e.p, 14.0 / 401.0, 1e-12);
    const double mean_spa[] = {0.0006, 0.0012, 0.0003, 0.0015, -0.006, 0.0009};
    const double mean_pbo[] = {0.0003, 0.0014, 0.0005, 0.0008, 0.0011, 0.0002};
    Mat s(300, 6), v(301, 6);
    for (int k = 0; k < 6; ++k) {
        const auto seed = static_cast<std::uint64_t>(k);
        const Vec y = returns(300, 20 + seed, mean_spa[k]), w = returns(301, 40 + seed, mean_pbo[k]);
        for (int t = 0; t < 300; ++t) s(t, k) = y[t];
        for (int t = 0; t < 301; ++t) v(t, k) = w[t];
    }
    NEAR(spa_pvalue(s, 400, 10.0, 11), 142.0 / 401.0, 1e-12);           // 164/401 if the hopeless one counted as a rival
    Mat few(30, 4);                              // 30 days, blocks of 15: many run over the end and go on at the front
    const double mean_few[] = {0.002, 0.0, 0.001, 0.0005};
    for (int k = 0; k < 4; ++k) {
        const Vec y = returns(30, 104 + static_cast<std::uint64_t>(k), mean_few[k]);
        for (int t = 0; t < 30; ++t) few(t, k) = y[t];
    }
    NEAR(spa_pvalue(few, 200, 15.0, 11), 56.0 / 201.0, 1e-12);                  // 41/201 if the variance forgets that
    // Step-down: the best one against the luck of all six, the second best against that of the other five, and so on.
    Vec six = stepdown_pvalues(s, 400, 10.0, 11), four = stepdown_pvalues(few, 200, 15.0, 11);
    for (double& p_value : six) p_value *= 401.0;
    for (double& p_value : four) p_value *= 201.0;
    NEAR_ALL(six.data(), (List{326, 164, 394, 164, 401, 326}), 1e-9); NEAR_ALL(four.data(), (List{56, 60, 60, 60}), 1e-9);
    CHECK(std::isnan(stepdown_pvalues(Mat(19, 3, 0.0), 100, 5.0, 1)[2]) && stepdown_pvalues(Mat(50, 0), 100, 5.0, 1).empty());
    const Pbo z = pbo_cscv(v, 8);
    CHECK(z.splits == 70);                                                     // 8 choose 4
    NEAR(z.pbo, 26.0 / 70.0, 1e-12); NEAR(z.slope, -0.2649056727967685, 1e-9); NEAR(z.loss, 16.0 / 70.0, 1e-12);
    for (int S : {2, 7, 22}) THROWS(pbo_cscv(v, S));
    for (int K : {2, 3}) {                                                      // copies of one strategy: the choice is neither good nor bad
        Mat same(300, K);
        for (int t = 0; t < 300; ++t) for (int k = 0; k < K; ++k) same(t, k) = v(t, 0);
        NEAR(pbo_cscv(same, 8).pbo, 0.5, 1e-12);
    }
    double three = 0.0;                                                         // the median of three is a place of its own: noise must still give one half
    for (int w = 0; w < 300; ++w) {
        Rng q(21, static_cast<std::uint64_t>(w));
        Mat x(160, 3);
        for (double& e : x.a) e = q.normal();
        three += pbo_cscv(x, 8).pbo / 300;
    }
    NEAR(three, 0.5, 0.06);
    THROWS(pbo_cscv(Mat(15, 3, 0.0), 8)); THROWS(pbo_cscv(Mat(100, 1, 0.0), 8));
    CHECK(std::isnan(spa_pvalue(Mat(19, 3, 0.0), 100, 5.0, 1)) && std::isnan(boot_sharpe(a.data(), 19, 100, 5.0, 1).p_zero));
}

// Do the tests of luck tell the truth? Many made-up worlds in which the right answer is known.
void luck() {
    const int worlds = 400, days = 250, K = 6;
    // A share that should be `want`: allow four standard errors plus 1.5 points for the known small bias of short samples.
    auto share = [&](int hits, double want, int line, const char* what) {
        near(static_cast<double>(hits) / worlds, want, 4.0 * std::sqrt(want * (1.0 - want) / worlds) + 0.015, line, what);
    };
    #define SHARE(hits, want) share((hits), (want), __LINE__, #hits)
    int zero05 = 0, zero25 = 0, zero75 = 0, diff05 = 0, diff50 = 0, spa05 = 0, spa25 = 0;
    int t05 = 0, psr05 = 0, inside = 0, found = 0, any05 = 0, wrong05 = 0, best05 = 0;
    double noise = 0.0, skill = 0.0, best = 0.0;
    for (int w = 0; w < worlds; ++w) {
        Rng r(77, static_cast<std::uint64_t>(w));
        Mat x(days, K);                          // six strategies without skill that partly hold the same positions
        Vec a(static_cast<size_t>(days)), b = a, good = a;
        for (int t = 0; t < days; ++t) {
            const double m = r.normal();
            for (int k = 0; k < K; ++k) x(t, k) = 0.005 * m + 0.01 * r.normal();
            a[t] = x(t, 0); b[t] = x(t, 1); good[t] = a[t] + 0.0111803 * 3.0 / std::sqrt(252.0);        // true Sharpe 3
        }
        const auto seed = static_cast<std::uint64_t>(w);
        const double p = boot_sharpe(a.data(), days, 99, 5.0, seed).p_zero, s = spa_pvalue(x, 99, 5.0, seed);
        const double q = boot_sharpe_diff(a.data(), b.data(), days, 99, 5.0, seed).p;
        zero05 += p <= 0.05; zero25 += p <= 0.25; zero75 += p <= 0.75;
        diff05 += q <= 0.05; diff50 += q <= 0.50; spa05 += s <= 0.05; spa25 += s <= 0.25;
        const Perf f = perf(a.data(), days);
        t05 += f.t_stat > 1.645; psr05 += prob_sharpe(f, 0.0) > 0.95;
        const Boot g = boot_sharpe(good.data(), days, 99, 5.0, seed);
        inside += g.lo <= 3.0 && 3.0 <= g.hi; found += g.p_zero <= 0.05;
        noise += pbo_cscv(x, 8).pbo / worlds;
        const Vec none = stepdown_pvalues(x, 99, 5.0, seed);
        any05 += *std::min_element(none.begin(), none.end()) <= 0.05;          // calls at least one of the six good
        for (int t = 0; t < days; ++t) x(t, 2) += 0.004;                       // now one has a yearly Sharpe near 6
        skill += pbo_cscv(x, 8).pbo / worlds;
        Vec one = stepdown_pvalues(x, 99, 5.0, seed);
        best05 += one[2] <= 0.05; one[2] = 1.0;
        wrong05 += *std::min_element(one.begin(), one.end()) <= 0.05;          // ... or one of the five others
        double top = -9.0;
        for (int k = 0; k < 100; ++k) top = std::max(top, r.normal());
        best += top / worlds;
    }
    SHARE(zero05, 0.05); SHARE(zero25, 0.25); SHARE(zero75, 0.75); SHARE(diff05, 0.05); SHARE(diff50, 0.50);
    SHARE(spa05, 0.05); SHARE(spa25, 0.25); SHARE(any05, 0.05); SHARE(wrong05, 0.05); CHECK(best05 > worlds * 99 / 100);
    SHARE(t05, 0.05); SHARE(psr05, 0.05); SHARE(inside, 0.95);
    CHECK(found > worlds * 8 / 10);              // one year with a true Sharpe of 3 (t = 3) is nearly always noticed
    NEAR(noise, 0.5, 0.06); CHECK(skill < 0.02);
    NEAR(lucky_sharpe(1.0, 100), best, 0.08);                                  // the best of 100 lucky ones (exact: 2.508)
    #undef SHARE
}

// A record with a hole proves nothing. It must neither look like a record that earned nothing nor get a good p-value.
void missing_results() {
    Rng r(3);
    Mat x(300, 3);
    for (double& v : x.a) v = 0.01 * r.normal() + 0.001;
    auto column = [&](int k) { Vec v; for (int t = 0; t < x.T; ++t) v.push_back(x(t, k)); return v; };
    const Vec whole = column(1), before = stepdown_pvalues(x, 199, 5.0, 1);
    x(100, 0) = kNaN;
    const Vec hole = column(0), after = stepdown_pvalues(x, 199, 5.0, 1);
    CHECK(after[0] == 1.0 && after[1] <= before[1] && after[2] <= before[2] && after[1] < 1.0);
    CHECK(stepdown_pvalues(Mat(50, 2, kNaN), 99, 5.0, 1) == (Vec{1.0, 1.0}));
    const int n = x.T;
    const Perf p = perf(hole.data(), n);
    CHECK(std::isnan(sharpe(hole.data(), n)) && p.days == n && std::isnan(p.sharpe) && std::isnan(p.t_stat) && std::isnan(p.max_dd));
    CHECK(boot_sharpe(hole.data(), n, 99, 5.0, 1).p_zero == 1.0 && std::isnan(boot_sharpe(hole.data(), n, 99, 5.0, 1).lo));
    CHECK(boot_sharpe_diff(whole.data(), hole.data(), n, 99, 5.0, 1).p == 1.0 && boot_sharpe_diff(hole.data(), whole.data(), n, 99, 5.0, 1).p == 1.0);
    CHECK(std::isnan(prob_sharpe(p, 0.0)));
    THROWS(pbo_cscv(x, 8));
}

// ---------------------------------------------------------------------------------------------------- building blocks
void building_blocks() {
    // ema(3): q = 1/2. Values 1, -, 3: 1; 1; (0.5 x 1 + 3) / (0.5 + 1) = 7/3.
    const Vec e = ema({kNaN, 1.0, kNaN, 3.0}, 3.0);
    NEAR_ALL(e.data(), (List{kNaN, 1.0, 1.0, 7.0 / 3.0}), 1e-15);
    // stdev of 1, 2, 4: mean 7/3, squares 16/9 + 1/9 + 25/9 = 42/9, half of it, root.
    const Vec six = {1.0, 2.0, 4.0, 4.0, 4.0, -2.0};
    NEAR_ALL(sma(six, 3).data(), (List{kNaN, kNaN, 7.0 / 3.0, 10.0 / 3.0, 4.0, 2.0}), 1e-15);
    NEAR_ALL(stdev(six, 3).data(), (List{kNaN, kNaN, std::sqrt(7 / 3.0), std::sqrt(4 / 3.0), 0.0, std::sqrt(12.0)}), 1e-14);
    CHECK(std::isnan(sma({1.0, 2.0}, 3)[1]) && sma({}, 3).empty());
    CHECK(stdev({0.1, 0.1, 0.1}, 3)[2] == 0.0);  // the mean of three times 0.1 is 0.10000000000000002: rounding is no movement
    // rsi(2) of the moves +1, -1, +2 (the first entry is no move). Averages up: 1, 1/2, 1/2 + (2 - 1/2) / 2 = 5/4;
    // down: 0, 1/2, 1/4.
    NEAR_ALL(rsi({9.0, 1.0, -1.0, 2.0}, 2).data(), (List{kNaN, kNaN, 50.0, 100.0 * 1.25 / 1.5}), 1e-12);
    CHECK(rsi({0.0, 0.0, 0.0, 0.0}, 2)[3] == 50.0);
    Rng r(5);
    bool same = true;
    for (int n : {1, 2, 5, 30}) {                 // highest and lowest against the plain way, with many ties
        Vec x(200);
        for (double& v : x) v = r.below(7);
        const Vec hi = moving_max(x, n), lo = moving_min(x, n);
        for (int i = 0; i < 200; ++i) {
            const auto a = x.begin() + std::max(0, i + 1 - n), b = x.begin() + i + 1;                   // the last n values
            same &= i + 1 < n ? std::isnan(hi[i]) && std::isnan(lo[i])
                              : hi[i] == *std::max_element(a, b) && lo[i] == *std::min_element(a, b);
        }
    }
    CHECK(same);

    Panel p = blank(4, 6, 20060102);
    p.cls = {"A", "A", "A", "A", "B", "B"}; p.index_groups();
    CHECK(p.groups == 2 && p.group == (std::vector<int>{0, 0, 0, 0, 1, 1}));
    Derived d = flat(p, 1.0);
    d.live(0, 3) = 0.0;
    Mat m(1, 6);
    m.a = {1.0, 2.0, 6.0, 9.0, 1.0, 2.0};         // the 9 is not live: mean 3, but it is still compared; B has only two
    minus_group_mean(Ctx{p, d}, m, 3);
    NEAR_ALL(m.a.data(), (List{-2.0, -1.0, 3.0, 6.0, kNaN, kNaN}), 1e-15);
    // A signal changes on quotes only and stays until the next one; nothing exists before the first quote.
    p.ok(0, 0) = p.ok(2, 0) = 0.0;
    Mat o(4, 6);
    per_market(Ctx{p, d}, o, [](const Line& s, Vec& y) { for (int k = 0; k < s.n; ++k) y[k] = k + 1; });
    for (int t = 0; t < 4; ++t) NEAR(o(t, 0), (List{kNaN, 1.0, 1.0, 2.0}).begin()[t], 0.0);
    CHECK(o(3, 1) == 4.0);
    // The quotes of one market in a row. The change of the first quote is nobody's profit. Roll yield: 31.749 a year over a
    // volatility of 2 x sqrt(252) = 31.749 a year is 1; never beyond 5; missing stays missing.
    p.ok(1, 1) = 0.0; p.chg(0, 1) = 7.0; p.chg(2, 1) = 3.0;
    for (int t = 0; t < 4; ++t) p.carry(t, 1) = (List{2.0 * std::sqrt(252.0), 1e6, -1e6, kNaN}).begin()[t];
    const Derived twice = flat(p, 2.0);
    const Line s = line_of(Ctx{p, twice}, 1);
    CHECK(s.n == 3 && s.t == (std::vector<int>{0, 2, 3}) && s.chg == (Vec{0.0, 3.0, 0.0}));
    NEAR_ALL(s.carry.data(), (List{1.0, -5.0, kNaN}), 1e-14);

    // blend: 0.6 a + 0.4 b, a missing part is left out, then the average size is brought back to 10 (after 500 values).
    const Panel w = blank(600, 1, 20060102);
    const Derived dw = flat(w, 1.0);
    Mat a(600, 1), b(600, 1);
    Vec mix;
    for (int t = 0; t < 600; ++t) {
        a(t, 0) = 5 + t % 3; b(t, 0) = t % 4 ? -2.0 : kNaN;
        mix.push_back(t % 4 ? 0.6 * a(t, 0) - 0.8 : a(t, 0));
    }
    const Mat f = blend({&a, &b}, Ctx{w, dw}, {0.6, 0.4});
    double sum = 0.0;
    for (int t = 0; t < 600; ++t) {
        sum += mix[t];
        if (t < 499) CHECK(std::isnan(f(t, 0))); else NEAR(f(t, 0), mix[t] * 10.0 * (t + 1) / sum, 1e-11);
    }
    CHECK(rule("ewmac_16").name == "ewmac_16"); THROWS(rule("ewmac_17"));
}

// ---------------------------------------------------------------------------------------------------- derived numbers
void calendar() {
    // Every weekday of 1970-2105 against the calendar that counts day by day.
    const Panel p = blank(136 * 261, 1, 19700101);
    const Derived d = derive(p);
    std::map<int, int> row;
    for (int t = 0; t < p.T; ++t) row[p.date[t]] = t;
    int wrong = 0, no = 0;
    std::vector<int> open;                       // rows of the current month
    auto close_month = [&] {
        const int n = static_cast<int>(open.size());
        for (int i = 0; i < n; ++i) wrong += d.weekdays_left[open[i]] != n - 1 - i;
        open.clear();
    };
    for (Day q; q.ymd() <= p.date.back(); q.next()) {
        if (q.d == 1) { no = 0; close_month(); }
        if (q.w >= 5) continue;
        const int t = row.at(q.ymd());
        open.push_back(t);
        wrong += d.year[t] != q.y || d.month[t] != q.m || d.day[t] != q.d || d.weekday[t] != q.w;
        wrong += d.day_of_month_no[t] != ++no;
    }
    CHECK(wrong == 0); CHECK(p.date.back() > 21000301);
    // Days everybody can look up: crash Monday 1987, leap days 2000 and 2024, the day oil went negative, no 29 Feb in 2100.
    auto weekday = [&](int date) { return d.weekday[row.at(date)]; };
    auto left = [&](int date) { return d.weekdays_left[row.at(date)]; };
    CHECK(weekday(19871019) == 0 && weekday(20000229) == 1 && weekday(20240229) == 3 && weekday(20200420) == 0);
    CHECK(left(20240228) == 1 && left(20230228) == 0 && left(21000226) == 0);
    // Holidays: the number of the session counts rows, the days left count weekdays (the future session list is unknown).
    Panel h = blank(5, 1, 20060102);
    h.date = {20060103, 20060105, 20060131, 20060201, 20070201};
    const Derived e = derive(h);
    CHECK(e.day_of_month_no == (std::vector<int>{1, 2, 3, 1, 1}));
    CHECK(e.weekdays_left == (std::vector<int>{20, 18, 0, 19, 19}));
    for (const auto& [date, times] : {std::pair{19800102, 3.0}, {19941231, 3.0}, {19950101, 2.0}, {20041231, 2.0},
                                      {20050101, 1.0}, {20181231, 1.0}}) CHECK(era_cost(date) == times);
}

// The README's volatility with the weights written out: change i of n counts a_i (1 - a_i+1) ... (1 - a_n), where
// a_i = max(2 / (span + 1), 1 / i).
double slow_vol(const Vec& c) {
    auto part = [&](double span) {
        double s = 0.0, rest = 1.0;
        for (size_t i = c.size(); i > 0; --i) {
            const double a = std::max(2.0 / (span + 1.0), 1.0 / static_cast<double>(i));
            s += rest * a * c[i - 1] * c[i - 1]; rest *= 1.0 - a;
        }
        return std::sqrt(s);
    };
    return 0.7 * part(32.0) + 0.3 * part(2520.0);
}

// The README's derived numbers written a second time; returns the largest difference to the engine's.
double derive_gap(const Panel& p, const Derived& d) {
    Derived o;
    o.sig = o.z = o.cumz = o.adj = Mat(p.T, p.N); o.live = Mat(p.T, p.N, 0.0);
    for (int j = 0; j < p.N; ++j) {
        Vec c, rolls;                            // one entry per change, one per quote
        double sig = kNaN, sum = 0.0, adj = kNaN;
        int last = -1;
        bool cheap = false;
        for (int t = 0; t < p.T; ++t) {
            if (p.ok(t, j) == 1.0) {
                if (last < 0) adj = p.price(t, j);
                else {
                    c.push_back(p.chg(t, j)); adj += c.back();
                    if (has(sig) && sig > 0.0) { o.z(t, j) = std::clamp(c.back() / sig, -8.0, 8.0); sum += o.z(t, j); }
                    if (c.size() >= 40) sig = slow_vol(c);
                }
                rolls.push_back(last < 0 ? 0.0 : p.roll(last, j)); last = t;     // a roll shows when the next quote is there
            }
            o.sig(t, j) = sig; o.adj(t, j) = adj;
            if (c.size() > 40) o.cumz(t, j) = sum;
            if (c.size() < 252 || t - last > 5 || !has(sig) || !(sig > 0.0)) continue;
            const int y = p.date[t] / 10000, era = y < 1995 ? 3 : y < 2005 ? 2 : 1;
            const double risk = sig * p.mult[j] * std::sqrt(252.0), spread = p.half_spread[j] * p.mult[j];
            const double year = std::accumulate(rolls.end() - 252, rolls.end(), 0.0);
            const double trade = (p.fee[j] + spread) / (0.02 * risk), roll = (2.0 * p.fee[j] + spread) / (0.10 * risk);
            const double load = era * std::max(trade, year * roll);
            const double limit = cheap ? 1.5 : 1.0;                             // exactly on it, rounding may decide
            cheap = std::fabs(load / limit - 1.0) < 1e-9 ? d.live(t, j) == 1.0 : load <= limit;
            o.live(t, j) = cheap;
        }
    }
    // The volatility and the price sum are compared relative to their own size: a market may trade at 0.0000001.
    double g = std::max({gap(o.z, d.z), gap(o.cumz, d.cumz), gap(o.live, d.live)});
    for (size_t i = 0; i < o.sig.a.size(); ++i) {
        if (has(o.sig.a[i]) != has(d.sig.a[i]) || has(o.adj.a[i]) != has(d.adj.a[i])) return INFINITY;
        if (has(o.sig.a[i]) && o.sig.a[i] != d.sig.a[i]) g = std::max(g, std::fabs(d.sig.a[i] / o.sig.a[i] - 1.0));
        if (has(o.adj.a[i]) && o.adj.a[i] != d.adj.a[i]) return INFINITY;      // a plain sum: exactly the same
    }
    return g;
}

void derived_numbers() {
    Panel p = blank(300, 1, 20060102);
    for (int t = 0; t < 300; ++t) p.chg(t, 0) = t % 2 ? 2.0 : -2.0;
    p.chg(0, 0) = 99.0;                          // nothing was held before the first quote: this must not count
    p.chg(41, 0) = 4.0; p.ok(42, 0) = 0.0; p.chg(42, 0) = 0.0; p.chg(43, 0) = -100.0;
    const Derived d = derive(p);
    // Every squared change is 4, so both averages are 4 and the volatility is 0.7 x 2 + 0.3 x 2 = 2 from the 40th change on.
    CHECK(std::isnan(d.sig(39, 0))); NEAR(d.sig(40, 0), 2.0, 1e-15);
    // 41st change = 4: z = 4 / 2 = 2. fast = 4 + 2/33 x (16 - 4) = 4.727273, slow = 4 + 1/41 x 12 = 4.292683,
    // sig = 0.7 x 2.174229 + 0.3 x 2.071879 = 2.143524.
    CHECK(std::isnan(d.z(40, 0)) && std::isnan(d.cumz(40, 0)));
    NEAR(d.z(41, 0), 2.0, 1e-15); NEAR(d.cumz(41, 0), 2.0, 1e-15);
    NEAR(d.sig(41, 0), 0.7 * std::sqrt(4.0 + 24.0 / 33.0) + 0.3 * std::sqrt(4.0 + 12.0 / 41.0), 1e-14);
    CHECK(std::isnan(d.z(42, 0)) && d.cumz(42, 0) == d.cumz(41, 0));             // no quote on day 42: all stays as it was
    CHECK(d.sig(42, 0) == d.sig(41, 0) && d.adj(42, 0) == d.adj(41, 0));
    CHECK(d.z(43, 0) == -8.0); NEAR(d.cumz(43, 0), -6.0, 1e-15);                 // limited to 8
    NEAR(d.adj(0, 0), 100.0, 0.0); NEAR(d.adj(43, 0), 100.0 + 4.0 - 100.0, 0.0);  // +2 -2 ... twenty times, then 4 and -100
    CHECK(d.live(252, 0) == 0.0 && d.live(253, 0) == 1.0);                       // 252 changes, one day without a quote

    // Silence: held for 5 rows without a quote, not for 6, and again as soon as a quote is back.
    Panel q = blank(280, 1, 20060102);
    for (int t = 0; t < 280; ++t) {
        q.chg(t, 0) = t % 2 ? 2.0 : -2.0;
        if (t > 260 && t < 270) q.ok(t, 0) = q.chg(t, 0) = 0.0;
    }
    const Derived s = derive(q);
    for (const auto& [t, live] : {std::pair{251, 0.0}, {252, 1.0}, {265, 1.0}, {266, 0.0}, {269, 0.0}, {270, 1.0}})
        CHECK(s.live(t, 0) == live);
    CHECK(derive(blank(300, 1, 20060102)).live(299, 0) == 0.0);                  // a price that never moves cannot be sized

    // One trade may cost 2% of a year's risk: 0.02 x 2 x 10 x sqrt(252) = $6.35. With $2.10 it is fine at three times the
    // cost (6.30), $2.20 waits for 1995 (4.40), and 0.32 points x 10 = $3.20 waits for 2005.
    Panel c = blank(3300, 3, 19930101);
    for (int t = 0; t < c.T; ++t) for (int j = 0; j < 3; ++j) c.chg(t, j) = t % 2 ? 2.0 : -2.0;
    c.fee = {2.1, 2.2, 0.0}; c.half_spread = {0.0, 0.0, 0.32};
    const Derived e = derive(c);
    NEAR(trade_cost(c, 2, 19990101), 6.4, 1e-14);
    for (int j = 0; j < 3; ++j) {
        const int from = j == 0 ? 252 : c.row_from(j == 1 ? 19950101 : 20050101);
        int wrong = 0;
        for (int t = 0; t < c.T; ++t) wrong += (e.live(t, j) == 1.0) != (t >= from);
        CHECK(wrong == 0);
    }
    // A year of rolls may cost 10% of a year's risk = $31.75: 15 rolls at 0.2 points x 10 = $2 are fine, 16 are not. Who is
    // in may stay up to 1.5 times that ($47.62): 23 rolls are fine, 24 are not. A roll counts from the next quote on and for
    // 252 quotes. Rolls on days 1-16 (15 of them count on day 254) and 270-293 (all 24 on day 294, on day 531 only 15).
    Panel o = blank(600, 1, 20060102);
    o.fee = {0.0}; o.half_spread = {0.2};
    for (int t = 0; t < 600; ++t) {
        o.chg(t, 0) = t % 2 ? 2.0 : -2.0; o.roll(t, 0) = (t >= 1 && t <= 16) || (t >= 270 && t <= 293);
    }
    const Derived y = derive(o);
    int wrong = 0;
    for (int t = 0; t < 600; ++t) wrong += (y.live(t, 0) == 1.0) != ((t >= 254 && t < 294) || t >= 531);
    CHECK(wrong == 0);
    c.fee[0] = 1.0; c.half_spread[0] = 0.05;                                    // a roll: 2 x 1 + 0.05 x 10, twice that in 1999
    NEAR(roll_cost(c, 0, 19990101), 5.0, 1e-15); NEAR(roll_cost(c, 0, 20050101), 2.5, 1e-15);
    const Panel m = market(1500, 19980101, 4);
    CHECK(derive_gap(m, derive(m)) < 1e-10);
}

void forecast_scale() {
    // 600 values of size 2 (signs mixed) and one of 12 on day 550. The 500th value is the first that can be scaled: x 5.
    const int T = 600;
    Derived d;
    d.live = Mat(T, 2, 1.0);
    Mat f(T, 2);
    for (int t = 0; t < T; ++t) { f(t, 0) = t % 2 ? 2.0 : -2.0; f(t, 1) = 1e6; d.live(t, 1) = 0.0; }    // market 2: not live
    f(550, 0) = 12.0; f(560, 0) = kNaN;
    Mat raw = f;
    scale_forecast(f, d);
    CHECK(std::isnan(f(498, 0))); NEAR(f(499, 0), 10.0, 1e-13); NEAR(f(500, 0), -10.0, 1e-13);
    CHECK(f(550, 0) == 20.0);                                                  // 12 x 5510 / 1112 = 59.6, limited to 20
    NEAR(f(551, 0), 2.0 * 10.0 * 552.0 / 1114.0, 1e-13);                       // 551 x 2 + 12 = 1114: the day itself counts
    CHECK(std::isnan(f(560, 0))); NEAR(f(561, 0), 2.0 * 10.0 * 561.0 / 1132.0, 1e-13);     // a missing value does not count
    for (double& x : raw.a) x *= -3.0;           // a signal in other units and upside down
    Mat g = raw;
    scale_forecast(g, d);
    for (double& x : g.a) x = -x;
    CHECK(gap(f, g) < 1e-14);

    // Shares: groups of 4 and 1 get sqrt(4) : sqrt(1) = 2/3 : 1/3, so 1/6 each and 1/3. Not live or no opinion = not there.
    Panel p = blank(1, 7, 20060102);
    p.cls = {"A", "A", "A", "A", "B", "B", "C"}; p.index_groups();
    d.live = Mat(1, 7, 1.0); d.live(0, 5) = 0.0;
    Mat w(1, 7, 0.0);                            // a forecast of zero is an opinion
    w(0, 6) = kNaN;
    double s[7];
    risk_shares(p, d, w, 0, s);
    const double sixth = 1.0 / 6.0;
    NEAR_ALL(s, (List{sixth, sixth, sixth, sixth, 2.0 * sixth, 0.0, 0.0}), 1e-15);
    w = Mat(1, 7);
    risk_shares(p, d, w, 0, s);
    for (double x : s) CHECK(x == 0.0);
}

// ---------------------------------------------------------------------------------------------------- backtest by hand
// The numbers are easy: one contract moves $20 a day (mult 10 x sig 2), costs $1.50 to trade (1 + 0.05 x 10) and $2.50 to
// roll (2 x 1 + 0.5). The account has $64,000 and a risk of 1/64 a day = $1,000, so an average position (forecast 10) in the
// only market is 1000 / 20 = 50 contracts. `scale` may not go above 1 and is known after one day of (paper) profit.
struct Tiny {
    Panel p;
    Derived d;
    Mat f;
    SimCfg c;
    explicit Tiny(int T, int N = 1, int from = 20060102) : p(blank(T, N, from)), d(flat(p, 2.0)), f(T, N, 10.0) {
        c.capital = 64000.0; c.vol_target = std::sqrt(252.0) / 64.0; c.max_scale = 1.0; c.scale_min_obs = 1;
        for (int j = 0; j < N; ++j) p.chg(1, j) = p.chg(2, j) = 0.5;
    }
    SimResult run() const { return simulate(p, d, f, c, 0, p.T); }
    void expect(const SimResult& r, List held, List gross, List cost, int line) const {      // first market; dollars
        Vec g = r.gross, k = r.cost, h;
        for (double& x : g) x *= c.capital;
        for (double& x : k) x *= c.capital;
        for (int t = 0; t < p.T; ++t) h.push_back(r.held(t, 0));
        near_all(h.data(), held, 1e-10, line, "contracts");
        near_all(g.data(), gross, 1e-9, line, "profit");
        near_all(k.data(), cost, 1e-9, line, "cost");
    }
};
#define EXPECT(tiny, held, gross, cost) (tiny).expect((tiny).run(), held, gross, cost, __LINE__)

void backtest_by_hand() {
    {   // Buy, hold, roll. The forecast of day 0 would first earn on day 2: 50 x 10 x 0.5 = $250. Now the strategy's own risk
        // is known, so the first order leaves on day 2 and is filled on day 3: 50 wanted, zone 45..55, so 45 are bought.
        at = "hold and roll";
        Tiny k(8);
        k.p.chg.a = {0, 1, 0.5, -0.25, 1, 2, -1, 0}; k.p.roll(5, 0) = 1.0;
        const SimResult r = k.run();
        k.expect(r, {0, 0, 0, 45, 45, 45, 45, 45}, {0, 0, 0, 0, 450, 900, -450, 0},
                 {0, 0, 0, 67.5, 0, 112.5, 0, 0}, __LINE__);
        NEAR(r.leverage[3], 45.0 * 100.0 * 10.0 / 64000.0, 1e-13); CHECK(r.leverage[2] == 0.0);
        NEAR(r.turnover, 0.9 * 252.0 / 8.0, 1e-10); NEAR(r.trades, 252.0 / 8.0, 1e-10);         // 45 of 50 = 0.9 in 8 days
        k.p.roll(5, 0) = 0.0; k.p.roll(3, 0) = 1.0;                              // roll on the day of the trade: 67.5 + 112.5
        EXPECT(k, (List{0, 0, 0, 45}), (List{0, 0, 0, 0}), (List{0, 0, 0, 180}));
        k.c.roll_spreads = 2.0;                                                  // two orders: 2 x 1 + 2 x 0.5 = $3 each
        EXPECT(k, (List{0, 0, 0, 45}), (List{0, 0, 0, 0}), (List{0, 0, 0, 202.5}));
        // The orders for the day after the last one: 50 wanted, hold what is between 45 and 55.
        CHECK(r.next_want.size() == 1); NEAR(r.next_want[0], 50.0, 1e-10);
        NEAR(r.next_lo[0], 45.0, 1e-10); NEAR(r.next_hi[0], 55.0, 1e-10);
    }
    {   // No quote on days 3 and 5: the first order waits until day 4. The forecast turns on day 4, day 5 has no quote and its
        // move is booked on day 6, when 45 + 45 contracts are sold (90 x 1.50 = $135).
        at = "missing quotes";
        Tiny k(8);
        k.p.chg.a = {0, 1, 0.5, 0, 1, 0, 2, -1}; k.p.ok(3, 0) = k.p.ok(5, 0) = 0.0;
        for (int t = 4; t < 8; ++t) k.f(t, 0) = -10.0;
        EXPECT(k, (List{0, 0, 0, 0, 45, 45, -45, -45}), (List{0, 0, 0, 0, 0, 0, 900, 450}),
               (List{0, 0, 0, 0, 67.5, 0, 135, 0}));
    }
    {   // The no-trade zone is the wanted position +- 5. Wanted from day 3 on: 50, 45, 60, 55, 20, 0, -100, none, 125 -> 100.
        at = "no-trade zone";
        Tiny k(12);
        k.f.a = {10, 10, 10, 9, 12, 11, 4, 0, -20, kNaN, 25, 25};
        EXPECT(k, (List{0, 0, 0, 45, 45, 55, 55, 25, 5, -95, 0, 95}), (List{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}),
               (List{0, 0, 0, 67.5, 0, 15, 0, 45, 30, 150, 142.5, 142.5}));
        k.c.buffer = 0.0;
        EXPECT(k, (List{0, 0, 0, 50, 45, 60, 55, 20, 0, -100, 0, 100}), (List{}), (List{}));
    }
    {   // Whole contracts with $100 a day = 5 contracts. Zones 4.5..5.5 -> 5..6; 3..4; -5.5..-4.5 -> -6..-5; 0..1;
        // 0.5..1.5 -> 1..2: halves go away from zero.
        at = "whole contracts";
        Tiny k(8);
        k.c.capital = 6400.0; k.c.whole_contracts = true; k.f.a = {10, 10, 10, 7, -10, 1, 2, 2};
        EXPECT(k, (List{0, 0, 0, 5, 4, -5, 0, 1}), (List{0, 0, 0, 0, 0, 0, 0, 0}),
               (List{0, 0, 0, 7.5, 1.5, 13.5, 7.5, 1.5}));
        const SimResult r = k.run();
        CHECK(r.next_lo[0] == 1.0 && r.next_hi[0] == 2.0);
    }
    for (int lag : {0, 1, 2}) {   // the first paper profit comes 1 + lag days after day 0, the fill `lag` days after that
        at = "lag " + std::to_string(lag);
        Tiny k(14);
        k.c.lag = lag;
        for (int t = 1; t < 14; ++t) k.p.chg(t, 0) = 0.5;
        for (int t = 9; t < 14; ++t) k.f(t, 0) = -10.0;
        const SimResult r = k.run();
        for (int t = 0; t < 14; ++t) {
            NEAR(r.held(t, 0), t < 1 + 2 * lag ? 0.0 : t < 9 + lag ? 45.0 : -45.0, 1e-10);
            NEAR(r.gross[t] * k.c.capital, t < 2 + 2 * lag ? 0.0 : t < 10 + lag ? 225.0 : -225.0, 1e-9);     // 45 x 10 x 0.5
        }
    }
    for (double stress : {0.0, 1.0, 2.0}) {
        // Older days cost more: bought on Friday 1994-12-30 at three times $67.50, rolled on Monday 1995-01-02 at twice
        // $112.50; ten years later at twice and once.
        at = "eras and cost_mult " + std::to_string(stress);
        for (int year : {1994, 2004}) {
            Tiny k(6, 1, year * 10000 + 1227);                                   // 27 Dec: Tuesday 1994, Monday 2004
            k.c.cost_mult = stress; k.p.chg(4, 0) = 1.0;
            const bool old = year == 1994;
            const int fill = 3, roll = old ? 4 : 5;                              // 30 Dec and the first day of January
            CHECK(k.p.date[fill] == year * 10000 + 1230 && k.p.date[roll] / 10000 == year + 1);
            k.p.roll(roll, 0) = 1.0;
            const SimResult r = k.run();
            NEAR(r.cost[fill] * k.c.capital, (old ? 202.5 : 135.0) * stress, 1e-9);
            NEAR(r.cost[roll] * k.c.capital, (old ? 225.0 : 112.5) * stress, 1e-9);
            NEAR(r.gross[4] * k.c.capital, 450.0, 1e-9);
            NEAR(r.net[4] * k.c.capital, 450.0 - (old ? 225.0 * stress : 0.0), 1e-9);
        }
    }
    {   // Two markets share the risk: 25 contracts each, zone 22.5..27.5. The first one stops being live on day 5: on day 6
        // the second doubles to 45, but the first has no quote that day and is closed on day 7 (22.5 x 1.50 = $33.75 each).
        at = "no longer live";
        Tiny k(9, 2);
        for (int t = 5; t < 9; ++t) k.d.live(t, 0) = 0.0;
        k.p.ok(6, 0) = 0.0;
        EXPECT(k, (List{0, 0, 0, 22.5, 22.5, 22.5, 22.5, 0, 0}), (List{0, 0, 0, 0, 0, 0, 0, 0, 0}),
               (List{0, 0, 0, 67.5, 0, 0, 33.75, 33.75, 0}));
        const SimResult r = k.run();
        NEAR(r.held(6, 1), 45.0, 1e-10);
        // Turnover: 0.9 + 0.9 average positions on day 3 and 22.5 of 50 on day 6 (closing a market that is not live has no
        // size to compare with) = 2.25 in 9 days, over 5 + 9 market-days = 14/9 markets on average.
        NEAR(r.turnover, 2.25 * 252.0 / 14.0, 1e-10); NEAR(r.trades, 4.0 * 252.0 / 9.0, 1e-10);
    }
    {   // Groups of 4 and 1: shares 1/6 and 1/3 of $1,000, over $20, at 90% (edge of the zone).
        at = "risk groups";
        Tiny k(5, 5);
        k.p.cls = {"A", "A", "A", "A", "B"}; k.p.index_groups();
        const SimResult r = k.run();
        for (int j = 0; j < 5; ++j) NEAR(r.held(3, j), j < 4 ? 7.5 : 15.0, 1e-12);
    }
    for (double way : {1.0, -1.0}) {
        // Sizing with correlations: two markets that always move alike, or against each other, which is known after 60 days.
        // Until then each gets 1000 / (sqrt(2) x 20) = 35.4 contracts. Half of the correlation counts: x + x / 2 = 1 makes it
        // 2/3 of that, x - x / 2 = 1 twice as much.
        at = "correlated markets " + std::to_string(way);
        Tiny k(62, 2);
        k.c.own = 0.5; k.c.buffer = 0.0;
        for (int t = 0; t < 62; ++t) k.d.z(t, 1) = way * k.d.z(t, 0);
        const SimResult r = k.run();
        const double each = 50.0 / std::sqrt(2.0), then = way > 0.0 ? each / 1.5 : each * 2.0;
        for (int j : {0, 1}) { NEAR(r.held(59, j), each, 1e-9); NEAR(r.held(60, j), then, 1e-9); }
    }
    {   // A moves with B, A with C, but B against C, each pair seen on 60 days on which the third market had no quote. No three
        // markets can do that: an error, not a position.
        at = "impossible correlations";
        Tiny k(181, 3);
        k.c.own = 0.2;
        for (int t = 0; t < 180; ++t) { if (t >= 120) k.d.z(t, 2) = -2.0; k.d.z(t, 2 - t / 60) = kNaN; }
        THROWS(k.run());
    }
    {   // A zone that grows with the cube root of the costs. A trade for 8 times 0.15% of a year's risk doubles it: 10 of 50
        // contracts. Another 8 times doubles it again; at most 5 times, at least half of 10%.
        at = "zone and costs";
        Tiny k(4);
        k.c.cost_buffer = true; k.p.half_spread[0] = 0.0; k.p.fee[0] = 8.0 * 0.0015 * 20.0 * std::sqrt(252.0);
        for (const auto& [stress, held] : {std::pair{0.0, 47.5}, {1.0, 40.0}, {8.0, 30.0}, {1000.0, 25.0}}) {
            k.c.cost_mult = stress;
            NEAR(k.run().held(3, 0), held, 1e-9);
        }
    }
    {   // The scale. Days count half as much for every day of age, two days are needed, the limit is 4. Paper profit: $2,000
        // on day 2, $1,000 on day 3, then nothing. Mean square on day 3: (0.5 x 2000^2 + 1000^2) / 1.5 = 2 million, so the
        // scale is 1000 / sqrt(2 million) = sqrt(0.5). Later the profit halves away: sqrt(1.75 / 1.5), sqrt(1.875 / 0.75),
        // sqrt(1.9375 / 0.375), sqrt(1.96875 / 0.1875), then sqrt(21.2) = 4.6 -> 4. Position = 90% of 50 x scale.
        at = "scale";
        Tiny k(11);
        k.c.scale_halflife = 1.0; k.c.scale_min_obs = 2; k.c.max_scale = 4.0;
        k.p.chg.a = {0, 0, 4, 2, 0, 0, 0, 0, 0, 0, 0};
        const SimResult r = k.run();
        const double want[] = {0.0, 0.0, 0.0, 0.0, 0.5, 1.75 / 1.5, 2.5, 1.9375 / 0.375, 10.5, 16.0, 16.0};
        for (int t = 0; t < 11; ++t) NEAR(r.held(t, 0), 45.0 * std::sqrt(want[t]), 1e-9);
    }
    {   // Only days with a paper position count: without a forecast on days 3-5 the scale of day 8 rests on days 2-4 and 8.
        at = "scale with a pause";
        Tiny k(11);
        k.c.scale_halflife = 1.0; k.c.max_scale = 4.0; k.p.chg.a = {0, 0, 4, 2, 1, 7, 7, 7, 2, 0, 0};
        for (int t = 3; t <= 5; ++t) k.f(t, 0) = kNaN;
        // $2,000, $1,000, $500 and $1,000: (4 / 8 + 1 / 4 + 0.25 / 2 + 1) million / 1.875 = 1 million, so the scale is 1.
        NEAR(k.run().held(9, 0), 45.0, 1e-9);
    }
    at = "part of the days";
    Tiny k(10);
    k.p.chg(6, 0) = 1.0;
    const SimResult r = simulate(k.p, k.d, k.f, k.c, 5, 7);                      // starts flat although the past is known
    k.expect(r, {0, 0, 0, 0, 0, 45, 45, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 450, 0, 0, 0},
             {0, 0, 0, 0, 0, 67.5, 0, 0, 0, 0}, __LINE__);
    CHECK(r.first == 5 && r.last == 7);
    const SimResult none = simulate(k.p, k.d, k.f, k.c, 4, 4);
    CHECK(none.turnover == 0.0 && none.trades == 0.0 && none.net == Vec(10, 0.0));
    THROWS(simulate(k.p, k.d, Mat(9, 1), k.c, 0, 10)); THROWS(simulate(k.p, k.d, Mat(10, 2), k.c, 0, 10));
    for (const auto& [from, to] : {std::pair{-1, 10}, {0, 11}, {6, 5}}) THROWS(simulate(k.p, k.d, k.f, k.c, from, to));
    k.c.lag = -1;
    THROWS(k.run());
}

// ---------------------------------------------------------------------------------------------------- backtest laws
// The README's trading rules written a second time, in the plainest way (the scale looks back over all days every day).
// Positions before scaling, and the same for an average forecast: risk shared by groups, or by solving the equations with the
// correlations. `pivot` is the smallest number the elimination divides by: at 0 the equations have no solution.
struct Sizes { Mat unit, avg; double pivot = 1.0; };

Sizes slow_sizes(const Panel& p, const Derived& d, const Mat& f, const SimCfg& c) {
    const int N = p.N;
    Sizes o{Mat(p.T, N, 0.0), Mat(p.T, N, 0.0)};
    Mat ab(N, N, 0.0), aa = ab, both = ab;       // of the pair (i, k): sum of a b, sum of a a, number of common days
    Vec size(static_cast<size_t>(N), 0.0), weight = size;
    const double day = c.capital * c.vol_target / std::sqrt(252.0), q = std::pow(0.5, 1.0 / c.corr_halflife);
    auto solve = [&](int t, const std::vector<int>& who) {                       // Gauss-Jordan, the forecasts on the right
        const int n = static_cast<int>(who.size());
        Mat m(n, n + 1);
        for (int a = 0; a < n; ++a) {
            for (int b = 0; b < n; ++b) {
                const int i = who[a], k = who[b];
                const double sizes = std::sqrt(aa(i, k) * aa(k, i));
                const bool known = both(i, k) >= 60.0 && sizes > 0.0;
                m(a, b) = a == b ? 1.0 : known ? (1.0 - c.own) * ab(i, k) / sizes : 0.0;
            }
            m(a, n) = std::clamp(f(t, who[a]), -20.0, 20.0) / 10.0;
        }
        for (int a = 0; a < n; ++a) {
            o.pivot = std::min(o.pivot, m(a, a));
            for (int b = 0; b < n; ++b) {
                const double r = b == a ? 0.0 : m(b, a) / m(a, a);
                for (int k = 0; k <= n; ++k) m(b, k) -= r * m(a, k);
            }
        }
        return m;
    };
    for (int t = 0; t < p.T; ++t) {
        std::map<int, int> n;                                                    // risk group -> its markets today
        std::vector<int> live, who;
        for (int j = 0; j < N; ++j) {
            if (d.live(t, j) != 1.0) continue;
            live.push_back(j);
            if (has(f(t, j))) { who.push_back(j); ++n[p.group[j]]; }
        }
        if (c.own > 0.0) {
            for (int i = 0; i < N; ++i) for (int k = 0; k < N; ++k) {
                if (!has(d.z(t, i)) || !has(d.z(t, k))) continue;
                const double x = std::clamp(d.z(t, i), -4.0, 4.0), y = std::clamp(d.z(t, k), -4.0, 4.0);
                ab(i, k) = q * ab(i, k) + x * y; aa(i, k) = q * aa(i, k) + x * x; both(i, k) += 1.0;
            }
            if (who.size() < live.size()) solve(t, live);                        // the engine prepares these equations as well
            const Mat m = solve(t, who);
            for (int a = 0; a < m.T; ++a) {
                const int j = who[a];
                const double x = m(a, m.T) / m(a, a), one = day / (std::sqrt(m.T) * p.mult[j] * d.sig(t, j));
                size[j] = std::pow(0.5, 1.0 / 126.0) * size[j] + std::fabs(x);
                weight[j] = std::pow(0.5, 1.0 / 126.0) * weight[j] + 1.0;
                o.unit(t, j) = one * x; o.avg(t, j) = one * std::max(size[j] / weight[j], 1e-9);
            }
            continue;
        }
        double roots = 0.0;
        for (const auto& [g, k] : n) roots += std::sqrt(k);
        for (int j : who) {
            o.avg(t, j) = day / std::sqrt(n[p.group[j]]) / roots / (p.mult[j] * d.sig(t, j));
            o.unit(t, j) = o.avg(t, j) * std::clamp(f(t, j), -20.0, 20.0) / 10.0;
        }
    }
    return o;
}

struct Slow { Mat held; Vec gross, cost; double pivot; };

Slow slow_simulate(const Panel& p, const Derived& d, const Mat& f, const SimCfg& c, int first, int last) {
    const auto days = static_cast<size_t>(p.T);
    const Sizes z = slow_sizes(p, d, f, c);
    Vec paper(days, kNaN), scale(days, 0.0);     // paper = profit of the unscaled strategy; NaN = no position that day
    for (int t = 0; t < p.T; ++t) {
        const int from = t - 1 - c.lag;
        for (int j = 0; from >= 0 && j < p.N; ++j) {
            if (z.unit(from, j) == 0.0) continue;
            paper[t] = (has(paper[t]) ? paper[t] : 0.0) + z.unit(from, j) * p.mult[j] * p.chg(t, j) / c.capital;
        }
        double num = 0.0, den = 0.0, weight = 1.0;
        int seen = 0;
        for (int s = t; s >= 0; --s) {
            if (!has(paper[s])) continue;
            num += weight * paper[s] * paper[s]; den += weight; ++seen;
            weight *= std::pow(0.5, 1.0 / c.scale_halflife);
        }
        if (seen < c.scale_min_obs || !(num > 0.0)) continue;
        scale[t] = std::min(c.max_scale, c.vol_target / std::sqrt(252.0) / std::sqrt(num / den));
    }
    auto era = [&](int t) { return p.date[t] < 19950101 ? 3.0 : p.date[t] < 20050101 ? 2.0 : 1.0; };
    Slow o{Mat(p.T, p.N, 0.0), Vec(days, 0.0), Vec(days, 0.0), z.pivot};
    for (int j = 0; j < p.N; ++j) {
        const double spread = p.half_spread[j] * p.mult[j], side = p.fee[j] + spread;
        double h = 0.0;
        for (int t = first; t < last; ++t) {
            o.gross[t] += h * p.mult[j] * p.chg(t, j) / c.capital;
            double fees = 0.0;
            if (const int s = t - c.lag; s >= 0 && p.ok(t, j) == 1.0) {
                double zone = c.buffer;
                if (c.cost_buffer && z.avg(s, j) > 0.0) {
                    const double risk = d.sig(s, j) * p.mult[j] * std::sqrt(252.0);
                    zone *= std::clamp(std::pow(c.cost_mult * side * era(s) / (0.0015 * risk), 1.0 / 3.0), 0.5, 5.0);
                }
                double lo = (z.unit(s, j) - zone * z.avg(s, j)) * scale[s];
                double hi = (z.unit(s, j) + zone * z.avg(s, j)) * scale[s];
                if (c.whole_contracts) { lo = std::round(lo); hi = std::round(hi); }
                fees += std::fabs(std::clamp(h, lo, hi) - h) * side;
                h = std::clamp(h, lo, hi);
            }
            if (p.roll(t, j) == 1.0) fees += std::fabs(h) * (2.0 * p.fee[j] + c.roll_spreads * spread);
            o.cost[t] += fees * era(t) * c.cost_mult / c.capital;
            o.held(t, j) = h;
        }
    }
    return o;
}

// Laws every backtest must obey, whatever the data.
void check_laws(const Panel& p, const Derived& d, const Mat& f, const SimCfg& c, int first, int last) {
    const Slow o = slow_simulate(p, d, f, c, first, last);
    // Correlations of markets that hardly share a day can contradict each other. That must be an error, not a position.
    if (o.pivot < 1e-6) { if (o.pivot < -1e-6) THROWS(simulate(p, d, f, c, first, last)); return; }
    const SimResult r = simulate(p, d, f, c, first, last);
    double sum = 0.0, split = 0.0, size = 1e-300;
    bool finite = has(r.turnover) && has(r.trades), still = true, paid = true;
    for (int t = 0; t < p.T; ++t) {
        double s = 0.0;
        for (int j = 0; j < p.N; ++j) {
            s += r.pnl(t, j);
            finite &= has(r.pnl(t, j)) && has(r.held(t, j));
            if (t > first && t < last && p.ok(t, j) != 1.0) still &= r.held(t, j) == r.held(t - 1, j);   // no quote, no trade
            if (t < first || t >= last) still &= r.held(t, j) == 0.0;
        }
        finite &= has(r.net[t]) && has(r.gross[t]) && has(r.leverage[t]);
        paid &= r.cost[t] >= 0.0;
        size = std::max({size, std::fabs(r.gross[t]), r.cost[t]});
        sum = std::max(sum, std::fabs(s - r.net[t])); split = std::max(split, std::fabs(r.gross[t] - r.cost[t] - r.net[t]));
    }
    CHECK(finite); CHECK(still); CHECK(paid); CHECK(sum <= 1e-12 * size); CHECK(split <= 1e-12 * size);
    double worst = 0.0;
    for (int t = 0; t < p.T; ++t)
        worst = std::max({worst, std::fabs(o.gross[t] - r.gross[t]), std::fabs(o.cost[t] - r.cost[t])});
    CHECK(gap(o.held, r.held) < 1e-9); CHECK(worst <= 1e-9 * size + 1e-16);

    SimCfg e = c;
    e.cost_mult = 0.0;                                                          // free trading: net is gross
    const SimResult gratis = simulate(p, d, f, e, first, last);
    CHECK(gratis.net == gratis.gross && gratis.cost == Vec(static_cast<size_t>(p.T), 0.0));
    if (!c.cost_buffer) {                                                       // costs do not change the trades
        e.cost_mult = 2.0 * c.cost_mult;
        const SimResult dear = simulate(p, d, f, e, first, last);
        Vec twice = r.cost;
        for (double& x : twice) x *= 2.0;
        CHECK(dear.cost == twice && dear.gross == r.gross && dear.held.a == r.held.a && gratis.gross == r.gross);
    }
    Mat minus = f;
    for (double& x : minus.a) x = -x;
    const SimResult back = simulate(p, d, minus, c, first, last);              // the opposite forecast earns the opposite
    Vec flip = back.gross;
    for (double& x : flip) x = -x;
    CHECK(flip == r.gross && back.cost == r.cost);
    if (!c.whole_contracts) {                                                   // twice the money and contracts, same return
        e = c; e.capital = 2.0 * c.capital;
        const SimResult rich = simulate(p, d, f, e, first, last);
        Mat half = rich.held;
        for (double& x : half.a) x *= 0.5;
        CHECK(rich.net == r.net && rich.cost == r.cost && half.a == r.held.a);
    }
    // The orders for the next session are what the backtest does there: leave out the last day and compare.
    const int t = last - 1;
    if (t <= first) return;
    const Panel q = p.head(t);
    Mat g(t, p.N);
    std::copy_n(f.a.begin(), g.a.size(), g.a.begin());
    const SimResult s = simulate(q, derive(q), g, c, first, t);
    bool same = true;
    if (c.lag == 0 || t < c.lag) {
        // No orders: with lag 0 they need the forecast of the day itself, and with fewer days than the lag no forecast is old
        // enough yet, so the backtest cannot hold anything either.
        for (int j = 0; j < p.N; ++j) same &= t >= c.lag || r.held(t, j) == 0.0;
        CHECK(s.next_lo.empty() && same);
        return;
    }
    for (int j = 0; j < p.N; ++j) {
        const double now = r.held(t - 1, j), lo = s.next_lo[j], hi = s.next_hi[j];
        same &= r.held(t, j) == (p.ok(t, j) != 1.0 ? now : now < lo ? lo : now > hi ? hi : now);
        if (!c.whole_contracts) same &= lo <= s.next_want[j] && s.next_want[j] <= hi;
    }
    CHECK(same);
}

// The settings of the traders' league: positions that know the correlations, a zone that grows with the costs.
SimCfg league() {
    SimCfg c;
    c.own = 0.5; c.cost_buffer = true; c.buffer = 0.2;
    return c;
}

void backtest_laws() {
    const Panel p = market(1500, 19980101, 5);
    const Derived d = derive(p);
    const Mat trend = forecast(rule("ewmac_16"), Ctx{p, d});
    SimCfg c;
    at = "ewmac_16"; check_laws(p, d, trend, c, 0, p.T);
    c.lag = 0; c.whole_contracts = true; c.capital = 1e5;
    at = "carry_20, lag 0, whole contracts"; check_laws(p, d, forecast(rule("carry_20"), Ctx{p, d}), c, 300, 1400);
    Rng r(8);
    Mat f(p.T, p.N);                             // random opinions, some missing, on some days none at all
    for (int t = 0; t < p.T; ++t) for (int j = 0; j < p.N; ++j) if (t % 9 && r.uniform() < 0.8) f(t, j) = 12.0 * r.normal();
    c = SimCfg(); c.lag = 2; c.scale_halflife = 20.0; c.buffer = 0.3; c.max_scale = 1.5;
    at = "random forecasts, lag 2"; check_laws(p, d, f, c, 0, p.T);
    at = "league settings, opinions on all markets"; check_laws(p, d, trend, league(), 0, p.T);
    c = league(); c.lag = 2; c.cost_mult = 3.0; c.roll_spreads = 2.0; c.corr_halflife = 60.0;
    at = "league settings, random forecasts"; check_laws(p, d, f, c, 200, 1300);
    at = "";

    // In the long run the risk target of 10% a year is met (not exactly: the zone and the lag blur it a little).
    const SimResult s = simulate(p, d, trend, SimCfg(), 0, p.T);
    NEAR(perf(s.gross.data() + 400, p.T - 400).vol, 0.10, 0.015);
    // No look-ahead in the profit either: junk after day 900, or no days at all after it, changes nothing up to day 900. (The
    // costs of day 900 depend on whether the contracts are rolled at its close, which only the next day shows.)
    const Panel junk = p.scrambled_after(900, 3), cut = p.head(901);
    const Derived dj = derive(junk), dc = derive(cut);
    for (const SimCfg& k : {SimCfg(), league()}) {
        const SimResult full = simulate(p, d, trend, k, 0, p.T);
        const SimResult sj = simulate(junk, dj, forecast(rule("ewmac_16"), Ctx{junk, dj}), k, 0, p.T);
        const SimResult sc = simulate(cut, dc, forecast(rule("ewmac_16"), Ctx{cut, dc}), k, 0, 901);
        for (const SimResult* o : {&sj, &sc}) CHECK(same_bits(full.net, o->net, 900) && same_bits(full.gross, o->gross, 901) && same_bits(full.held, o->held, 901));
        CHECK(!same_bits(full.net, sj.net, p.T));
    }
}

// ---------------------------------------------------------------------------------------------------- every rule
// What one market has shown so far, one entry per quote. The second version of the rules below is computed from nothing else,
// so it cannot look ahead.
struct Past {
    Vec adj, chg, sig, z, cumz, yield, vol, line, place, calm;
    double turtle = 0.0, rsi2 = 0.0, rsi14 = 0.0, bollinger = 0.0, dip = 0.0;   // positions of the rules with a memory
    double known = kNaN;                         // last roll yield that was not missing ...
    int age = 0;                                 // ... and how many quotes ago that was
    static int size(const Vec& x) { return static_cast<int>(x.size()); }
    static double ago(const Vec& x, int k) { return k < size(x) ? x[size(x) - 1 - k] : kNaN; }
    static double change(const Vec& x, int from, int to = 0) { return ago(x, to) - ago(x, from); }
    static double mean(const Vec& x, int n, double from = 0.0, int power = 1) {                  // of (x - from)^power, last n
        double m = 0.0;
        for (int k = 0; k < n; ++k) m += std::pow(ago(x, k) - from, power) / n;
        return m;
    }
    // Exponential average without the newest `skip` values: the newest counts 1, every older one q times less.
    static double average(const Vec& x, double span, int skip = 0) {
        double num = 0.0, den = 0.0, weight = 1.0;
        for (int k = skip; k < size(x); ++k) {
            if (!has(ago(x, k))) continue;
            num += weight * ago(x, k); den += weight; weight *= 1.0 - 2.0 / (span + 1.0);
        }
        return den > 0.0 ? num / den : kNaN;
    }
    double cross(int L, int skip = 0) const {    // from the (4L + 1)-th quote on
        const double gap = average(adj, L, skip) - average(adj, 4.0 * L, skip);
        return size(adj) - skip > 4 * L ? gap / ago(sig, skip) : kNaN;
    }
    double carry(double span, int skip = 0) const { return has(ago(yield, skip)) ? average(yield, span, skip) : kNaN; }
    static double distance(const Vec& x, int n) {                                // from the average, in standard deviations
        const double m = mean(x, n);
        return (x.back() - m) / std::sqrt(mean(x, n, m, 2) * n / (n - 1.0));
    }
    double extreme(int n, double s) const {      // highest price (s = 1) or minus the lowest (s = -1) of the last n days
        double m = -INFINITY;
        for (int k = 1; k <= n; ++k) m = std::max(m, s * ago(adj, k));
        return m;
    }
    static void band(double& pos, double x, double lo, double hi, double mid) {      // buy below lo, sell above hi, out at mid
        if (pos * (x - mid) >= 0.0) pos = 0.0;
        if (x < lo) pos = 1.0; else if (x > hi) pos = -1.0;
    }
    void add(const Panel& p, const Derived& d, int t, int j) {
        const double s = d.sig(t, j), y = p.carry(t, j) / (s * std::sqrt(252.0));
        chg.push_back(adj.empty() ? 0.0 : p.chg(t, j));
        adj.push_back(adj.empty() ? 0.0 : adj.back() + chg.back());
        sig.push_back(s); z.push_back(d.z(t, j)); cumz.push_back(d.cumz(t, j));
        if (has(y)) known = std::clamp(y, -5.0, 5.0);
        age = has(y) ? 0 : age + 1;
        yield.push_back(age <= 130 ? known : kNaN);
        line.push_back(average(adj, 12) - average(adj, 26));
        double hi = adj.back(), lo = hi, below = 0.0;
        for (int k = 0; k < 40; ++k) { hi = std::max(hi, ago(adj, k)); lo = std::min(lo, ago(adj, k)); }
        place.push_back(adj.size() >= 40 && hi > lo ? (adj.back() - 0.5 * (hi + lo)) / (hi - lo) : kNaN);
        const double v = s / p.price(t, j), seen = static_cast<double>(vol.size());
        for (double w : vol) below += w < v;
        calm.push_back(has(v) ? 2.0 - 1.5 * (vol.empty() ? 0.5 : below / seen) : kNaN);
        if (has(v)) vol.push_back(v);

        const double now = adj.back(), quick = rsi(chg, 2).back();
        if (size(adj) > 20) {                    // out on the opposite 10-day extreme, in on a 20-day one
            if (turtle != 0.0 && -turtle * now > extreme(10, -turtle)) turtle = 0.0;
            for (double way : {1.0, -1.0}) if (way * now > extreme(20, way)) turtle = way;
        }
        if (size(adj) >= 20) band(bollinger, distance(adj, 20), -2.0, 2.0, 0.0);
        band(rsi2, quick, 10.0, 90.0, 50.0); band(rsi14, rsi(chg, 14).back(), 30.0, 70.0, 50.0);
        if (size(adj) < 200) return;             // a dip of the 2-day RSI, bought in an upward trend, sold in a downward one
        const double way = now > mean(adj, 200) ? 1.0 : -1.0, depth = way > 0.0 ? quick : 100.0 - quick;
        if (dip != way || depth >= 50.0) dip = 0.0;
        if (depth < 10.0) dip = way;
    }
};

double side(double x) { return has(x) ? (x > 0.0) - (x < 0.0) : kNaN; }

// The difference to the average of the group's live markets; needs three of them.
Mat against_group(const Panel& p, const Derived& d, const Mat& m) {
    Mat o(p.T, p.N);
    for (int t = 0; t < p.T; ++t) for (int j = 0; j < p.N; ++j) {
        double sum = 0.0;
        int n = 0;
        for (int k = 0; k < p.N; ++k) {
            if (p.cls[k] != p.cls[j] || d.live(t, k) != 1.0 || !has(m(t, k))) continue;
            sum += m(t, k); ++n;
        }
        if (n >= 3) o(t, j) = m(t, j) - sum / n;
    }
    return o;
}

void compare_raw(const Panel& p, const Derived& d, const std::string& name, const Mat& want) {
    at = name;
    Mat got(p.T, p.N);
    rule(name).raw(Ctx{p, d}, got);
    CHECK(gap(got, want) < 1e-9);
}

// The README's three signals and most other formulas, each written a second time from its description.
void rules_again() {
    const std::pair<const char*, double (*)(const Past&)> again[] = {
        {"ewmac_16", [](const Past& q) { return q.cross(16); }},
        {"carry_20", [](const Past& q) { return q.carry(20); }},
        {"xsmom_63", [](const Past& q) { return q.change(q.cumz, 63); }},                       // minus the group, see below
        {"xsmom_12_1", [](const Past& q) { return q.change(q.cumz, 252, 21); }},
        {"xsrev_5", [](const Past& q) { return -q.change(q.cumz, 5); }},
        {"carry_rel_60", [](const Past& q) { return q.carry(60); }},
        {"accel_16", [](const Past& q) { return q.cross(16) - q.cross(16, 16); }},
        {"tsmom_63", [](const Past& q) { return side(q.change(q.adj, 63)); }},
        {"zmom_126", [](const Past& q) { return q.change(q.cumz, 126); }},
        {"rev_1", [](const Past& q) { return -q.change(q.cumz, 1); }},
        {"carry_250", [](const Past& q) { return q.mean(q.yield, 252); }},
        {"carry_sign_60", [](const Past& q) { return side(q.carry(60)); }},
        {"carry_change_60", [](const Past& q) { return q.carry(20) - q.carry(20, 60); }},
        {"macd_12_26_9", [](const Past& q) {
            return q.line.size() > 35 ? (q.line.back() - q.average(q.line, 9)) / q.sig.back() : kNaN; }},
        {"breakout_40", [](const Past& q) { return q.average(q.place, 10); }},
        {"sma_50_200", [](const Past& q) { return side(q.mean(q.adj, 50) - q.mean(q.adj, 200)); }},
        {"price_sma_200", [](const Past& q) { return side(q.adj.back() - q.mean(q.adj, 200)); }},
        {"zscore_60", [](const Past& q) { return -q.distance(q.adj, 60); }},
        {"turtle_20", [](const Past& q) { return q.adj.size() > 20 ? q.turtle : kNaN; }},
        {"bollinger_20", [](const Past& q) { return q.adj.size() >= 20 ? q.bollinger : kNaN; }},
        {"rsi_2", [](const Past& q) { return q.adj.size() > 2 ? q.rsi2 : kNaN; }},
        {"rsi_14", [](const Past& q) { return q.adj.size() > 14 ? q.rsi14 : kNaN; }},
        {"dip_in_uptrend", [](const Past& q) { return q.adj.size() >= 200 ? q.dip : kNaN; }},
        {"dip_trend_smooth", [](const Past& q) {
            const double x = (q.average(q.adj, 5) - q.adj.back()) / q.sig.back();
            const double trend = q.average(q.adj, 16) - q.average(q.adj, 64);
            return q.adj.size() > 64 ? (x * trend > 0.0 ? x : 0.0) : kNaN; }},
        {"skew_60", [](const Past& q) {
            const double m = q.mean(q.z, 60);
            return -q.mean(q.z, 60, m, 3) / std::pow(q.mean(q.z, 60, m, 2), 1.5); }},
        {"smooth_trend_126", [](const Past& q) {
            double path = 0.0;
            for (int k = 0; k < 126; ++k) path += std::fabs(q.ago(q.adj, k) - q.ago(q.adj, k + 1));
            return q.change(q.adj, 126) / path; }},
        {"trend_t_63", [](const Past& q) {       // from the correlation r with time: t = r sqrt((n - 2) / (1 - r^2))
            double xy = 0.0;
            const double m = q.mean(q.cumz, 63);
            for (int k = 0; k < 63; ++k) xy += (31.0 - k) * (q.ago(q.cumz, k) - m) / 63.0;
            const double r = xy / std::sqrt(q.mean(q.cumz, 63, m, 2) * (63.0 * 63.0 - 1.0) / 12.0);
            return r * std::sqrt(61.0 / (1.0 - r * r)); }},
        {"jump_follow", [](const Past& q) {
            double sum = 0.0;
            for (double v : q.z) sum = 0.9 * sum + (std::fabs(v) > 2.5 ? v : 0.0);
            return has(q.z.back()) ? sum : kNaN; }},
        {"combo_trend_calm", [](const Past& q) { return q.average(q.calm, 10); }}};             // times combo_trend, see below
    const Panel p = market(700, 19980101, 9);
    const Derived d = derive(p);
    std::vector<Past> past(static_cast<size_t>(p.N));
    std::vector<Mat> mine(std::size(again), Mat(p.T, p.N));
    for (int t = 0; t < p.T; ++t) for (int j = 0; j < p.N; ++j) {
        const bool quote = p.ok(t, j) == 1.0;    // a signal changes on quotes only
        if (quote) past[j].add(p, d, t, j);
        for (size_t i = 0; i < mine.size(); ++i)
            mine[i](t, j) = quote ? again[i].second(past[j]) : t ? mine[i](t - 1, j) : kNaN;
    }
    Mat trend(p.T, p.N);
    rule("combo_trend").raw(Ctx{p, d}, trend);
    for (size_t i = 0; i < mine.size(); ++i) {
        const std::string name = again[i].first;
        Mat& m = mine[i];
        if (name == "combo_trend_calm")
            for (size_t k = 0; k < m.a.size(); ++k) m.a[k] = (has(m.a[k]) ? m.a[k] : 1.0) * trend.a[k];
        const bool relative = name.starts_with("xs") || name == "carry_rel_60";
        compare_raw(p, d, name, relative ? against_group(p, d, m) : m);
    }

    // Rules with a memory: a market climbs for 297 days, then falls by 2, 2 and 20 points. All dip buyers must be long now.
    Panel q = blank(300, 1, 20060102);
    for (int t = 0; t < 300; ++t) q.chg(t, 0) = t < 297 ? 1.0 : t < 299 ? -2.0 : -20.0;
    const Derived dq = derive(q);
    for (const auto& [name, want] : {std::pair{"dip_in_uptrend", 1.0}, {"dip_trend_smooth", 1.0}, {"bollinger_20", 1.0},
                                     {"rsi_2", 1.0}, {"rev_1", 1.0}, {"rsi_14", 0.0}, {"turtle_20", -1.0}, {"turtle_55", 0.0},
                                     {"tsmom_252", 1.0}, {"jump_follow", -1.0}}) {
        at = name;
        Mat o(300, 1);
        rule(at).raw(Ctx{q, dq}, o);
        CHECK(side(o(299, 0)) == want);
    }
    // Exactly on the limit is not beyond it: 1 up and 9 down is an RSI of 10, 9 up and 1 down of 90. No trade.
    for (const auto& [up, down] : {std::pair{1.0, 9.0}, {9.0, 1.0}}) {
        at = "rsi_2 on the limit";
        Panel e = blank(3, 1, 20060102);
        e.chg.a = {0.0, up, -down};
        Mat o(3, 1);
        rule("rsi_2").raw(Ctx{e, derive(e)}, o);
        CHECK(o(2, 0) == 0.0);
    }
}

// The same for the rules that look at several markets or at the calendar.
void rules_across() {
    const int T = 1530;                          // same_month and the value rules need five years
    const Panel p = market(T, 19980101, 9);      // markets 3 g .. 3 g + 2 form group g
    const Derived d = derive(p);
    std::vector<Vec> path(3);                    // the average move of a group, added up day by day
    for (int t = 0; t < T; ++t) for (int g = 0; g < 3; ++g) {
        double sum = 0.0, n = 0.0, before = t ? path[g].back() : kNaN;
        for (int j = 3 * g; j < 3 * g + 3; ++j) if (d.live(t, j) == 1.0 && has(d.z(t, j))) { sum += d.z(t, j); n += 1.0; }
        path[g].push_back(n > 0.0 ? (has(before) ? before : 0.0) + sum / n : before);
    }
    auto cross = [](const Vec& x, int skip) {    // 16 / 64 crossover without the newest `skip` values, once there are 64
        const auto n = std::count_if(x.begin(), x.end() - skip, [](double v) { return has(v); });
        return n >= 64 ? Past::average(x, 16, skip) - Past::average(x, 64, skip) : kNaN;
    };
    Mat trend(T, p.N), own = trend, bonds = trend, weekday = trend, month = trend, value = trend, spot = trend, pairs = trend;
    for (int j = 0; j < p.N; ++j) {
        const Vec &group = path[j / 3], &stock = path[0], &bond = path[1];
        Vec apart, sum_z, price;
        std::vector<Vec> on(5);                  // the moves of every weekday
        std::map<int, std::pair<double, int>> in;                                // month (yyyymm) -> its move, its days
        for (int t = 0; t < T; ++t) {
            trend(t, j) = cross(group, T - 1 - t);
            if (t >= 252) {
                const double s = side(stock[t] - stock[t - 252]), b = side(bond[t] - bond[t - 252]);
                bonds(t, j) = j < 3 ? 0.5 * (b + s) : j < 6 ? 0.5 * (b - s) : kNaN;
            }
            if (p.ok(t, j) != 1.0) {
                for (Mat* m : {&own, &weekday, &month, &value, &spot}) if (t) (*m)(t, j) = (*m)(t - 1, j);
                continue;
            }
            apart.push_back(d.cumz(t, j) - group[t]); sum_z.push_back(d.cumz(t, j));
            own(t, j) = cross(apart, 0); value(t, j) = -Past::change(sum_z, 1260);
            price.push_back(p.price(t, j));      // of metals: average log price 4.5 to 5.5 years ago against today's
            if (j >= 6 && price.size() > 1385) {
                double then = 0.0;
                for (int k = 1134; k < 1386; ++k) then += std::log(Past::ago(price, k)) / 252.0;
                spot(t, j) = (then - std::log(price.back())) / (d.sig(t, j) / price.back() * std::sqrt(1260.0));
            }
            const int now = d.year[t] * 100 + d.month[t], next = d.weekdays_left[t] >= 2 ? d.month[t] : d.month[t] % 12 + 1;
            if (has(d.z(t, j))) { on[d.weekday[t]].push_back(d.z(t, j)); in[now].first += d.z(t, j); ++in[now].second; }
            const Vec& same = on[(d.weekday[t] + 2) % 5];
            weekday(t, j) = same.size() >= 45 ? Past::average(same, 104) : kNaN; // 45 weeks weigh more than 30
            double sum = 0.0, years = 0.0;
            for (const auto& [ym, v] : in)
                if (ym != now && ym % 100 == next && v.second >= 15) { sum += v.first; years += 1.0; }
            month(t, j) = years >= 5.0 ? sum / years : kNaN;
        }
    }
    // The pairs NQ-ES, YM-ES, ZF-ZN, ZN-ZB, GC-SI and PL-GC.
    for (const auto& [a, b] : {std::pair{1, 0}, {2, 0}, {3, 5}, {5, 4}, {6, 7}, {8, 6}}) {
        Vec gap20;
        double z = kNaN;
        for (int t = 0, last = 0; t < T; ++t) {
            if (p.ok(t, a) == 1.0 && p.ok(t, b) == 1.0 && has(d.cumz(t, a)) && has(d.cumz(t, b))) {
                gap20.push_back(d.cumz(t, a) - d.cumz(t, b)); last = t;
                if (gap20.size() >= 20) z = std::clamp(Past::distance(gap20, 20), -3.0, 3.0);
            }
            // An old spread says nothing, and a spread needs both legs. GC gets the sum of its two spreads, ES too.
            if (!has(z) || t - last > 5 || d.live(t, a) != 1.0 || d.live(t, b) != 1.0) continue;
            for (const auto& [j, x] : {std::pair{a, -z}, {b, z}}) pairs(t, j) = (has(pairs(t, j)) ? pairs(t, j) : 0.0) + x;
        }
    }
    compare_raw(p, d, "group_trend_16", trend); compare_raw(p, d, "own_trend_16", against_group(p, d, own));
    compare_raw(p, d, "cross_asset", bonds); compare_raw(p, d, "pairs_rev_20", pairs);
    compare_raw(p, d, "same_weekday", weekday); compare_raw(p, d, "same_month", month);
    compare_raw(p, d, "value_5y", value); compare_raw(p, d, "value_rel_5y", against_group(p, d, value));
    compare_raw(p, d, "value_spot_5y", against_group(p, d, spot));

    // The 26 spreads: put every two symbols alone in a panel, the rule may speak about these pairs only. (A misspelt symbol
    // would drop a spread without a word.)
    const std::set<std::pair<std::string, std::string>> spreads = {
        {"CL", "HO"}, {"CL", "RB"}, {"HO", "RB"}, {"ZM", "ZS"}, {"ZL", "ZS"}, {"ZL", "ZM"}, {"GC", "SI"}, {"GC", "PL"},
        {"PA", "PL"}, {"ZN", "ZT"}, {"ZF", "ZN"}, {"ZB", "ZN"}, {"UB", "ZB"}, {"ES", "NQ"}, {"ES", "YM"}, {"ES", "RTY"},
        {"EMD", "ES"}, {"KE", "ZW"}, {"ZC", "ZW"}, {"ZC", "ZO"}, {"GF", "LE"}, {"HE", "LE"}, {"6A", "6N"}, {"6E", "6S"},
        {"6B", "6E"}, {"6A", "6C"}};
    std::set<std::string> symbols;
    for (const auto& [a, b] : spreads) { symbols.insert(a); symbols.insert(b); }
    Panel two = blank(300, 2, 20060102);
    Rng r(4);
    for (double& v : two.chg.a) v = r.normal();
    const Derived dt = derive(two);
    int wrong = 0;
    for (const std::string& a : symbols) for (const std::string& b : symbols) {
        if (a >= b) continue;
        two.sym = {a, b};
        Mat o(300, 2);
        rule("pairs_rev_20").raw(Ctx{two, dt}, o);
        wrong += has(o(299, 0)) != spreads.contains({a, b});
    }
    at = "the 26 spreads"; CHECK(spreads.size() == 26 && wrong == 0);

    // What the mixes are made of: equal parts, only trend and carry are 60 : 40.
    const std::map<std::string, std::vector<std::string>> mix = {
        {"combo_trend", {"ewmac_8", "ewmac_16", "ewmac_32", "ewmac_64", "breakout_40", "breakout_80", "breakout_160"}},
        {"combo_carry", {"carry_5", "carry_20", "carry_60", "carry_120"}},
        {"combo_relative", {"xsmom_126", "xsmom_12_1", "carry_rel_60"}},
        {"combo_trend_carry", {"combo_trend", "combo_carry"}},
        {"combo_all", {"combo_trend", "combo_carry", "combo_relative", "group_trend_32", "skew_250", "value_rel_5y",
                       "same_month"}}};
    for (const auto& [name, parts] : mix) {
        std::vector<Mat> f;
        std::vector<const Mat*> q;
        for (const std::string& part : parts) f.push_back(forecast(rule(part), Ctx{p, d}));
        for (const Mat& m : f) q.push_back(&m);
        compare_raw(p, d, name, blend(q, Ctx{p, d}, name == "combo_trend_carry" ? Vec{0.6, 0.4} : Vec(parts.size(), 1.0)));
    }
}

std::vector<Mat> all_forecasts(const Panel& p, const Derived& d) {
    const auto& list = all_rules();
    std::vector<Mat> f(list.size());
    for (size_t i = 0; i < list.size(); ++i) f[i] = forecast(list[i], Ctx{p, d});
    return f;
}

bool legal(const Mat& f, const Mat& live) {      // finite or missing, between -20 and 20, missing where not live
    for (size_t i = 0; i < f.a.size(); ++i)
        if (!std::isnan(f.a[i]) && !(std::fabs(f.a[i]) <= 20.0 && live.a[i] == 1.0)) return false;
    return true;
}

// Rules that never look at a move, and one that looks at the price itself: turning all moves around does not turn them.
bool calendar_only(const std::string& name) { return name == "long_only" || name == "turn_of_month" || name == "halloween"; }
bool one_sided(const std::string& name) { return calendar_only(name) || name == "value_spot_5y"; }

void every_rule() {
    const auto& list = all_rules();
    std::set<std::string> names;
    for (const Rule& r : list) names.insert(r.name);
    CHECK(names.size() == list.size() && list.size() >= 80);

    const int T = 1850;                          // long enough for the five-year rules
    Panel p = market(T, 19980101, 1);
    p.date = weekdays(19980101, T, true);        // or a rule could count on the sessions to come without being noticed
    const Derived d = derive(p);
    const std::vector<Mat> f = all_forecasts(p, d);
    for (size_t i = 0; i < list.size(); ++i) { at = list[i].name; CHECK(legal(f[i], d.live)); }
    // The future replaced by junk, and the future cut off: earlier rows must be the same bit for bit. Cutting also finds
    // rules that use the length of the table or the dates of later rows, which the junk panel keeps. (`fuzz` repeats this at
    // random rows.)
    for (const bool junk : {true, false}) {
        const int day = junk ? 1810 : 1760;
        const Panel q = junk ? p.scrambled_after(day, 7) : p.head(day + 1);
        const Derived dq = derive(q);
        const std::vector<Mat> g = all_forecasts(q, dq);
        for (size_t i = 0; i < list.size(); ++i) {
            at = list[i].name + (junk ? ", junk after row 1810" : ", no rows after 1760");
            CHECK(same_bits(f[i], g[i], day + 1));
            // Or the test proves nothing: there must be forecasts before the cut, and the junk must reach the rule after it.
            int spoken = 0;
            for (int k = 0; k < (day + 1) * p.N; ++k) spoken += has(f[i].a[k]) && f[i].a[k] != 0.0;
            CHECK(spoken > 20);
            if (junk && !calendar_only(list[i].name)) CHECK(!same_bits(f[i], g[i], T));
        }
        at = "derive"; CHECK(same_tables(d, dq, day + 1));
    }
    // Rules that look at dates: cut after every single day of two months.
    for (int rows = 1430; rows < 1475; ++rows) {
        const Panel q = p.head(rows);
        const Derived dq = derive(q);
        for (size_t i = 0; i < list.size(); ++i) {
            if (list[i].family != "seasonal") continue;
            at = list[i].name + ", " + std::to_string(rows) + " rows";
            CHECK(same_bits(f[i], forecast(list[i], Ctx{q, dq}), rows));
        }
    }
    // Threads: so far one did everything, here every rule spreads over four. (The averages of rules follow right below.)
    use_threads(4);
    const Derived d4 = derive(p);
    at = "derive on 4 threads"; CHECK(same_tables(d, d4, T));
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i].family == "combination" && list[i].name != "combo_trend_calm") continue;
        at = list[i].name + " on 4 threads";
        CHECK(same_bits(f[i], forecast(list[i], Ctx{p, d4}), T));
    }
    // The copies that strategies share are the same numbers, also when four threads ask for the same rule at once.
    std::vector<const Mat*> shared(4 * list.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < shared.size(); ++i) shared[i] = &shared_forecast(list[i / 4].name, Ctx{p, d4});
    for (size_t i = 0; i < shared.size(); ++i) {
        at = list[i / 4].name + ", shared";
        CHECK(same_bits(f[i / 4], *shared[i], T));
    }
    const Mat trend = forecast(rule("combo_trend_calm"), Ctx{p, d});
    at = "league settings on 4 threads";
    CHECK(same_bits(simulate(p, d, trend, league(), 0, T).net, simulate(p, d4, trend, league(), 0, T).net, T));
    const Vec x = returns(300, 7, 0.0004), y = returns(300, 8, 0.0);
    Mat m(300, 2);
    for (int t = 0; t < 300; ++t) { m(t, 0) = x[t]; m(t, 1) = y[t]; }
    Vec got[2];
    for (int k : {0, 1}) {
        use_threads(k ? 4 : 1);
        const Boot b = boot_sharpe(x.data(), 300, 200, 8.0, 3);
        const BootDiff e = boot_sharpe_diff(x.data(), y.data(), 300, 200, 8.0, 3);
        const Pbo o = pbo_cscv(m, 8);
        got[k] = {b.lo, b.mid, b.hi, b.p_zero, e.lo, e.hi, e.p, spa_pvalue(m, 200, 8.0, 3), o.pbo, o.slope, o.loss};
    }
    use_threads(1);
    at = "statistics on 1 and 4 threads"; CHECK(got[0] == got[1]);

    // Prices in other units, different ones for every market (points x 2^k, dollars per point / 2^k), change nothing, not even
    // the last bit.
    Panel units = p;
    for (int j = 0; j < p.N; ++j) {
        const double k = std::ldexp(1.0, 3 * j - 12);
        for (Mat* q : {&units.price, &units.chg, &units.carry}) for (int t = 0; t < T; ++t) (*q)(t, j) *= k;
        units.mult[j] /= k; units.tick[j] *= k; units.half_spread[j] *= k;
    }
    const Derived du = derive(units);
    const Mat fu = forecast(rule("combo_trend_calm"), Ctx{units, du});
    at = "units"; CHECK(same_bits(trend, fu, T));
    for (const SimCfg& k : {SimCfg(), league()})
        CHECK(same_bits(simulate(p, d, trend, k, 0, T).net, simulate(units, du, fu, k, 0, T).net, T));
    // The mirror world, in the other units: every move and roll yield with the opposite sign must turn every forecast around.
    Panel mirror = units;
    for (Mat* q : {&mirror.chg, &mirror.carry}) for (double& v : q->a) v = -v;
    const Derived dm = derive(mirror);
    const std::vector<Mat> fm = all_forecasts(mirror, dm);
    for (size_t i = 0; i < list.size(); ++i) {
        at = list[i].name + " in the mirror";
        Mat back = fm[i];
        if (!one_sided(list[i].name)) for (double& v : back.a) v = -v;
        CHECK(gap(f[i], back) < 1e-7);
    }

    // The signs. ES rises a little every day and pays a roll yield, all others fall and cost one. NQ rises on Wednesdays only,
    // YM in March only. PL falls slowly and jumps up every 25 days, the last time on the last day. Trading is cheap.
    Panel q = market(T, 19980101, 2);
    q.fee = Vec(9, 0.0);
    const Derived days = derive(q);
    Rng r(3);
    for (int t = 0; t < T; ++t) for (int j = 0; j < q.N; ++j) {
        const double size = std::ldexp(1.0, j % 5), quiet = 1.0 + 0.3 * r.normal();
        const bool up = j == 0 || (j == 1 && days.weekday[t] == 2) || (j == 2 && days.month[t] == 3);
        q.ok(t, j) = 1.0; q.price(t, j) = 1000.0 * size;
        q.chg(t, j) = size * (j == 8 ? ((T - 1 - t) % 25 ? -0.25 : 5.0) : up ? quiet : -quiet);
        q.carry(t, j) = size * (j == 0 ? 5.0 : -5.0);
    }
    const Derived dq = derive(q);
    const std::vector<Mat> fq = all_forecasts(q, dq);
    // What a rule should say about ES on the last day, by family and, where a rule differs, by name; 9 = no clear answer here.
    const std::map<std::string, int> family = {{"trend", 1}, {"carry", 1}, {"carry relative", 1}, {"relative momentum", 1},
        {"relative reversal", -1}, {"value", -1}, {"reversal", -1}};
    const std::map<std::string, int> special = {{"long_only", 1}, {"macd_12_26_9", 9}, {"jump_follow", 9}, {"bollinger_20", 9},
        {"dip_in_uptrend", 9}, {"dip_trend_smooth", 9}, {"group_trend_16", 9}, {"group_trend_32", 9}, {"group_trend_64", 9},
        {"own_trend_16", 1}, {"own_trend_64", 1}, {"cross_asset", -1}, {"value_spot_5y", 9}, {"same_weekday", 1},
        {"same_month", 1}, {"pairs_rev_20", -1}, {"pairs_rev_60", -1}, {"pairs_rev_250", -1}, {"pairs_trend_250", 1},
        {"combo_trend", 1}, {"combo_trend_calm", 1}, {"combo_carry", 1}, {"combo_trend_carry", 1}, {"combo_relative", 1}};
    for (size_t i = 0; i < list.size(); ++i) {
        const Rule& u = list[i];
        at = u.name + " in the market of signs";
        const int want = special.count(u.name) ? special.at(u.name) : family.count(u.family) ? family.at(u.family) : 9;
        const double es = fq[i](T - 1, 0), pl = fq[i](T - 1, 8);
        if (want != 9) CHECK(es * want > 0.0);
        if (u.name == "jump_follow") CHECK(pl > 0.0);
        if (u.name == "skew_60" || u.name == "skew_250") CHECK(pl < 0.0);
        if (u.name == "cross_asset") CHECK(fq[i](T - 1, 3) == 0.0);             // bonds: their fall is bad, that of stocks good
        if (u.name.starts_with("group_trend")) CHECK(fq[i](T - 1, 3) < 0.0);    // all bonds fall
        if (u.family != "seasonal") continue;
        // With the standard lag the forecast of day t earns on day t + 2, and that day has to be the right one.
        const bool march = u.name == "same_month", wednesday = u.name == "same_weekday", turn = u.name == "turn_of_month";
        int hits = 0, wrong = 0;
        for (int t = 0; t + 2 < T; ++t) {
            const int mo = dq.month[t + 2], no = dq.day_of_month_no[t + 2];
            const bool winter = mo >= 11 || mo <= 4, turning = no <= 3 || dq.weekdays_left[t + 2] == 0;
            const bool good = march ? mo == 3 : wednesday ? dq.weekday[t + 2] == 2 : turn ? turning : winter;
            const double v = fq[i](t, march ? 2 : wednesday ? 1 : 0);
            if (has(v)) { hits += good; wrong += (v > 0.0) != good; }
        }
        CHECK(wrong == 0); CHECK(hits > 20);
    }
    at = "";
}

// ---------------------------------------------------------------------------------------------------- fuzzing
double pick(Rng& r, List v) { return v.begin()[r.below(static_cast<int>(v.size()))]; }

// A panel no exchange would ever produce, but one that check() accepts: wild sizes, holes, prices that are tiny, huge,
// negative or never move, markets that are never quoted or only once. Most panels also have sane markets, or no rule would
// speak.
Panel wild_panel(Rng& r) {
    static const std::vector<std::string> kSym = {"HO", "CL", "RB", "ZM", "ZS", "ZL", "GC", "SI", "PL", "PA", "ZT", "ZN",
                                                  "ZF", "ZB", "NQ", "ES", "YM", "ZW", "ZC", "KE", "6A", "6N"};
    const int T = r.below(4) == 0 ? static_cast<int>(pick(r, {1, 2, 19, 41, 253})) + r.below(60)
                                  : r.below(8) ? 350 + r.below(550) : 1450;
    const int N = 1 + r.below(12);
    Panel p = blank(T, N, 19700101 + 10000 * r.below(60));
    if (r.below(3) == 0) {                       // weekends too, and holes of up to a month
        const int hole = 1 + r.below(30);
        int t = 0;
        for (Day q; t < T; q.next()) if (r.below(hole) == 0) p.date[t++] = q.ymd();
    }
    std::vector<std::string> sym = kSym;
    r.shuffle(sym);
    const int classes = 1 + r.below(4);
    const bool mild = r.below(4) > 0, booked = r.below(8) > 0;      // booked: moves only from quote to quote, as it should be
    for (int j = 0; j < N; ++j) {
        const bool sane = mild && r.below(4) > 0;
        p.sym[j] = sym[j];
        p.cls[j] = std::vector<std::string>{"EQUITY", "RATES", "FX", "METALS"}[r.below(classes)];
        const double size = sane || r.below(4) ? std::pow(10.0, 14.0 * r.uniform() - 7.0)
                                               : pick(r, {1e-200, 1e-100, 1e100, 1e200});
        const double miss = sane ? 0.02 : pick(r, {0.0, 0.02, 0.3, 0.9});
        const double rate = sane ? 3.0 * size : pick(r, {0.0, kNaN, 3.0 * size, 1e300});
        const int kind = sane ? 9 : r.below(9), start = sane || r.below(3) ? 0 : r.below(T);
        const int stop = sane || r.below(4) ? T : start + r.below(T - start + 1);
        p.mult[j] = std::pow(10.0, 10.0 * r.uniform() - 3.0);
        p.fee[j] = pick(r, {0.0, 0.01, 0.02, sane ? 0.03 : 0.2}) * size * p.mult[j] + (sane || r.below(4) ? 0.0 : 3.0);
        p.half_spread[j] = pick(r, {0.0, 0.01, sane ? 0.02 : 1.0}) * size;
        double level = pick(r, {0.0, 1.0, 100.0, 1e6, -50.0}) * size, shown = kNaN;
        int quotes = 0;
        for (int t = 0; t < T; ++t) {
            double move = size * r.normal();
            if (kind == 2) move = 0.0;                                          // a price that never moves
            if (kind == 3) move = t == T / 2 ? 50.0 * size : 0.0;               // ... or once
            if (kind == 4) move = t % 2 ? size : -size;
            if (kind == 5) move /= r.uniform() + 1e-5;                          // jumps of up to 100,000 normal days
            if (kind == 6) move = size;                                         // a straight line
            const bool gone = kind == 0 || (kind == 1 && quotes) || t < start || t >= stop;       // never quoted, or once
            const bool quoted = !gone && r.uniform() >= miss;
            p.ok(t, j) = quoted;
            p.chg(t, j) = booked && (!quoted || !quotes) ? 0.0 : move;
            if (quoted) { level += p.chg(t, j); shown = level; ++quotes; }
            p.price(t, j) = shown;
            p.carry(t, j) = rate * r.normal();
            p.roll(t, j) = r.uniform() < 0.05;
        }
    }
    p.index_groups();
    p.check();
    return p;
}

// Everything at once on one wild panel: nothing may crash (that is for the debug build) and all laws must hold.
void fuzz_one(std::uint64_t seed) {
    at = "seed " + std::to_string(seed);
    Rng r(seed, 99);
    const Panel p = wild_panel(r);
    const int T = p.T;
    const Derived d = derive(p);
    CHECK(derive_gap(p, d) < 1e-9);
    const auto& list = all_rules();
    const std::vector<Mat> f = all_forecasts(p, d);
    auto any_rule = [&]() -> const Mat& { return f[static_cast<size_t>(r.below(static_cast<int>(f.size())))]; };
    const int cut = 1 + r.below(T);
    const Panel other = r.below(2) ? p.head(cut) : p.scrambled_after(cut - 1, seed);
    const Derived dother = derive(other);
    const std::vector<Mat> g = all_forecasts(other, dother);
    for (size_t i = 0; i < list.size(); ++i) {
        at = "seed " + std::to_string(seed) + ", " + list[i].name;
        CHECK(legal(f[i], d.live)); CHECK(same_bits(f[i], g[i], cut));
    }
    at = "seed " + std::to_string(seed);
    Mat crazy(T, p.N);
    for (double& v : crazy.a) v = r.below(4) ? 10.0 * r.normal() : pick(r, {kNaN, INFINITY, -INFINITY, 0.0, 1e300, -1e-30});
    SimCfg c;
    c.lag = r.below(4); c.whole_contracts = r.below(3) == 0;
    c.buffer = pick(r, {0.0, 0.1, 0.9}); c.cost_mult = pick(r, {0.0, 1.0, 3.0});
    c.capital = std::pow(10.0, 3.0 + 7.0 * r.uniform()); c.vol_target = 0.02 + 0.5 * r.uniform();
    c.max_scale = pick(r, {1.0, 4.0}); c.scale_halflife = pick(r, {1.0, 126.0}); c.scale_min_obs = r.below(2) ? 1 : 60;
    c.own = pick(r, {0.0, 0.5, 1.0}); c.corr_halflife = pick(r, {20.0, 250.0});
    c.cost_buffer = r.below(2); c.roll_spreads = pick(r, {1.0, 2.0});
    const int first = r.below(2) ? 0 : r.below(T + 1), last = r.below(2) ? T : first + r.below(T - first + 1);
    check_laws(p, d, crazy, c, first, last);
    check_laws(p, d, any_rule(), c, first, last);
    Vec w(static_cast<size_t>(p.N));
    double off = 0.0;
    for (int t = 0; t < T; ++t) {                // the shares of the risk: together 1, or 0 on a day without any opinion
        risk_shares(p, d, crazy, t, w.data());
        double sum = 0.0;
        bool any = false;
        for (int j = 0; j < p.N; ++j) { sum += w[j]; any |= d.live(t, j) == 1.0 && has(crazy(t, j)); }
        off = std::max(off, std::fabs(sum - (any ? 1.0 : 0.0)));
    }
    CHECK(off < 1e-12);
    scale_forecast(crazy, d);
    CHECK(legal(crazy, Mat(T, p.N, 1.0)));       // (markets that are not live were taken out before this step)

    // The statistics on whatever comes out, and on series without any sense.
    Mat x(T, 8);
    for (int k = 0; k < 8; ++k) {
        const SimResult s = simulate(p, d, k < 5 ? any_rule() : crazy, SimCfg(), 0, T);
        const double big = pick(r, {1e-150, 1e-9, 1.0, 1e150});
        for (int t = 0; t < T; ++t) x(t, k) = k < 6 ? s.net[t] : k == 6 ? big * r.normal() : t == T / 2 ? big : 0.0;
    }
    const double block = pick(r, {1.0, 5.0, 40.0});
    auto chance = [](double q) { return q > 0.0 && q <= 1.0; };
    for (int k = 0; k < 8; ++k) {
        Vec y(static_cast<size_t>(T)), z = y;
        for (int t = 0; t < T; ++t) { y[t] = x(t, k); z[t] = x(t, 7 - k); }
        const Perf q = perf(y.data(), T);
        CHECK(T < 2 || (has(q.sharpe) && has(q.vol) && q.max_dd >= 0.0 && q.vol >= 0.0));
        const double sure = T < 2 ? kNaN : prob_sharpe(q, 0.5);
        CHECK(std::isnan(sure) || (sure >= 0.0 && sure <= 1.0));
        const Boot b = boot_sharpe(y.data(), T, 20, block, seed);
        const BootDiff e = boot_sharpe_diff(y.data(), z.data(), T, 20, block, seed);
        if (T >= 20) { CHECK(chance(b.p_zero) && b.lo <= b.mid && b.mid <= b.hi); CHECK(chance(e.p) && e.lo <= e.hi); }
        else CHECK(std::isnan(b.p_zero) && std::isnan(e.p));
    }
    const double s = spa_pvalue(x, 20, block, seed);
    CHECK(T < 20 ? std::isnan(s) : chance(s));
    double top = 1.0;                            // the best one never looks better step by step than in the test of all at once
    for (double q : stepdown_pvalues(x, 20, block, seed)) {
        CHECK(T < 20 ? std::isnan(q) : chance(q));
        top = std::min(top, q);
    }
    CHECK(T < 20 || s == 1.0 || top >= s);       // (1: no strategy earned anything)
    if (T >= 16) {
        const Pbo o = pbo_cscv(x, 8);
        CHECK(o.splits == 70 && o.pbo >= 0.0 && o.pbo <= 1.0 && o.loss >= 0.0 && o.loss <= 1.0);
    }
    at = "";
}

void fuzz() {
    for (std::uint64_t seed = 1; seed <= 12; ++seed) fuzz_one(seed);
    fuzz_one(6089);                              // four days, cut to one, with a lag of two: less data than the lag
}

// ---------------------------------------------------------------------------------------------------- files
std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
void spit(const std::string& path, const std::string& text) { std::ofstream(path, std::ios::binary) << text; }

void options() {
    // "--name value"; a name without a value means yes; "-2" is a value. Anything not understood must stop the program, or a
    // typing error would quietly run the standard settings.
    std::vector<std::string> word = {"cme_engine", "sim", "--lag", "2", "--buffer", "-0.5", "--whole", "--panel", "a b"};
    std::vector<char*> argv;
    for (std::string& w : word) argv.push_back(w.data());
    Args a(static_cast<int>(argv.size()), argv.data(), 2);
    CHECK(a.integer("lag", 1) == 2 && a.num("buffer", 0.1) == -0.5 && a.num("cost", 1.5) == 1.5);
    CHECK(a.flag("whole") && !a.flag("rescale"));
    THROWS(a.done());                            // nobody has asked for --panel yet
    CHECK(a.str("panel", "") == "a b"); THROWS(a.integer("buffer", 0)); THROWS(a.num("panel", 0.0));
    a.done();
    THROWS(Args(static_cast<int>(argv.size()), argv.data(), 1));                 // "sim" is no option
    CHECK(split("a,,b,", ',') == (std::vector<std::string>{"a", "b"}) && split("").empty());

    std::vector<std::string> said = {"--a", "False", "--b", "0", "--c", "True", "--d", "maybe", "--e"};
    std::vector<char*> args;
    for (std::string& w : said) args.push_back(w.data());
    Args f(static_cast<int>(args.size()), args.data(), 0);
    CHECK(!f.flag("a") && !f.flag("b") && f.flag("c") && f.flag("e") && !f.flag("not there")); THROWS(f.flag("d"));

    // Settings that make no sense, for example costs that are paid out to the strategy, must stop the program as well.
    check_settings(SimCfg{}); check_settings(league());
    auto refuses = [](auto change) { SimCfg s; change(s); return throws([&] { check_settings(s); }); };
    CHECK(refuses([](SimCfg& s) { s.capital = 0.0; }) && refuses([](SimCfg& s) { s.capital = -1.0; }) && refuses([](SimCfg& s) { s.capital = INFINITY; }));
    CHECK(refuses([](SimCfg& s) { s.vol_target = kNaN; }) && refuses([](SimCfg& s) { s.vol_target = 0.0; }));
    CHECK(refuses([](SimCfg& s) { s.lag = -1; }) && refuses([](SimCfg& s) { s.buffer = -0.5; }) && refuses([](SimCfg& s) { s.cost_mult = -1.0; }));
    CHECK(refuses([](SimCfg& s) { s.own = 3.0; }) && refuses([](SimCfg& s) { s.own = -0.1; }) && refuses([](SimCfg& s) { s.corr_halflife = 0.0; }));
    CHECK(!refuses([](SimCfg& s) { s.lag = 0; s.cost_mult = 0.0; s.buffer = 0.0; s.own = 1.0; }));

    // A file that cannot be written is an error, also when it is so small that the disk is only touched at the very end.
    const Vec v(5, 1.0);
    const std::vector<int> days = weekdays(20040105, 5);
    THROWS(open_out("/no/such/folder/x.csv"));
    THROWS(write_mat("/no/such/folder/x", Mat(2, 2, 1.0)));
    if (std::filesystem::exists("/dev/full")) {                                  // Linux: a disk that is always full
        THROWS(write_series("/dev/full", days, 0, 5, {"a"}, {&v}));
        THROWS(write_mat("/dev/full", Mat(2, 2, 1.0)));
        CHECK(std::filesystem::is_character_file("/dev/full"));                  // still the device, not a file put in its place
    }
    // Until a file is finished its name holds the old one, complete; one that is never finished leaves nothing behind.
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("cme_out_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const std::string file = (dir / "x.csv").string(), link = (dir / "link").string();
    const auto files = [&] { return std::distance(fs::directory_iterator(dir), fs::directory_iterator()); };
    { auto f = open_out(file); f << "old"; finish(f, file); }
    CHECK(slurp(file) == "old" && files() == 1);
    { auto f = open_out(file); f << "half"; f.flush(); CHECK(slurp(file) == "old"); }
    CHECK(slurp(file) == "old" && files() == 1);
    {   // moved into a variable that was there before, and two writers of one name: the last to finish wins, nothing is mixed
        auto f = open_out(file), g = open_out((dir / "y").string());
        f << "new"; g << "never seen";
        g = std::move(f);
        CHECK(slurp(file) == "old" && files() == 2);
        finish(g, file);
    }
    CHECK(slurp(file) == "new" && files() == 1);
    fs::create_symlink(file, link);
    { auto f = open_out(link); f << "by the link"; finish(f, link); }
    CHECK(fs::is_symlink(link) && slurp(file) == "by the link" && files() == 2);
    fs::remove_all(dir);
}

// A damaged panel must raise an error. This group is the last one because a mistake in the loader can end the program.
void panel_files() {
    namespace fs = std::filesystem;
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = fs::temp_directory_path() / ("cme_tests_" + std::to_string(now));
    fs::create_directories(dir);
    const std::string stem = (dir / "panel").string();
    Panel p = market(30, 20031215, 6);           // 15 Dec 2003 .. 23 Jan 2004
    p.fee[0] = 1.0 / 3.0;                        // must survive with all its digits
    p.save(stem);
    const Panel q = Panel::load(stem);
    CHECK(q.T == 30 && q.N == 9 && q.date == p.date && q.sym == p.sym && q.cls == p.cls && q.group == p.group);
    CHECK(q.mult == p.mult && q.tick == p.tick && q.fee == p.fee && q.half_spread == p.half_spread && q.groups == 3);
    CHECK(same_tables(p, q, 30));
    CHECK(p.find("SI") == 7 && p.find("XX") == -1);
    CHECK(p.row_from(20031215) == 0 && p.row_from(20031220) == 5 && p.row_from(20040103) == 15 && p.row_from(20990101) == 30);
    THROWS(p.head(0)); THROWS(p.head(31));
    // The look-ahead test is only as good as its junk: nothing changes up to row 10 but the roll flags of row 10 itself, which
    // nobody can know before row 11; everything may change from row 11 on.
    Panel junk = p.scrambled_after(10, 1);
    const Panel more = p.scrambled_after(10, 2), first_rows = p.head(11);
    junk.check(); first_rows.check();
    CHECK(junk.date == p.date && same_tables(p, junk, 10) && same_tables(p, first_rows, 10) && !same_bits(junk.chg, more.chg, 30));
    for (int j = 0; j < p.N; ++j) { CHECK(junk.roll(10, j) == 1.0 - p.roll(10, j) && first_rows.roll(10, j) == 0.0); junk.roll(10, j) = p.roll(10, j); }
    CHECK(same_tables(p, junk, 11));
    int changed = 0;
    for (int j = 0; j < p.N; ++j) changed += (p.price(11, j) != junk.price(11, j)) + (p.chg(11, j) != junk.chg(11, j));
    CHECK(changed == 2 * p.N);
    for (size_t k = 0; k < 5; ++k) CHECK(!same_bits(*tables(p)[k], *tables(junk)[k], 30));

    const std::string text = slurp(stem + ".txt"), bin = slurp(stem + ".bin");
    std::vector<std::string> line = split(text, '\n');
    const std::string first = line[4], last = line[12], days = line[3];
    constexpr int cells = 30 * 9, table = cells * 8;      // numbers and bytes of one table
    auto replaced = [&](size_t i, const std::string& by) {                       // line i becomes `by`
        std::string s;
        for (size_t k = 0; k < line.size(); ++k) s += (k == i ? by : line[k]) + "\n";
        return s;
    };
    auto with = [&](int field, int cell, double v) {                             // one number of one table changed
        std::string s = bin;
        std::memcpy(&s[static_cast<size_t>(field * cells + cell) * 8], &v, 8);
        return s;
    };
    auto opens = [&](const std::string& t, const std::string& b) {
        spit(stem + ".txt", t); spit(stem + ".bin", b);
        return !throws([&] { Panel::load(stem); });
    };
    auto refuses = [&](const std::string& what, const std::string& t, const std::string& b) {
        check(!opens(t, b), __LINE__, "a damaged panel was accepted: " + what);
    };
    CHECK(opens(text, bin));                     // the tools above work
    {   // The tables may come in any order: line 3 says which is which.
        std::string b;
        for (int k : {3, 0, 4, 1, 2}) b += bin.substr(static_cast<size_t>(k * table), table);
        const std::string t = replaced(2, "ok price roll chg carry");
        CHECK(opens(t, b)); CHECK(same_tables(p, Panel::load(stem), 30));
        refuses(".bin cut inside the roll yields, where gaps are allowed", t, b.substr(0, b.size() - 80));
    }
    refuses(".bin empty", text, ""); refuses(".txt empty", "", bin); refuses(".bin one byte long", text, bin + "x");
    refuses(".bin one byte short", text, bin.substr(0, bin.size() - 1));
    refuses(".bin one table short", text, bin.substr(0, bin.size() - table));
    refuses("wrong first line", replaced(0, "CMEPANEL 2"), bin);
    // Python writes the CRC-32 of the .bin behind the size: then the two files must be of one build. Panels made before that have none.
    {
        const auto crc = [&](const std::string& b) { char s[16]; std::snprintf(s, sizeof s, "%08x", crc32(crc32(0, b.data(), 5), b.data() + 5, b.size() - 5)); return std::string(s); };
        CHECK(crc("123456789") == "cbf43926");                                   // the number every text on CRC-32 gives
        CHECK(opens(replaced(1, "30 9 5 " + crc(bin)), bin) && same_tables(p, Panel::load(stem), 30));
        refuses("the .bin of another build", replaced(1, "30 9 5 " + crc(bin)), with(0, 0, p.price.a[0] + 0.25));
        refuses("a checksum that is none", replaced(1, "30 9 5 x"), bin); refuses("two checksums", replaced(1, "30 9 5 " + crc(bin) + " 1"), bin);
    }
    for (const char* s : {"30 9", "30 9 x", "0 9 5", "30 -9 5", "31 9 5", "29 9 5", "30 10 5", "30 8 5", "30 9 6", "9e9 9 5",
                          "99999999999 9 5"})
        refuses(std::string("size line ") + s, replaced(1, s), bin);
    refuses("unknown field", replaced(2, "price chg carry ok rolls"), bin);
    refuses("too few fields", replaced(2, "price chg carry ok"), bin);
    refuses("a word among the dates", replaced(3, "x" + days), bin);
    refuses("a date twice", replaced(3, days.substr(0, 9) + days.substr(0, 9) + days.substr(18)), bin);
    refuses("a date too many", replaced(3, days + " 20040126"), bin);
    refuses("a date too few", replaced(3, days.substr(9)), bin);
    refuses("dates going back", replaced(3, "20040110" + days.substr(8)), bin);
    for (const char* s : {"", "1 1 1", "0 1 1 1", "-1 1 1 1", "1 0 1 1", "1 1 -1 1", "1 1 1 -1", "1 1 1 nan", "one 1 1 1"})
        refuses(std::string("market line ES EQUITY ") + s, replaced(4, *s ? std::string("ES EQUITY ") + s : ""), bin);
    refuses("a market line missing", text.substr(0, text.size() - last.size() - 1), bin);
    refuses("a market more than line 2 says", text + "XX EQUITY 1 1 1 1\n", bin); refuses("the .txt twice", text + text, bin);
    refuses("a market twice", replaced(5, first), bin);
    for (double v : {2.0, 0.5, -1.0, kNaN}) {
        refuses("ok = " + std::to_string(v), text, with(3, 17, v));
        refuses("roll = " + std::to_string(v), text, with(4, 17, v));
    }
    refuses("chg missing", text, with(1, cells - 1, kNaN)); refuses("chg infinite", text, with(1, 0, INFINITY));
    refuses("a quote without a price", text, with(0, 0, kNaN));
    CHECK(opens(text, with(2, 5, kNaN)) && opens(text, with(2, 5, INFINITY)));   // a missing roll yield is allowed
    fs::remove(stem + ".bin"); THROWS(Panel::load(stem));
    fs::remove(stem + ".txt"); THROWS(Panel::load(stem));

    // Copying that stopped half way: a text file that ends inside or right after a market line.
    refuses("text ends inside the last number", text.substr(0, text.size() - 2), bin);
    refuses("text ends after the first market", text.substr(0, text.find(first) + first.size()), bin);
    refuses("text ends after the dates", text.substr(0, text.find(first) - 1), bin);
    const std::string but_last = days.substr(0, days.size() - 8);
    for (const char* s : {"200401211", "20040132", "20040200", "20040431", "20041301", "20050001", "20050229"})
        refuses(std::string("a day that does not exist: ") + s, replaced(3, but_last + s), bin);
    CHECK(opens(replaced(3, but_last + "20040229"), bin));                       // but in 2004 February had 29 days

    // A table written for `sim --forecast`.
    const std::string mat = (dir / "mat").string();
    write_mat(mat, p.carry);
    CHECK(same_bits(read_mat(mat), p.carry, 30));
    const std::string all = slurp(mat);
    for (const std::string& s : {std::string(), all.substr(0, 7), all.substr(0, all.size() - 1), all + "x",
                                 std::string(8, '\0'), std::string(8, '\xff')}) { spit(mat, s); THROWS(read_mat(mat)); }
    THROWS(read_mat(mat + "_missing"));

    // A forecast knows the data it was made from. Whatever changes in the panel, the old forecast is refused.
    write_forecast(mat, p.carry, p);
    CHECK(same_bits(read_forecast(mat, p), p.carry, 30) && same_bits(read_forecast(mat, p, true), p.carry, 30));
    THROWS(read_mat(mat));
    for (int k = 0; k < 12; ++k) {
        Panel w = p;
        if (k < 5) { Mat* m[] = {&w.price, &w.chg, &w.carry, &w.ok, &w.roll}; double& v = (*m[k])(29, 8); v = has(v) ? 1.0 - v : 1.0; }
        else if (k < 9) { Vec* v[] = {&w.mult, &w.tick, &w.fee, &w.half_spread}; v[k - 5]->at(3) *= 2.0; }
        else if (k == 9) w.date[0] -= 1;
        else if (k == 10) std::swap(w.sym[0], w.sym[1]);
        else w.cls[4] += "x";
        CHECK(w.id() != p.id());
        THROWS(read_forecast(mat, w)); THROWS(read_forecast(mat, w, true));
    }
    THROWS(read_forecast(mat, p.head(29)));
    CHECK(p.id() != 0 && p.id() == p.head(30).id());
    // It also knows how its trader was trained, and traders that were trained differently do not meet.
    write_forecast(mat + "_a.forecast", p.roll, p, "seed 1"); write_forecast(mat + "_b.forecast", p.ok, p, "seed 1"); write_forecast(mat + "_c.forecast", p.ok, p, "seed 2");
    std::string words;
    CHECK(same_bits(read_forecast(mat + "_c.forecast", p, false, &words), p.ok, 30) && words == "seed 2");
    CHECK(same_bits(read_forecasts(mat, {"a", "b"}, p, &words)[1], p.ok, 30) && words == "seed 1");
    THROWS(read_forecasts(mat, {"a", "b", "c"}, p));
    write_forecast(mat + "_a.forecast", Mat(30, 9, -20.0), p, "seed 1"); CHECK(read_forecasts(mat, {"a", "b"}, p).size() == 2);
    for (double v : List{20.001, -1e6, INFINITY}) { write_forecast(mat + "_a.forecast", Mat(30, 9, v), p, "seed 1"); THROWS(read_forecasts(mat, {"a", "b"}, p)); }      // no forecast of the league
    write_forecast(mat + "_a.forecast", p.roll, p);                              // from an engine that did not write it down yet
    CHECK(read_forecast(mat + "_a.forecast", p, false, &words).T == 30 && words.empty());
    THROWS(read_forecasts(mat, {"a", "b"}, p));
    write_mat(mat, p.carry);                                                     // made elsewhere: no fingerprint
    CHECK(same_bits(read_forecast(mat, p, true), p.carry, 30));
    THROWS(read_forecast(mat, p)); THROWS(read_forecast(mat, p.head(29), true));

    // The daily series for Python: the asked rows, all 17 digits.
    const Vec one = {1.0, 0.5, 0.1}, two = {0.0, -0.25, kNaN};
    write_series(mat, {20060102, 20060103, 20060104}, 1, 3, {"a", "b"}, {&one, &two});
    CHECK(slurp(mat) == "date,a,b\n20060103,0.5,-0.25\n20060104,0.10000000000000001,nan\n");
    const std::string nowhere = (dir / "missing" / "x").string();
    THROWS(write_series(nowhere, {20060102}, 0, 1, {"a"}, {&one})); THROWS(write_mat(nowhere, p.ok)); THROWS(p.save(nowhere));

    line[1] = "30 9 4";
    refuses("a table missing", replaced(2, "price chg carry ok"), bin.substr(0, bin.size() - table));
    line[1] = "30 9 5";
    refuses("a table twice", replaced(2, "price price chg carry ok"), bin);
    {   // The last known price stays on days without a quote; the same market may not be there twice.
        Panel g = market(30, 20031215, 6);
        int t = 20, j = 0;
        while (g.ok(t, j) == 1.0) { ++j; if (j == g.N) { j = 0; ++t; } }
        g.check();
        g.price(t, j) = kNaN;
        THROWS(g.check());
        g = p; g.sym[3] = g.sym[4];
        THROWS(g.check());
    }

    // Random damage: whatever happens, an error or a panel that can be used.
    Rng r(12);
    int accepted = 0;
    for (int i = 0; i < 200; ++i) {
        at = "random damage " + std::to_string(i);
        std::string t = text, b = bin;
        for (int k = r.below(3); k >= 0; --k) {
            const auto pos = static_cast<size_t>(r.below(static_cast<int>(t.size())));
            const char c = "0123456789 .-\nexE"[r.below(17)];
            if (r.below(4) == 0) t.resize(pos + 1);
            else if (r.below(3) == 0) t.erase(pos, 1);
            else if (r.below(2)) t.insert(pos, 1, c);
            else t[pos] = c;
        }
        if (r.below(4) == 0) b[static_cast<size_t>(r.below(static_cast<int>(b.size())))] = static_cast<char>(r.below(256));
        if (!opens(t, b)) continue;
        ++accepted;
        const Panel o = Panel::load(stem);
        const Derived d = derive(o);
        for (const char* name : {"same_month", "combo_trend_calm"}) CHECK(legal(forecast(rule(name), Ctx{o, d}), d.live));
    }
    at = "";
    CHECK(accepted > 10 && accepted < 190);      // both kinds were seen
    fs::remove_all(dir);
}

struct Group { const char* name; void (*run)(); };
const Group kGroups[] = {
    {"random numbers", random_numbers}, {"statistics", statistics}, {"luck", luck}, {"missing results", missing_results},
    {"building blocks", building_blocks},
    {"calendar", calendar}, {"derived numbers", derived_numbers}, {"forecast scale and shares", forecast_scale},
    {"backtest by hand", backtest_by_hand}, {"backtest laws", backtest_laws}, {"rules a second time", rules_again},
    {"rules across markets", rules_across}, {"every rule", every_rule}, {"fuzz", fuzz}, {"options", options},
    {"neural kit", neural_kit}, {"learning inputs", learning_inputs}, {"arena", arena_math}, {"every trader", every_trader}, {"nothing to learn from", nothing_to_learn_from}, {"every first session", every_first_session}, {"linear traders twice", linear_traders_twice}, {"formula writer", formula_writer},
    {"panel files", panel_files},
    {"option mathematics", option_math}, {"option margin", option_margin}, {"option language", option_language},
    {"option accounts", option_accounts}, {"option laws", option_laws}, {"option signals", option_signals}, {"small gaps", small_gaps},
    {"league deals", league_deals}, {"league timing", league_timing}, {"league sizes", league_sizes}, {"league account", league_account}, {"league learners", league_learners}, {"league council", league_council}, {"league contest", league_contest},
    {"cross calendar", cross_calendar}, {"cross baskets", cross_baskets}, {"cross every rule", cross_every_rule}, {"cross timing", cross_timing}, {"cross equal prices", cross_equal_prices},
    {"cross planted peeks", cross_planted_peeks}, {"cross same market twice", cross_same_market_twice}};

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);    // whatever was printed is on the screen if the program dies
    use_threads(1);                              // the loops are small: on a busy computer several threads would only wait
    if (argc == 4 && std::string(argv[1]) == "fuzz" && std::isdigit(argv[2][0]) && std::isdigit(argv[3][0])) {
        const std::uint64_t from = std::stoull(argv[2]), n = std::stoull(argv[3]);
        for (std::uint64_t s = from; s < from + n; ++s) fuzz_one(s);
        std::printf("fuzz: seeds %s + %s, %d checks, %d failed\n", argv[2], argv[3], checks, failed);
        return failed ? 1 : 0;
    }
    for (const Group& g : kGroups) {
        bool wanted = argc < 2;
        for (int i = 1; i < argc; ++i) wanted |= std::string(g.name).find(argv[i]) != std::string::npos;
        if (!wanted) continue;
        const int c0 = checks, f0 = failed;
        const double t0 = seconds();
        std::printf("%-26s ", g.name);
        try { g.run(); } catch (const std::exception& e) { check(false, 0, std::string("unexpected error: ") + e.what()); }
        at = "";
        std::printf("%s %6d checks %6.2f s\n", failed == f0 ? "ok    " : "FAILED", checks - c0, seconds() - t0);
    }
    std::printf("%d checks, %d failed\n", checks, failed);
    return failed || !checks ? 1 : 0;            // a misspelt group name must not look like a success
}
