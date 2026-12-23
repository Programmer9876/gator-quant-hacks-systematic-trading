#include "derived.hpp"

#include <array>

namespace cme {
namespace {

// Days since 1970-01-01 (proleptic Gregorian calendar).
int serial(int y, int m, int d) {
    y -= m <= 2;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const int yoe = y - era * 400;
    const int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}
int weekday_of(int s) { return ((s % 7) + 10) % 7; }   // 1970-01-01 was a Thursday (3)

int month_days(int y, int m) { return serial(m == 12 ? y + 1 : y, m == 12 ? 1 : m + 1, 1) - serial(y, m, 1); }

}  // namespace

double era_cost(int d) { return d < 19950101 ? 3.0 : d < 20050101 ? 2.0 : 1.0; }

double trade_cost(const Panel& p, int j, int d) {
    const auto u = static_cast<std::size_t>(j);
    return (p.fee[u] + p.half_spread[u] * p.mult[u]) * era_cost(d);
}

double roll_cost(const Panel& p, int j, int d) {
    const auto u = static_cast<std::size_t>(j);
    return (2.0 * p.fee[u] + p.half_spread[u] * p.mult[u]) * era_cost(d);
}

Derived derive(const Panel& p) {
    const int T = p.T, N = p.N;
    Derived d;
    d.sig = Mat(T, N); d.live = Mat(T, N, 0.0); d.adj = Mat(T, N); d.z = Mat(T, N); d.cumz = Mat(T, N);
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N; ++j) {
        double fast = 0.0, slow = 0.0, sig = kNaN, adj = kNaN, cz = 0.0;
        int n = 0, last = -1;
        std::array<int, kLiveMinObs> flag{};                               // rolls on the 252 quotes before today's
        int rolls = 0;
        std::size_t quotes = 0;
        bool cheap = false;
        for (int t = 0; t < T; ++t) {
            if (p.ok(t, j) == 1.0) {
                if (last < 0) {
                    adj = p.price(t, j);                                   // first quote: nothing was held before it
                } else {
                    const double c = p.chg(t, j);
                    adj += c;
                    if (has(sig) && sig > 0.0) {                            // volatility known BEFORE this move
                        const double z = clip(c / sig, -kMoveCap, kMoveCap);
                        d.z(t, j) = z;
                        cz += z;
                    }
                    ++n;
                    fast += std::max(2.0 / (kVolFastSpan + 1.0), 1.0 / n) * (c * c - fast);
                    slow += std::max(2.0 / (kVolSlowSpan + 1.0), 1.0 / n) * (c * c - slow);
                    if (n >= kVolMinObs) sig = (1.0 - kVolSlowShare) * std::sqrt(fast) + kVolSlowShare * std::sqrt(slow);
                }
                int& f = flag[quotes++ % flag.size()];
                rolls -= f;
                f = last >= 0 && p.roll(last, j) == 1.0;                    // today's contract shows whether the last close was a roll
                rolls += f;
                last = t;
            }
            d.adj(t, j) = adj;
            d.sig(t, j) = sig;
            d.cumz(t, j) = n > kVolMinObs ? cz : kNaN;
            if (n >= kLiveMinObs && t - last <= kLiveMaxAge && has(sig) && sig > 0.0) {
                const double risk = sig * p.mult[static_cast<std::size_t>(j)] * std::sqrt(kDaysPerYear);
                const int day = p.date[static_cast<std::size_t>(t)];
                const double load = std::max(trade_cost(p, j, day) / (kMaxTradePerRisk * risk), rolls * roll_cost(p, j, day) / (kMaxRollsPerRisk * risk));
                cheap = load <= (cheap ? kLeaveAt : 1.0);
                d.live(t, j) = cheap ? 1.0 : 0.0;
            }
        }
    }
    int no = 0;
    for (int t = 0; t < T; ++t) {
        const int ymd = p.date[static_cast<std::size_t>(t)], y = ymd / 10000, m = ymd / 100 % 100, dd = ymd % 100, s = serial(y, m, dd);
        no = (t > 0 && d.month.back() == m && d.year.back() == y) ? no + 1 : 1;
        int left = 0;
        for (int q = dd + 1; q <= month_days(y, m); ++q) left += weekday_of(s + q - dd) < 5;
        d.year.push_back(y); d.month.push_back(m); d.day.push_back(dd); d.weekday.push_back(weekday_of(s));
        d.day_of_month_no.push_back(no); d.weekdays_left.push_back(left);
    }
    return d;
}

}  // namespace cme
