// rules_calendar.cpp -- "it is that time of the year". Uses the calendar date only, never the list of future sessions.
//
// A forecast made at the close of day t is traded at the close of t+1 and first earns money on t+2 (with the standard
// lag), so every rule here looks at the weekday two steps ahead.
#include "rules.hpp"

namespace cme {
namespace {

using std::size_t;

// Month (1-12) of the second weekday after day t.
int month_ahead(const Derived& d, int t) {
    const auto u = static_cast<size_t>(t);
    return d.weekdays_left[u] >= 2 ? d.month[u] : d.month[u] % 12 + 1;
}

void only(const Ctx& c, Mat& o, const std::string& cls) {
    for (int j = 0; j < c.p.N; ++j) if (c.p.cls[static_cast<size_t>(j)] != cls) for (int t = 0; t < c.p.T; ++t) o(t, j) = kNaN;
}

}  // namespace

void add_calendar_rules(std::vector<Rule>& r) {
    r.push_back({"same_month", "seasonal", "average move in the same calendar month of all earlier years (at least five; Keloharju et al. 2016)",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [&](const Line& s, Vec& y) {
                         // finished months only: sum[m] and years[m] change when a month is over
                         double sum[13] = {}, now = 0.0;
                         int years[13] = {}, cur = 0, of = 0, days = 0;
                         for (size_t k = 0; k < y.size(); ++k) {
                             const int m = c.d.month[static_cast<size_t>(s.t[k])], year = c.d.year[static_cast<size_t>(s.t[k])];
                             if (m != cur || year != of) {                    // a market that stops may return in the same month of another year
                                 if (cur && days >= 15) { sum[cur] += now; ++years[cur]; }
                                 cur = m; of = year; now = 0.0; days = 0;
                             }
                             if (has(s.z[k])) { now += s.z[k]; ++days; }
                             const int a = month_ahead(c.d, s.t[k]);
                             y[k] = years[a] >= 5 ? sum[a] / years[a] : kNaN;
                         }
                     });
                 }});
    r.push_back({"same_weekday", "seasonal", "average move on the same weekday, recent years count most (exponential, span 104 weeks; contains the drift as well)",
                 [](const Ctx& c, Mat& o) {
                     per_market(c, o, [&](const Line& s, Vec& y) {
                         double num[5] = {}, den[5] = {};
                         const double q = 1.0 - 2.0 / 105.0;                             // about 104 weeks
                         for (size_t k = 0; k < y.size(); ++k) {
                             const auto w = static_cast<size_t>(c.d.weekday[static_cast<size_t>(s.t[k])]);
                             if (w < 5 && has(s.z[k])) { num[w] = q * num[w] + s.z[k]; den[w] = q * den[w] + 1.0; }
                             const size_t a = (w + 2) % 5;
                             y[k] = den[a] > 30.0 ? num[a] / den[a] : kNaN;
                         }
                     });
                 }});
    r.push_back({"turn_of_month", "seasonal", "stocks: long on the last and the first three trading days of a month (Lakonishok, Smidt 1988); the last day is missed when a holiday follows it",
                 [](const Ctx& c, Mat& o) {
                     for (int t = 0; t < c.p.T; ++t) {
                         const auto u = static_cast<size_t>(t);
                         const bool in = c.d.weekdays_left[u] <= 2 || c.d.day_of_month_no[u] == 1;
                         for (int j = 0; j < c.p.N; ++j) o(t, j) = in ? 1.0 : 0.0;
                     }
                     only(c, o, "EQUITY");
                 }});
    r.push_back({"halloween", "seasonal", "stocks: long from November to April, flat in summer (Bouman, Jacobsen 2002)",
                 [](const Ctx& c, Mat& o) {
                     for (int t = 0; t < c.p.T; ++t) { const int m = month_ahead(c.d, t); for (int j = 0; j < c.p.N; ++j) o(t, j) = m >= 11 || m <= 4 ? 1.0 : 0.0; }
                     only(c, o, "EQUITY");
                 }});
}

}  // namespace cme
