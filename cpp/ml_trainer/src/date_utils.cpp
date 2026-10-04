// date_utils.cpp -- see date_utils.hpp for the plain-words explanation.
#include "date_utils.hpp"

#include <stdexcept>

namespace {

// days_from_civil: converts a (year, month, day) calendar date into a day
// number counted from 1970-01-01 (day 0). This is the standard algorithm
// published by Howard Hinnant; every step below is part of that published
// formula, not something we invented, so it is exact for any real calendar
// date.
long long days_from_civil(long long y, unsigned m, unsigned d) {
    y -= (m <= 2) ? 1 : 0;
    long long era = (y >= 0 ? y : y - 399) / 400;
    unsigned yoe = static_cast<unsigned>(y - era * 400);          // [0, 399]
    unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1; // [0, 365]
    unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;          // [0, 146096]
    // BUG FIX (notes/ML_SPEC.md section 2/Integration notes): one civil "era" is 400
    // years = 146097 days (not 400 days!). Using `era * 400` here used to make every
    // date agree with its neighbours only WITHIN one era, and jump by about 146097 -
    // 400*... days (tens of thousands of days) at each era boundary (2000-03-01 is
    // one, since eras are counted from year 0000). trainer_py.py's days_from_civil
    // always used `era * 146097`, which is Howard Hinnant's published formula.
    return era * 146097 + static_cast<long long>(doe) - 719468;
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

} // namespace

long long parse_iso_date_to_day_number(const std::string& text, const std::string& context) {
    // Expect exactly "YYYY-MM-DD": 10 characters, dashes at positions 4 and 7,
    // digits everywhere else.
    if (text.size() != 10 || text[4] != '-' || text[7] != '-') {
        throw std::runtime_error("bad ISO date '" + text + "' at " + context +
                                  " (expected YYYY-MM-DD)");
    }
    for (int i : {0, 1, 2, 3, 5, 6, 8, 9}) {
        if (!is_digit(text[i])) {
            throw std::runtime_error("bad ISO date '" + text + "' at " + context +
                                      " (expected YYYY-MM-DD)");
        }
    }
    int year = std::stoi(text.substr(0, 4));
    int month = std::stoi(text.substr(5, 2));
    int day = std::stoi(text.substr(8, 2));
    if (month < 1 || month > 12) {
        throw std::runtime_error("bad ISO date '" + text + "' at " + context +
                                  " (month out of range)");
    }
    if (day < 1 || day > 31) {
        throw std::runtime_error("bad ISO date '" + text + "' at " + context +
                                  " (day out of range)");
    }
    return days_from_civil(year, static_cast<unsigned>(month), static_cast<unsigned>(day));
}
