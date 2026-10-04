// date_utils.hpp
//
// Plain-words explanation: the dataset stores dates as text like
// "2024-03-07". To compare two dates (e.g. "is this training row's target
// date far enough before the decision date?") we cannot just compare the
// text, and we cannot just compare "YYYYMMDD" as one big integer either,
// because that gets the number of days BETWEEN two dates wrong (months
// have different lengths). So we convert every date into a single whole
// number: "how many days since a fixed starting point (1970-01-01)". Once
// dates are day-numbers, comparing/subtracting them is just normal integer
// arithmetic and is always correct.
//
// The conversion formula used here (days_from_civil) is a well-known,
// widely published algorithm (Howard Hinnant's civil_from_days family). It
// is exact for the ordinary (Gregorian) calendar over a huge date range,
// which is all we need.
#pragma once

#include <cstdint>
#include <string>

// Parses "YYYY-MM-DD" and returns the day-number (days since 1970-01-01,
// may be negative for dates before that -- we never hit that here, but the
// formula supports it). Throws std::runtime_error with a clear message if
// the text is not a well-formed ISO date (wrong length, wrong punctuation,
// month out of 1..12, day out of 1..31).
//
// `context` is used only to make error messages useful, e.g.
// "row 12 (row_id=7), column decision_ts".
long long parse_iso_date_to_day_number(const std::string& text, const std::string& context);
