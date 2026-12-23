// commands.hpp -- one function per command of the program (see main.cpp for the list).
#pragma once

#include "cli.hpp"
#include "rules.hpp"
#include "stats.hpp"

namespace cme {

SimCfg sim_options(Args& a);      // --capital --vol --lag --buffer --cost --whole

// Forecast tables. A trader's file must have been made from exactly this panel: with other data its rows could belong to other
// days or know the future. A table made elsewhere, for instance in Python, has no fingerprint: accepted only where it says so.
void write_forecast(const std::string& path, const Mat& f, const Panel& p);
Mat read_forecast(const std::string& path, const Panel& p, bool made_elsewhere = false);

int cmd_info(Args& a);
int cmd_rules(Args& a);
int cmd_canary(Args& a);
int cmd_dump(Args& a);
int cmd_sim(Args& a);
int cmd_bench(Args& a);
int cmd_league(Args& a);          // league.cpp
int cmd_arena(Args& a);           // arena.cpp
int cmd_stress(Args& a);          // stress.cpp
int cmd_orders(Args& a);          // orders.cpp

}  // namespace cme
