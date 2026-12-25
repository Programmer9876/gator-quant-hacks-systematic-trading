// commands.hpp -- one function per command of the program (see main.cpp for the list).
#pragma once

#include "cli.hpp"
#include "rules.hpp"
#include "stats.hpp"

namespace cme {

SimCfg sim_options(Args& a);      // --capital --vol --lag --buffer --cost --whole

// Forecast tables. A trader's file must have been made from exactly this panel: with other data its rows could belong to other
// days or know the future. A table made elsewhere, for instance in Python, has no fingerprint: accepted only where it says so.
void write_forecast(const std::string& path, const Mat& f, const Panel& p, const std::string& training = "");
Mat read_forecast(const std::string& path, const Panel& p, bool made_elsewhere = false, std::string* training = nullptr);
// The files stem_<name>.forecast of several traders. All must have been trained with the same options: otherwise a quick test run
// of one trader would silently replace the full one in the contest.
std::vector<Mat> read_forecasts(const std::string& stem, const std::vector<std::string>& who, const Panel& p, std::string* training = nullptr);

// The look-ahead test of the command `canary`: how many checks have failed.
int look_ahead(const Panel& p, const std::vector<const Rule*>& list, int cuts, int own, std::uint64_t seed, const SimCfg& cfg);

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
int cmd_genes(Args& a);           // genes_command.cpp
int cmd_options(Args& a);         // opt_commands.cpp
int cmd_optleague(Args& a);       // opt_league.cpp

}  // namespace cme
