// commands.hpp -- one function per command of the program (see main.cpp for the list).
#pragma once

#include "cli.hpp"
#include "rules.hpp"
#include "stats.hpp"

namespace cme {

SimCfg sim_options(Args& a);      // --capital --vol --lag --buffer --cost --whole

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
