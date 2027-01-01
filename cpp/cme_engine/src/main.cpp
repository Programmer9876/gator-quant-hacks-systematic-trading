// main.cpp -- the CME futures engine. Run without arguments for the list of commands.
#include <cstdio>
#include <exception>
#include <string>

#include "commands.hpp"

namespace {

int help() {
    std::puts(
        "cme_engine <command> [--option value ...]\n"
        "\n"
        "  info     what is in the data: markets, start dates, volatility, trading cost\n"
        "  rules    backtest the classic strategies   --rules all|a,b,c --from 19850101 --split 20130101 --out stem\n"
        "  canary   look-ahead test: replaces the future by junk, no past forecast may change   --rules --cuts --own-cuts\n"
        "  dump     write one table for the Python cross-check   --what sig|live|cumz|<rule> --out file\n"
        "  sim      backtest a forecast table made elsewhere   --forecast file [--rescale | --direct] --out stem\n"
        "  league   train the AI traders walk-forward and let them compete   --agents all|a,b --from --split --out stem\n"
        "  arena    head-to-head, Elo and joint decisions of finished traders   --forecasts stem --agents a,b,c --out stem\n"
        "  stress   costs, delays, small accounts, missing groups, luck    --forecasts stem --agents a,b,c --trials N\n"
        "  orders   what to trade in the next session (paper trading)       --trader NAME --capital X --positions FILE\n"
        "  genes    formulas written by the machine, walk-forward   --votes random,evolved,fresh,strict,crowd,rest,broad --seed 1 --out stem\n"
        "  options  covered calls, puts, spreads, hedges on real option quotes   --chain stem --specs file|'name: legs=...' --out stem\n"
        "           --what sim|signals|canary  --cost 1 --margin none|broker|scan --book (all in one account)\n"
        "  optleague AI traders for options: walk-forward contest on the same menu   --chains a,b --traders all|a,b --from --split --canary DATE --out stem\n"
        "  bench    speed of the engine\n"
        "\n"
        "common options: --panel data/cme/panel_dev  --lag 1  --cost 1  --vol 0.10  --capital 1e7  --buffer 0.1  --whole");
    return 2;
}

int run(int argc, char** argv) {
    if (argc < 2) return help();
    const std::string cmd = argv[1];
    try {
        cme::Args a(argc, argv, 2);
        if (cmd == "info") return cme::cmd_info(a);
        if (cmd == "rules") return cme::cmd_rules(a);
        if (cmd == "canary") return cme::cmd_canary(a);
        if (cmd == "dump") return cme::cmd_dump(a);
        if (cmd == "sim") return cme::cmd_sim(a);
        if (cmd == "bench") return cme::cmd_bench(a);
        if (cmd == "league") return cme::cmd_league(a);
        if (cmd == "arena") return cme::cmd_arena(a);
        if (cmd == "stress") return cme::cmd_stress(a);
        if (cmd == "orders") return cme::cmd_orders(a);
        if (cmd == "genes") return cme::cmd_genes(a);
        if (cmd == "options") return cme::cmd_options(a);
        if (cmd == "optleague") return cme::cmd_optleague(a);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::fprintf(stderr, "unknown command: %s\n\n", cmd.c_str());
    return help();
}

}  // namespace

int main(int argc, char** argv) {
    const int code = run(argc, argv);
    if (std::fflush(stdout) == 0 && !std::ferror(stdout)) return code;
    std::fprintf(stderr, "error: cannot write what was printed (is the disk full?)\n");      // a table or a verdict that got lost is no success
    return code ? code : 1;
}
