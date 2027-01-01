// opt_spec.hpp -- the small language in which an option strategy is written down.
//
//   covered_call: stock=1 legs=-1C:d30 dte=30
//   iron_condor:  legs=-1P:d20,+1P:-5,-1C:d20,+1C:+5 dte=45 exit=21 tp=50
//   calendar:     legs=-1C:atm@30,+1C:=@60
//
// One strategy per line: a name, a colon, then settings. '#' starts a comment.
//   legs=  options per unit, C or P, and which strike:
//            d30     delta nearest to 0.30              m95   95% of the fund's price           atm   nearest to the price
//            +5 -5   5% of the price above / below the strike of the leg before it              =     the same strike as it, never another one
//            free    the strike whose premium pays for the legs before it (zero-cost collar)
//          @60 behind it: this leg has 60 days to expiry instead of dte
//          legs that ask for different terms and get the same expiry: no trade on that day
//   stock=1      hold the fund with 100% of the capital                size=1   options on that share of the capital
//   dte=30       days to expiry at the start: the nearest expiry within max(3, half of it) that has a strike for every leg; monthly = only the standard monthly one (third Friday)
//   exit=21      close when 21 days or fewer are left; 0 = hold to the last day
//   tp=50 sl=200 close at a gain of 50%, a loss of 200% of the premium (no limit if the legs cost nothing together)
//   ladder=4     four parts, started one after the other
//   if=vrp>0&ts<100    start only if true (signals of the day before, see opt_smile.hpp); while= : also close when it is no longer true
//   hedge=daily  hold the fund against the options' delta at every close; hedge=0.1: only when it is off by more than 0.1
//   calm=20      size x 20 / volatility index of the day before, at most double: smaller when options are dear
#pragma once

#include <string>
#include <vector>

namespace cme::opt {

struct Leg {
    enum class By { Delta, Money, Shift, Same, Free };
    double ratio = 0;            // +1 bought, -1 sold
    bool put = false;
    By by = By::Delta;
    double x = 0;                // delta (0.30), share of the price (0.95), shift as share of the price (0.05)
    int dte = 0;                 // 0 = as the strategy
};

struct Condition { std::string signal; bool above = true; double value = 0; };

struct Spec {
    std::string name, text;
    double stock = 0, size = 1, tp = 0, sl = 0, hedge = -1, calm = 0;      // hedge: -1 none, 0 daily, > 0 band
    std::vector<Leg> legs;
    int dte = 30, exit = 0, ladder = 1;
    bool monthly = false;
    std::vector<Condition> start, stay;                                     // if= and while=

    static Spec parse(const std::string& line);
};

// A file with one strategy per line, or the text itself (strategies separated by ';').
std::vector<Spec> read_specs(const std::string& file_or_text);

}  // namespace cme::opt
