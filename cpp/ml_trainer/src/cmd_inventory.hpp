// cmd_inventory.hpp
//
// CLI glue for the `inventory` subcommand: the fast core of the v2 inventory + intraday
// strategy (contract C1/C2). It does what src/bot/inventory.py's allocate() and orders()
// do, for many "steps" at once, and must give the SAME numbers digit for digit.
//
// Flags: --steps FILE --params FILE --out FILE
//
// Input --steps (CSV, header required, columns may come in any order):
//   step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now
//   One row per (step, stock). A step is all rows that share a step_id (they need not be
//   next to each other in the file). Inside a step the rows are processed in file order, so
//   every sum below adds the stocks in the order the rows are written.
//
// Input --params (CSV: key,value). Required keys: gross_cap_usd, part_cap, neutral_tol.
//   Optional key py_sum (0 or 1, default 1): 1 adds the dollars the way Python's built-in
//   sum() does (compensated sum since Python 3.12, which is what src/bot/inventory.py uses),
//   0 adds with a plain left-to-right loop. Other keys are ignored.
//
// Output --out (CSV): step_id,stock,target_usd,order_usd -- one row per input row, in the
//   same order, numbers printed with 17 significant digits.
//
// The rules (per step), in this exact order:
//   1. target = net clipped to [-limit, +limit].
//   2. Decreases are always allowed: a position that shrinks (|target| < |current|, same
//      side) or goes to zero shrinks at once; a position that flips side first goes to zero
//      (the part on the new side is an increase, see 3).
//   3. Increases share the room  gross_cap_usd - sum|current after decreases|.  The stocks
//      that want to increase are served in order of ascending |current|/limit (least
//      allocated first; equal ratios by stock name). Each gets its full increase while the
//      room lasts; the stock where the room runs short gets what is left; later ones get 0.
//   4. If |long total - short total| > neutral_tol * gross (gross = long + short totals),
//      the larger side is cut down to the smaller one:
//        - every increase of rule 3 was granted in full: the larger side is multiplied by
//          smaller/larger;
//        - the room ran short: the larger side's increases of this step are taken back first
//          (all by one factor), and what it already held is sold (all by one factor) only if it
//          is more than neutral_tol out of balance by itself. Without this, the freed room is
//          handed out again at the next step and two stocks of one side swap dollars for ever.
//      (neutral_tol >= 1 can never trigger, so it switches the rule off.)
//   5. order = target - current, clipped to +/- part_cap * hour_usd_volume_now.
#pragma once

#include <map>
#include <string>

int cmd_inventory(const std::map<std::string, std::string>& flags);
