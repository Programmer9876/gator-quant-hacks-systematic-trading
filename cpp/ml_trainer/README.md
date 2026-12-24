# ml_trainer (C++)

This is the C++ half of the "two independent implementations of the same
algorithm" plan in `notes/ML_SPEC.md`. There is a Python version too
(`src/ml/trainer_py.py`, built separately) that is supposed to produce the
same numbers. This program exists so the heavy, loop-heavy parts (thousands
of walk-forward refits inside bootstraps / overfitting checks) can run much
faster than pure Python, while the Python version stays as the simple,
trusted reference to check it against.

Everything below is written assuming you (the owner) are comfortable with
Python but new to C++ -- every "how do I run this" step is spelled out.

## 1. Building it

You only need to do this once per code change. There are three build
scripts, for three different purposes:

| Script | What you get | When to use it |
|---|---|---|
| `build.sh` | `build/ml_trainer.exe` -- fast, optimized | Normal, everyday use |
| `build_debug.sh` | `build/ml_trainer_debug.exe` -- slow, heavily checked | Something looks wrong and you want the program to catch its own mistakes (out-of-range array access, etc.) instead of silently producing bad numbers |
| `build_msvc_asan.bat` | `build_asan/ml_trainer_asan.exe` -- slow, extra memory checks | A deeper "did this corrupt memory" check, using Microsoft's compiler instead of the usual one |

From a Git Bash / WSL-style terminal, in this folder:

```bash
bash build.sh
bash build_debug.sh
```

For the MSVC one, double-click `build_msvc_asan.bat` in Windows Explorer,
or run it from a plain `cmd.exe` window (it sets up the Visual Studio
environment itself, you do not need a special "Developer Command Prompt"):

```
build_msvc_asan.bat
```

> **Known issue on this machine:** `build_msvc_asan.bat` currently fails to
> compile here because the Windows SDK is not installed alongside Visual
> Studio 2022 (`C:\Program Files (x86)\Windows Kits\10\Include` does not
> exist, so `cl.exe` cannot find even basic headers like `math.h`). The
> script itself is correct -- it runs `vcvars64.bat` and then `cl` with
> exactly the flags notes/ML_SPEC.md's task asked for. Fixing this needs the
> Visual Studio Installer to add the "Windows 10/11 SDK" component, which
> counts as installing system software, so it was intentionally left for
> you to do if/when you want that extra check. `build.sh` and
> `build_debug.sh` (MinGW g++) both work today and do not need the SDK.

If you use CLion: just open this folder (or the whole repo) in CLion and
let it load `CMakeLists.txt`. It builds the same program the same way as
`build.sh`, into the same `build/` folder, which also makes CLion's
debugger and clang-tidy available. The program is called `ml_trainer.exe` on
Linux and macOS too, because that is the name the Python side looks for.

All three recipes compile with `-Wall -Wextra -Wpedantic` (or MSVC's
equivalent) and the project currently builds with **zero warnings**.

The two MinGW recipes (`build.sh`, `build_debug.sh`) and `CMakeLists.txt` (for GCC, Clang
and Apple's Clang) also pass `-ffp-contract=off`: it forbids the compiler from fusing a
multiply and an add into one rounding step ("fused multiply-add"), which would change the
last bit of a result.
Python never fuses them, so without the flag a build for a newer CPU could stop agreeing
with the Python reference bit for bit. Keep the flag if you write your own build command.

## 2. What the program does

One executable, `ml_trainer.exe`, with four subcommands:

```
ml_trainer walkforward --data FILE --config FILE --out FILE [--coefs FILE]
ml_trainer bootstrap   --series FILE --block N --reps N --seed N --out FILE
ml_trainer pbo         --matrix FILE [--S N] --out FILE
ml_trainer permtest    --x FILE --y FILE --reps N --seed N --out FILE
```

Every flag can be written as `--name value` or `--name=value`. Any problem
(bad file, bad data, bad flag) prints `Error: ...` to the screen and exits
with exit code 1 -- nothing is ever silently ignored. That includes a flag
the command does not know: `pbo --s 4` (lower-case s) is refused with
`Error: unknown flag --s for 'pbo' (allowed: ...)` instead of quietly running
with the default `S=16`. Running out of memory is also a clean
`Error: out of memory ...` (exit code 1), never a crash.

**A result file that cannot be written completely is an error too.** Opening a
file for writing can succeed and the writing still fail later -- the disk fills
up, a USB stick or network drive disappears, the program reading a pipe stops.
Every command checks, after its last write, that everything reached the file
(it flushes, closes, and looks at the stream's state), and if not it prints
`Error: failed while writing the output file <path>: not all of the data could
be written (...). The file is incomplete -- do not use it` and exits with code 1.
The incomplete file is left on disk as it is; the exit code (and the message) are
how a script finds out, so **always check the exit code before trusting a result
file**. Commands with two result files (`bootstrap`, `pbo`, `permtest`: `--out`
and `<out>_summary.csv`) finish and check `--out` before they touch the summary.

**Input files must use LF or CRLF line endings.** A file that uses the old
Mac-style bare carriage return (`\r` on its own, what Excel's "CSV
(Macintosh)" saves) is refused with a clear error rather than being read as
one giant line. Re-save it as an ordinary CSV. A read that fails part-way (a
failing disk, a lost network drive) is an error too, never a shorter file.

### 2.1 `walkforward` -- train-and-predict one row at a time

This is the main event: for every row of your dataset, it pretends to stand
at that row's decision date, builds a training set from only the data that
would really have been available by then (no lookahead), fits the model
you chose, and predicts that one row. See `notes/ML_SPEC.md` sections 0-4
for the exact math; this program follows it literally (same summation
order, same tie-break rules, same RNG) so that it can be checked against
the Python version number-for-number.

**`--data`**: a CSV with this exact header:

```
row_id,decision_ts,target_end,y,<feature 1>,<feature 2>,...
```

- Must already be sorted by `decision_ts` (ascending; ties are fine) --
  the program checks this and refuses to run on an unsorted file.
- `decision_ts` / `target_end` are `YYYY-MM-DD` dates.
- `y` may be blank (meaning "not realized yet"); every feature may be
  blank too (meaning "missing"). A blank cell anywhere else (row_id,
  decision_ts) is an error.
- A feature column that contains `inf` (for example a ratio that divided by
  zero) or numbers so huge that their sum overflows cannot be standardized;
  in any fit whose training rows include such values that ONE column is
  dropped (treated like a constant column: coefficient 0, not counted in
  `n_features_used`) and every other feature is fitted normally. See
  `notes/ML_SPEC.md` section 10. An `inf` in the row that is being predicted
  counts as a blank cell. Better still: replace `inf` with a blank cell.
- No quoted fields -- do not put commas inside a cell.

**`--config`**: a plain text file of `key=value` lines (blank lines and
`#comment` lines are ignored). `model` is required; every other key has the
default shown:

```
model=ridge            # ridge | enet | logit | gbm  (no default -- must be set)
lambda=1.0
alpha=0.5
min_train=36
embargo_days=0
inner_cv=0              # 0 or 1
lambda_grid=0.01,0.1,1,10,100
inner_folds=5
gbm_n_trees=100
gbm_lr=0.05
gbm_max_depth=2
gbm_min_leaf=5
max_iter=10000
tol=1e-10
n_threads=0             # 0 = use every available CPU thread
```

**`--out`** (`preds.csv`), written for every data row:

```
row_id,decision_ts,n_train,pred,prob,lambda_used,n_features_used,status
```

- `prob` is only meaningful for `model=logit` (otherwise `nan`).
- `lambda_used` is `nan` for `model=gbm` (gbm has no lambda).
- `status` is `ok`, `too_few` (fewer than `min_train` eligible training
  rows), or `fail` (the linear solve inside ridge/logit hit a
  numerically-unsafe matrix; see spec section 0's Cholesky pivot rule).

**`--coefs`** (`coefs.csv`, optional, skipped for `model=gbm` since a tree
has no coefficients):

```
row_id,b0,<feature 1>,<feature 2>,...
```

`b0` is the training mean of `y` for ridge/enet, or the fitted intercept
for logit. Rows where `status != ok` are filled with `nan`.

Walk-forward is parallelized across CPU threads (one thread per batch of
rows); because every row's fit only reads the shared data and writes to
its own output row, the answer is byte-for-byte identical no matter how
many threads you use (verified: running with `n_threads=1` and
`n_threads=12` on the same input produces an identical `preds.csv` and
`coefs.csv`).

### 2.2 `bootstrap` -- moving-block bootstrap of a return series

**`--series`**: a CSV with a one-line header (any text) then one number per
line -- the return series. No blank/missing values allowed.
**`--block`**: block length `L` (must be between 1 and the series length).
**`--reps`**: how many bootstrap repetitions `B`.
**`--seed`**: starting seed for the RNG (see "Determinism" below).

**`--out`**: a CSV `rep,mean,sharpe` with one row per repetition (`rep`
counts from 0). `sharpe` is `mean / sample_sd * sqrt(252)`, or `nan` if the
resampled series has zero variance. A second file, `<out-stem>_summary.csv`
next to it (`quantile,mean,sharpe`), holds 9 quantile rows (`0.025, 0.05,
0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975`) of both columns, using numpy's
`'linear'` (type-7) method.

### 2.3 `pbo` -- Probability of Backtest Overfitting (CSCV)

**`--matrix`**: a CSV with a header line of strategy names (just used to
count how many strategies there are, N) then T rows of N numbers each --
strategy k's return in time period t. No missing values allowed.
**`--S`**: how many blocks to split the T rows into (must be even, and at
most T). Defaults to 16, matching the spec's own example. `pbo` tries every
way of choosing S/2 of the S blocks as the in-sample half, i.e. C(S, S/2)
combinations (12,870 for S=16), so **S is limited to 24** (2,704,156
combinations); a larger S (`--S 40` would be 1.4e11 combinations) is refused
up front with an error that names the limit, instead of eating all the memory.

**`--out`**: a CSV `combo_index,lambda_c` with every in-sample/out-of-sample
combination's `lambda_c` (one row per combination, `combo_index` counting
from 0 in the lexicographic order the combinations were generated). The
single PBO number (the fraction of combinations with `lambda_c <= 0`) goes in
a second file, `<out-stem>_summary.csv` (header `pbo`, one value row).

### 2.4 `permtest` -- permutation test of a Pearson correlation

**`--x`**, **`--y`**: each a CSV with a one-line header then one number per
line, same length as each other. Blank cells become "missing"; only rows
where *both* x and y are present are used (and that is also the only data
that gets permuted).
**`--reps`**, **`--seed`**: as above.

**`--out`**: a CSV `rep,r_perm` with one row per permutation (`rep` counts
from 0). `r_obs` and `p_value` go in a second file, `<out-stem>_summary.csv`
(header `r_obs,p_value`, one value row). `p_value` is two-sided:
`(1 + number of permutations with |r| >= |r_obs|) / (reps + 1)`, where an `|r|`
within 1e-12 of `|r_obs|` counts as equal (exact ties differ in the last bit).

> The file layouts above for `bootstrap`/`pbo`/`permtest` are the ones both
> trainers (this program and `src/ml/trainer_py.py`) agreed on --
> `notes/ML_SPEC.md` section 7 pins them down: `--out` holds only the
> per-repetition / per-combination table and the aggregate numbers live in
> the `_summary.csv` companion file, so both languages' files can be diffed
> as plain one-header CSVs.

### 2.5 `inventory` -- the v2 inventory allocator (a fifth subcommand)

```
ml_trainer inventory --steps FILE --params FILE --out FILE
```

Not a statistics tool: it is the fast core of the v2 inventory + intraday
strategy. It does what `allocate()` and then `orders()` in `src/bot/inventory.py`
do, for many decision steps at once, and gives the same numbers to the last bit
(contract C1/C2). Code: `src/cmd_inventory.{hpp,cpp}`.

**`--steps`**: a CSV with the columns `step_id,stock,net_usd,current_usd,limit_usd,hour_usd_volume_now`
(any column order; header required). One row per stock per step; rows with the
same `step_id` form one step, in the order the rows appear (all sums add the
stocks in that order, so write them in the same order as the Python dicts).
Numbers must be finite, `limit_usd >= 0`, `hour_usd_volume_now >= 0` (clean NaN or
negative limits to 0 on the Python side, as `inventory.py` does). The same stock
twice in one step is an error.

**`--params`**: a CSV `key,value` with `gross_cap_usd`, `part_cap`, `neutral_tol`
(all `>= 0`). Optional `py_sum` (0 or 1, default 1): 1 adds dollars exactly like
Python's built-in `sum()` -- compensated since Python 3.12, which is what
`inventory.py` uses and which otherwise differs from a plain loop in the last bit
in about 0.2% of rows; 0 is a plain left-to-right loop. Other keys are ignored.

**`--out`**: `step_id,stock,target_usd,order_usd`, one row per input row, same
order, 17 significant digits, never `-0`.

The rules per step, in order:

1. `target = net` clipped to `[-limit, +limit]`.
2. Decreases are always allowed (shrinking on the same side, or going to zero).
   A side flip first goes to zero; the part on the new side is an increase.
3. Increases share the room `gross_cap_usd - sum|position after decreases|`
   (not below 0). The stocks that increase are served by ascending
   `|current| / limit` (least allocated first, ties by stock name): full increase
   while the room lasts, the stock where it runs short gets what is left, the rest 0.
4. If `|long - short| > neutral_tol * gross`, the larger side is cut down to the smaller
   one. If every increase of rule 3 was granted in full, it is multiplied by smaller/larger.
   If the room ran out, the increases of this step are taken back first (all by the same
   factor) and what was already held is sold only if it is more than `neutral_tol` out of
   balance by itself. `neutral_tol >= 1` never triggers (use it for long-only books);
   with `neutral_tol < 1` a book with no short side is scaled to zero.
5. `order = target - current` clipped to `+/- part_cap * hour_usd_volume_now`.

Input numbers are read with `std::from_chars` and written with `std::to_chars`
(general format, 17 digits): both are exactly rounded like `strtod`/`printf`
(checked on 3 million values) but about 20x faster than MinGW's versions.
Checks live in `sandbox/mft/cpp/`: `toy_cases.py` (42 hand-checked cases, fuzz,
error cases and a 1,000,000-row speed test) and `parity_vs_inventory.py` (compares
with the real `src/bot/inventory.py`).

## 3. Determinism (why this matters)

Every random number in this program comes from one small, exactly-specified
generator (`splitmix64`, see `src/splitmix64.hpp`) seeded by `--seed`. Given
the same seed, the program always produces the same sequence of random
draws -- run it twice with the same seed and you get byte-identical output
(checked: two `bootstrap` runs with the same `--seed` produced identical
files). Every sum (means, variances, dot products, gradients) is a plain
loop from the first element to the last -- never a library "sum the whole
array" call -- so the arithmetic is the same every time, on every machine,
regardless of how many threads are used.

Two more details make the answers match the Python reference to the last bit
(`notes/ML_SPEC.md` sections 3, 11 and 12):

- **The logistic-regression Hessian is built in one fixed order.** Only its upper
  triangle is computed, every term as `(w*x_a)*x_c` with the lower feature index
  first, and the lower triangle is a copy. (Floating-point multiplication is not
  associative, and the solver only reads the lower triangle, so an earlier version
  that computed the lower triangle the other way round solved a slightly different
  matrix than Python and the answers differed by up to ~1e-8.)
- **`exp()` and `log1p()` are the program's own** (`src/detmath.cpp`), not the
  compiler's maths library. Python's library and MinGW's round their last bit
  differently for about 1 input in 200 (`exp`) and 1 in 5 (`log1p`), and the
  logistic-regression solver amplifies that into answers that differ by up to
  ~2e-8. The program's own versions use only `+ - * /` (rounded identically on every
  computer), so Python and C++ now return the same bits. Only logistic regression
  and its `prob` output use them; `pbo`'s `log` is still the library's.

## 4. Source layout

Each file does one small job (so it is easy to read top to bottom):

- `splitmix64.hpp` -- the one RNG every subcommand uses.
- `date_utils.*` -- turns `"YYYY-MM-DD"` into a day-number so dates can be
  compared/subtracted correctly.
- `csv_io.*` -- reads the dataset CSV and the small series/matrix/column
  CSVs. No quoted-field support (kept deliberately simple).
- `config.*` -- reads the `key=value` config file for `walkforward`.
- `cli_utils.*` -- `--flag value` parsing (and refusing unknown flags), the
  one shared "read a file into lines" function (`read_text_lines`),
  `%.17g` number formatting, strict text-to-number parsing, and the two functions
  every command writes its result files through (`open_output_file` /
  `finish_output_file`, which turn a failed or partial write into an error).
- `detmath.*` -- the program's own `exp()` and `log1p()` (see "Determinism").
- `parallel_guard.hpp` -- `ParallelErrorTrap`: lets an error (such as "out of
  memory") raised inside an OpenMP parallel loop travel out as a normal
  `Error: ...` instead of crashing the program; also commits some stack
  early so that reporting the error cannot itself fail.
- `linalg.*` -- Cholesky solve (used by ridge and by logistic regression's
  Newton step).
- `stats_utils.*` -- mean/variance/quantile/correlation helpers shared by
  everything.
- `preprocessing.*` -- per-feature standardization (mean/sd from training
  rows only; drops near-constant, all-missing and non-finite (`inf`) features).
- `models.*` -- ridge, elastic-net, logistic regression.
- `gbm.*` -- the gradient-boosted-tree model (kept separate from
  `models.*` because it is a tree, not a set of coefficients).
- `walkforward.*` -- runs the walk-forward loop over every row, including
  the inner-cross-validation lambda search; parallelized with OpenMP.
- `cmd_walkforward.*`, `cmd_bootstrap.*`, `cmd_pbo.*`, `cmd_permtest.*` --
  one file per subcommand: read flags, call the real logic above, write
  the output CSV.
- `debug_access.hpp` -- the `VEC_AT()` macro: bounds-checked `.at()` in
  debug builds, fast `operator[]` in release builds.
- `main.cpp` -- the entry point; picks a subcommand and reports errors.
- `tests/detmath_probe.cpp` -- NOT part of `ml_trainer.exe` (the build scripts only
  compile `src/*.cpp`). A small helper that `tests/test_ml_detmath.py` compiles by
  itself to ask `detmath.cpp` for its answers and compare them bit for bit with
  Python's.

## 5. Quick smoke test

A tiny end-to-end check, using a synthetic dataset (no real project data
needed):

```bash
bash build.sh
# (write a small dataset.csv and config.txt -- see section 2.1 above for
#  the exact formats -- or reuse the ones the C++ job used while building
#  this, described in its summary)
build/ml_trainer.exe walkforward --data dataset.csv --config config.txt \
    --out preds.csv --coefs coefs.csv
```

This was done during development with a 150-row synthetic dataset across
all four models (ridge, enet, logit, gbm), with and without `inner_cv`, and
separately for `bootstrap`/`pbo`/`permtest` with synthetic series/matrix/x,y
files -- all four subcommands ran cleanly, produced sane-looking numbers
(e.g. `pbo` reported a high overfitting probability on a matrix of pure
random noise, which is exactly what CSCV should find), and `walkforward`
gave byte-identical `preds.csv`/`coefs.csv` whether run with 1 thread or 12.
