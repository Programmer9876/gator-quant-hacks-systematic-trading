// detmath.hpp
//
// Plain-words explanation: logistic regression needs two maths-library functions, exp() and
// log1p() (the sigmoid and the log-loss are built from them). The standard library that comes
// with a compiler rounds their results in the last bit in its OWN way, and different libraries
// (Python on Windows uses Microsoft's, this program's MinGW compiler uses another) disagree in
// that last bit for roughly 1 input in 200 (exp) and 1 in 5 (log1p) -- measured. That is only a
// 1e-16 relative difference, but the logistic-regression solver compares two almost equal
// objective values to decide how far to step, and its final answer then drifts apart by up to
// ~2e-8 between the two trainers (notes/ML_SPEC.md section 11). So both trainers use THEIR OWN
// exp() and log1p(), written below and in src/ml/trainer_py.py with exactly the same sequence of
// additions, multiplications and divisions (notes/ML_SPEC.md section 12). Every one of those
// steps is rounded identically by any computer that follows the IEEE-754 double standard, so the
// two trainers now get the SAME number back, bit for bit.
//
// Both functions are accurate to about 1-2 units in the last place (ulp), as good as the
// library ones for this purpose. They are NOT general-purpose replacements: det_log1p() is
// only meant for numbers between 0 and 1, which is all the log-loss ever hands it.
#pragma once

// exp(x), for any x. NaN gives NaN; x above ~709.78 gives +infinity; x below ~-745.13 gives 0.
// (The trainers only ever call it with x <= 0.)
double det_exp(double x);

// log(1 + z), for z in [0, 1] (z = exp(-|t|) in the log-loss). NaN gives NaN, 0 gives 0.
// Results for z outside [0, 1] are not defined by the spec (they are still the same in both
// trainers, but they are not accurate).
double det_log1p(double z);
