// linalg.hpp
//
// Plain-words explanation: several models (ridge regression, and the Newton
// step inside logistic regression) need to solve a system of linear
// equations "A x = b" where A is a small, symmetric, (supposedly) positive
// definite matrix. The standard, numerically stable way to do that is
// Cholesky decomposition: factor A = L * L^T (L lower-triangular), then
// solve two easy triangular systems instead of one hard general one.
//
// The spec requires this exact method (not some library's general solver),
// with loops in ascending index order, and a specific rule for detecting a
// "this matrix is not safely invertible" situation: if, while building L,
// we ever meet a diagonal entry ("pivot") that has shrunk to <= 1e-14, we
// must give up and report failure rather than divide by something tiny and
// get a wild, meaningless answer.
#pragma once

#include <vector>

// Solves A * x = b for x, where A is n x n and symmetric (only the values
// are used, we do not require the caller to only fill in half of it).
// Returns true and fills `x` on success. Returns false (and leaves `x`
// empty) if a pivot <= 1e-14 is encountered -- the caller should treat that
// as "this fit failed" (see notes/ML_SPEC.md section 0).
bool cholesky_solve(const std::vector<std::vector<double>>& A, const std::vector<double>& b,
                     std::vector<double>& x);
