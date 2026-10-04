// linalg.cpp -- see linalg.hpp for the plain-words explanation.
#include "linalg.hpp"

#include <cmath>

#include "debug_access.hpp"

bool cholesky_solve(const std::vector<std::vector<double>>& A, const std::vector<double>& b,
                     std::vector<double>& x) {
    int n = static_cast<int>(A.size());
    if (n == 0) {
        x.clear();
        return true; // nothing to solve -- a model with zero features.
    }

    // Build L such that A = L * L^T, one row at a time, left to right
    // within each row (ascending index order, as the spec requires).
    std::vector<std::vector<double>> L(n, std::vector<double>(n, 0.0));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = 0.0;
            for (int k = 0; k < j; ++k) {
                sum += VEC_AT(L, i).at(k) * VEC_AT(L, j).at(k);
            }
            if (i == j) {
                // This is the "pivot" for row i: what's left of A[i][i]
                // after subtracting what the earlier rows already account
                // for. If it has collapsed to (near) zero or gone negative,
                // the matrix is not safely positive definite -- give up.
                double pivot = VEC_AT(A, i).at(i) - sum;
                if (pivot <= 1e-14) {
                    return false;
                }
                L[i][j] = std::sqrt(pivot);
            } else {
                L[i][j] = (VEC_AT(A, i).at(j) - sum) / L[j][j];
            }
        }
    }

    // Forward substitution: solve L * y = b (ascending i).
    std::vector<double> y(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int k = 0; k < i; ++k) sum += L[i][k] * y[k];
        y[i] = (VEC_AT(b, i) - sum) / L[i][i];
    }

    // Back substitution: solve L^T * x = y (descending i).
    x.assign(n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int k = i + 1; k < n; ++k) sum += L[k][i] * x[k];
        x[i] = (y[i] - sum) / L[i][i];
    }
    return true;
}
