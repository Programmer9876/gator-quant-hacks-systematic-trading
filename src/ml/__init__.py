"""
src/ml -- the machine-learning trainer package.

This package has two independent implementations of the SAME algorithm (see
notes/ML_SPEC.md): this Python one (trainer_py.py, the "reference" -- easy to read,
slower) and a C++ one (cpp/ml_trainer/, built separately -- fast, used for the heavy
loops). A comparison script runs both on the same input and checks the numbers match.
"""
