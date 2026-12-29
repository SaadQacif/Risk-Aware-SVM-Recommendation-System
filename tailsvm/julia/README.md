# TailSVM.jl

The numerical core of tailsvm in Julia: lower-tail CVaR by two closed forms, Wasserstein-1,
lexicographic ranking and the exact conformal risk control threshold with its lower bound. It uses
only the standard library and is checked against the same vectors as the Python and Rust code.
It computes in the promotion of its argument types, from `Float16` to `BigFloat` and exact
`Rational{BigInt}`; a floating type needs at least the 11 bits of precision of `Float16`, and a
lower `BigFloat` precision is refused with `ArgumentError`. The
documentation is in tailsvm/README.md of the repository.

Copyright 2026 Saad Qacif. The package is licensed under the [Apache License 2.0](LICENSE). Whoever
redistributes it or code derived from it must include the licence, keep the copyright lines of the
source files and the credit in [NOTICE](NOTICE), and state in each file they changed that they
changed it. Versions up to 0.2.1 stay available under the MIT licence.
