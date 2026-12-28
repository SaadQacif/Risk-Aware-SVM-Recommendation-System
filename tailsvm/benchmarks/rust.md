| workload | threads | median (95% interval) | p95 | p99 | allocations | bytes allocated |
| --- | --- | --- | --- | --- | --- | --- |
| lower_cvar, 1 distribution | 1 | 50.294 ns (50.187 ns to 50.527 ns) | 59.533 ns | 72.537 ns | 0 | 0 B |
| cvar_rounding_bound, 5 levels | 1 | 68.576 µs (67.186 µs to 69.039 µs) | 72.684 µs | 80.033 µs | 126 | 13840 B |
| lower_cvar_batch, 1000 distributions | 1 | 17.863 µs (17.503 µs to 18.215 µs) | 35.910 µs | 38.305 µs | 0 | 0 B |
| lower_cvar_batch_par, 1000 distributions | 1 | 38.114 µs (35.098 µs to 41.409 µs) | 62.068 µs | 80.204 µs | 0 | 0 B |
| lower_cvar_batch_par, 1000 distributions | 2 | 53.067 µs (49.544 µs to 53.980 µs) | 66.771 µs | 77.789 µs | 0 | 0 B |
| lower_cvar_batch_par, 1000 distributions | 4 | 54.054 µs (51.981 µs to 57.361 µs) | 72.720 µs | 81.404 µs | 0 | 0 B |
| lower_cvar_batch, 100000 distributions | 1 | 1.899 ms (1.883 ms to 1.920 ms) | 2.471 ms | 2.928 ms | 0 | 0 B |
| lower_cvar_batch_par, 100000 distributions | 1 | 2.007 ms (1.992 ms to 2.039 ms) | 3.302 ms | 3.675 ms | 0 | 0 B |
| lower_cvar_batch_par, 100000 distributions | 2 | 1.306 ms (1.286 ms to 1.338 ms) | 1.790 ms | 1.874 ms | 0 | 0 B |
| lower_cvar_batch_par, 100000 distributions | 4 | 795.909 µs (784.377 µs to 815.883 µs) | 1.090 ms | 1.633 ms | 0 | 0 B |
| lower_cvar_batch, 1000000 distributions | 1 | 36.743 ms (36.459 ms to 37.007 ms) | 40.274 ms | 44.923 ms | 0 | 0 B |
| lower_cvar_batch_par, 1000000 distributions | 1 | 32.946 ms (32.616 ms to 33.322 ms) | 37.529 ms | 40.693 ms | 0 | 0 B |
| lower_cvar_batch_par, 1000000 distributions | 2 | 18.145 ms (17.799 ms to 18.349 ms) | 20.683 ms | 24.026 ms | 0 | 0 B |
| lower_cvar_batch_par, 1000000 distributions | 4 | 12.165 ms (12.047 ms to 12.376 ms) | 14.510 ms | 15.333 ms | 0 | 0 B |
| conformal threshold, 10000 users, 50000 candidates | 1 | 770.563 µs (763.654 µs to 779.297 µs) | 880.545 µs | 1.021 ms | 29 | 1224776 B |
| cvar_scores, 100000 items | 1 | 8.853 ms (8.808 ms to 9.021 ms) | 14.835 ms | 16.977 ms | 347 | 6131536 B |
| cvar_scores, 2000 rows of 50 distinct distributions | 1 | 2.994 ms (2.972 ms to 3.007 ms) | 3.398 ms | 4.428 ms | 42398 | 1976724 B |
| cvar_scores, 20000 rows of 50 distinct distributions | 1 | 25.098 ms (24.979 ms to 25.354 ms) | 28.119 ms | 30.190 ms | 415526 | 20067828 B |
| lower_cvar_correctly_rounded, 1 distribution | 1 | 14.844 µs (14.727 µs to 15.014 µs) | 19.387 µs | 21.057 µs | 17 | 744 B |
| lexicographic, 100000 keys | 1 | 5.047 ms (4.965 ms to 5.147 ms) | 6.869 ms | 7.448 ms | 5 | 4000000 B |
| lexicographic_tol, tol 0.01, 100000 keys | 1 | 9.042 ms (8.986 ms to 9.110 ms) | 11.205 ms | 12.665 ms | 5 | 4000000 B |
