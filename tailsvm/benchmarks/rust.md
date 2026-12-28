| workload | threads | median (95% interval) | p95 | p99 | allocations | bytes allocated |
| --- | --- | --- | --- | --- | --- | --- |
| lower_cvar, 1 distribution | 1 | 17.238 ns (17.171 ns to 17.423 ns) | 20.789 ns | 23.473 ns | 0 | 0 B |
| cvar_rounding_bound, 5 levels | 1 | 136.315 ns (135.991 ns to 136.616 ns) | 143.941 ns | 176.209 ns | 0 | 0 B |
| lower_cvar_batch, 1000 distributions | 1 | 14.490 µs (14.448 µs to 14.530 µs) | 15.294 µs | 15.770 µs | 0 | 0 B |
| lower_cvar_batch_par, 1000 distributions | 1 | 28.196 µs (28.087 µs to 28.347 µs) | 29.843 µs | 30.345 µs | 0 | 0 B |
| lower_cvar_batch_par, 1000 distributions | 2 | 36.483 µs (36.140 µs to 36.768 µs) | 45.617 µs | 46.811 µs | 0 | 0 B |
| lower_cvar_batch_par, 1000 distributions | 4 | 43.244 µs (43.130 µs to 43.432 µs) | 45.012 µs | 46.395 µs | 0 | 0 B |
| lower_cvar_batch, 100000 distributions | 1 | 1.603 ms (1.594 ms to 1.610 ms) | 1.678 ms | 1.694 ms | 0 | 0 B |
| lower_cvar_batch_par, 100000 distributions | 1 | 1.535 ms (1.528 ms to 1.545 ms) | 1.656 ms | 2.290 ms | 0 | 0 B |
| lower_cvar_batch_par, 100000 distributions | 2 | 872.506 µs (866.527 µs to 875.838 µs) | 919.422 µs | 950.536 µs | 0 | 0 B |
| lower_cvar_batch_par, 100000 distributions | 4 | 538.422 µs (529.041 µs to 548.321 µs) | 607.004 µs | 648.018 µs | 0 | 0 B |
| lower_cvar_batch, 1000000 distributions | 1 | 21.997 ms (21.890 ms to 22.051 ms) | 22.890 ms | 24.536 ms | 0 | 0 B |
| lower_cvar_batch_par, 1000000 distributions | 1 | 17.948 ms (16.971 ms to 18.936 ms) | 21.918 ms | 22.376 ms | 0 | 0 B |
| lower_cvar_batch_par, 1000000 distributions | 2 | 7.921 ms (7.887 ms to 7.944 ms) | 8.409 ms | 8.852 ms | 0 | 0 B |
| lower_cvar_batch_par, 1000000 distributions | 4 | 4.015 ms (3.998 ms to 4.040 ms) | 4.193 ms | 4.328 ms | 0 | 0 B |
| conformal threshold, 10000 users, 50000 candidates | 1 | 634.361 µs (632.815 µs to 636.391 µs) | 655.685 µs | 673.947 µs | 29 | 1224776 B |
| cvar_scores, 100000 items | 1 | 7.920 ms (7.911 ms to 7.931 ms) | 8.057 ms | 8.153 ms | 37 | 8194240 B |
