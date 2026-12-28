| kind | workload | median (95% interval) | p95 | p99 | peak memory |
| --- | --- | --- | --- | --- | --- |
| kernel | lower_cvar, 1 distribution | 28.3 µs (28.3 µs to 28.4 µs) | 29.7 µs | 30.5 µs | 0.00 MB |
| kernel | lower_cvar, 1,000 distributions | 133 µs (133 µs to 134 µs) | 138 µs | 144 µs | 0.18 MB |
| kernel | lower_cvar, 100,000 distributions | 13.4 ms (13.3 ms to 13.4 ms) | 14 ms | 14.6 ms | 17.60 MB |
| kernel | lower_cvar, 1,000,000 distributions | 169 ms (168 ms to 170 ms) | 176 ms | 176 ms | 176.00 MB |
| kernel | conformal fit, 10,000 users, 50,000 candidates | 2.06 ms (2.05 ms to 2.09 ms) | 2.12 ms | 2.12 ms | 0.90 MB |
| kernel | rank by CVaR then mean, 100,000 items | 40.5 ms (40.4 ms to 40.8 ms) | 49.4 ms | 50.4 ms | 17.60 MB |
| end to end | ThresholdSVM fit, 2,000 x 20, 5 folds | 50.3 ms (50.1 ms to 50.4 ms) | 50.7 ms | 50.7 ms | 0.82 MB |
| end to end | OrdinalSVM fit, 2,000 x 20, 5 folds | 18.8 ms (18.8 ms to 18.9 ms) | 19.7 ms | 20.5 ms | 0.70 MB |
| end to end | ThresholdSVM predict_cvar, 2,000 rows | 833 µs (830 µs to 835 µs) | 877 µs | 905 µs | 0.39 MB |
| end to end | CVaRSVM fit, 500 x 20 | 9.61 ms (9.59 ms to 9.66 ms) | 9.74 ms | 9.77 ms | 0.75 MB |
| end to end | CVaRSVM certify, 100 x 20, exact rationals | 14 ms (13.9 ms to 14.1 ms) | 16.3 ms | 39.6 ms | 0.33 MB |
