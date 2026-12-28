| kind | workload | median (95% interval) | p95 | p99 | peak memory |
| --- | --- | --- | --- | --- | --- |
| kernel | lower_cvar, 1 distribution | 34.9 µs (34.4 µs to 35.3 µs) | 50.2 µs | 54.1 µs | 0.00 MB |
| kernel | lower_cvar, 1,000 distributions | 170 µs (168 µs to 174 µs) | 236 µs | 337 µs | 0.18 MB |
| kernel | lower_cvar, 100,000 distributions | 19.7 ms (19.6 ms to 19.8 ms) | 25.9 ms | 27.4 ms | 17.60 MB |
| kernel | lower_cvar, 1,000,000 distributions | 225 ms (222 ms to 251 ms) | 278 ms | 287 ms | 176.00 MB |
| kernel | conformal fit, 10,000 users, 50,000 candidates | 1.77 ms (1.74 ms to 1.83 ms) | 2.4 ms | 2.47 ms | 0.90 MB |
| kernel | rank by CVaR then mean, 100,000 items | 46 ms (45.1 ms to 46.4 ms) | 50.1 ms | 51.4 ms | 17.60 MB |
| kernel | exact CVaR rank, 2,000 rows of 50 distinct distributions | 7.1 ms (7.07 ms to 7.12 ms) | 7.84 ms | 9.85 ms | 0.49 MB |
| kernel | exact CVaR rank, 20,000 rows of 50 distinct distributions | 58 ms (57.7 ms to 58.4 ms) | 104 ms | 107 ms | 4.80 MB |
| kernel | exact CVaR rank, 200,000 rows of 50 distinct distributions | 700 ms (686 ms to 743 ms) | 878 ms | 881 ms | 47.88 MB |
| kernel | correctly rounded CVaR, 1 distribution | 58.7 µs (58.5 µs to 59.6 µs) | 64.3 µs | 71.4 µs | 0.00 MB |
| kernel | correctly rounded CVaR, 1,000 distributions | 6.41 ms (6.34 ms to 6.48 ms) | 6.62 ms | 6.62 ms | 0.18 MB |
| kernel | lexicographic rank, 100,000 keys | 21.5 ms (21.2 ms to 21.9 ms) | 24 ms | 24.3 ms | 6.50 MB |
| kernel | lexicographic rank on a grid of 0.01, 100,000 keys | 20.4 ms (19.8 ms to 25.1 ms) | 25.9 ms | 25.9 ms | 6.50 MB |
| kernel | conformal fit, 1,000 users, 5,000 candidates | 193 µs (190 µs to 198 µs) | 221 µs | 287 µs | 0.09 MB |
| kernel | conformal fit, 100,000 users, 500,000 candidates | 24.1 ms (22.8 ms to 25.5 ms) | 29.1 ms | 31.7 ms | 9.00 MB |
| kernel | conformal fit, 1,000,000 users, 5,000,000 candidates | 478 ms (472 ms to 485 ms) | 495 ms | 499 ms | 90.00 MB |
| end to end | ThresholdSVM fit, 2,000 x 20, 5 folds | 222 ms (172 ms to 294 ms) | 358 ms | 369 ms | 0.82 MB |
| end to end | OrdinalSVM fit, 2,000 x 20, 5 folds | 432 ms (348 ms to 496 ms) | 649 ms | 664 ms | 0.70 MB |
| end to end | ThresholdSVM predict_cvar, 2,000 rows | 1.1 ms (1.09 ms to 1.1 ms) | 1.27 ms | 1.54 ms | 0.39 MB |
| end to end | CVaRSVM fit, 500 x 20 | 12.9 ms (12.8 ms to 13 ms) | 14 ms | 14.1 ms | 0.75 MB |
| end to end | CVaRSVM certify, 50 x 20, exact rationals | 8.87 ms (8.78 ms to 9.22 ms) | 10.1 ms | 10.2 ms | 0.16 MB |
| end to end | CVaRSVM certify, 100 x 20, exact rationals | 17.2 ms (17 ms to 17.3 ms) | 17.5 ms | 17.7 ms | 0.33 MB |
| end to end | CVaRSVM certify, 200 x 20, exact rationals | 31.2 ms (31 ms to 32 ms) | 33.6 ms | 37.4 ms | 0.65 MB |
share of rows whose exact key the CVaR ranker computes: {'2000 tied rows': 1.0, '20000 tied rows': 1.0, '100000 random rows': 0.0}
