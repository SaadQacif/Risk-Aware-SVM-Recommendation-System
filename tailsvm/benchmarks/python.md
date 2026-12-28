| kind | workload | median (95% interval) | p95 | p99 | peak memory |
| --- | --- | --- | --- | --- | --- |
| kernel | lower_cvar, 1 distribution | 33.8 µs (33.4 µs to 34.1 µs) | 39.4 µs | 46.7 µs | 0.00 MB |
| kernel | lower_cvar, 1,000 distributions | 207 µs (205 µs to 208 µs) | 221 µs | 262 µs | 0.18 MB |
| kernel | lower_cvar, 100,000 distributions | 21.2 ms (21.2 ms to 21.3 ms) | 21.8 ms | 22.7 ms | 17.60 MB |
| kernel | lower_cvar, 1,000,000 distributions | 194 ms (187 ms to 206 ms) | 330 ms | 344 ms | 176.00 MB |
| kernel | conformal fit, 10,000 users, 50,000 candidates | 1.42 ms (1.38 ms to 1.45 ms) | 1.5 ms | 1.53 ms | 0.90 MB |
| kernel | rank by CVaR then mean, 100,000 items | 40.8 ms (40.2 ms to 41.6 ms) | 42.6 ms | 43.3 ms | 17.60 MB |
| kernel | exact CVaR rank, 2,000 rows of 50 distinct distributions | 6.99 ms (6.93 ms to 7.05 ms) | 11.7 ms | 14.8 ms | 0.49 MB |
| kernel | exact CVaR rank, 20,000 rows of 50 distinct distributions | 58.6 ms (57.9 ms to 59.6 ms) | 93.7 ms | 165 ms | 4.80 MB |
| kernel | exact CVaR rank, 200,000 rows of 50 distinct distributions | 658 ms (615 ms to 758 ms) | 989 ms | 992 ms | 47.88 MB |
| kernel | exact CVaR rank, 1,000 distinct rows with equal CVaRs above the lowest level | 7.15 ms (7.12 ms to 7.19 ms) | 18.9 ms | 19.2 ms | 0.58 MB |
| kernel | exact CVaR rank, 10,000 distinct rows with equal CVaRs above the lowest level | 76.1 ms (75.9 ms to 76.4 ms) | 119 ms | 122 ms | 6.48 MB |
| kernel | exact CVaR rank, 100,000 distinct rows with equal CVaRs above the lowest level | 981 ms (953 ms to 1.05 s) | 1.32 s | 1.33 s | 69.10 MB |
| kernel | exact CVaR rank, 10,000 rows whose CVaRs differ in the last bits | 92.4 ms (91 ms to 93.8 ms) | 123 ms | 133 ms | 6.48 MB |
| kernel | lower_cvar, 10,000 distributions over 5 levels | 1.22 ms (1.21 ms to 1.22 ms) | 1.5 ms | 1.63 ms | 1.76 MB |
| kernel | exact CVaR rank, 10,000 rows over 5 levels | 3.06 ms (3.04 ms to 3.1 ms) | 3.26 ms | 3.4 ms | 1.76 MB |
| kernel | lower_cvar, 10,000 distributions over 50 levels | 9.31 ms (9.27 ms to 9.35 ms) | 9.66 ms | 10.4 ms | 19.76 MB |
| kernel | exact CVaR rank, 10,000 rows over 50 levels | 10.4 ms (10.4 ms to 10.4 ms) | 12.9 ms | 13 ms | 19.76 MB |
| kernel | lower_cvar, 10,000 distributions over 500 levels | 132 ms (130 ms to 133 ms) | 166 ms | 180 ms | 199.76 MB |
| kernel | exact CVaR rank, 10,000 rows over 500 levels | 132 ms (131 ms to 133 ms) | 149 ms | 165 ms | 199.76 MB |
| kernel | exact CVaR rank, 10,000 rows on levels from -2.5e299 to 2.5e299 | 3.15 ms (3.13 ms to 3.16 ms) | 3.61 ms | 3.98 ms | 1.76 MB |
| kernel | correctly rounded CVaR, 1 distribution | 83.4 µs (81.5 µs to 84.5 µs) | 93.3 µs | 96.3 µs | 0.00 MB |
| kernel | correctly rounded CVaR, 1,000 distributions | 5.78 ms (5.77 ms to 5.83 ms) | 6.73 ms | 6.76 ms | 0.18 MB |
| kernel | lexicographic rank, 100,000 keys | 21.6 ms (21 ms to 23.1 ms) | 52.9 ms | 53 ms | 6.50 MB |
| kernel | lexicographic rank on a grid of 0.01, 100,000 keys | 19.7 ms (19.4 ms to 20 ms) | 20.6 ms | 20.7 ms | 6.50 MB |
| kernel | conformal fit, 1,000 users, 5,000 candidates | 194 µs (193 µs to 198 µs) | 216 µs | 232 µs | 0.09 MB |
| kernel | conformal fit, 100,000 users, 500,000 candidates | 22.4 ms (22 ms to 23 ms) | 24.1 ms | 24.8 ms | 9.00 MB |
| kernel | conformal fit, 1,000,000 users, 5,000,000 candidates | 309 ms (297 ms to 320 ms) | 326 ms | 329 ms | 90.00 MB |
| end to end | ThresholdSVM fit, 2,000 x 20, 5 folds | 65 ms (64.3 ms to 67 ms) | 71.9 ms | 74.5 ms | 0.82 MB |
| end to end | OrdinalSVM fit, 2,000 x 20, 5 folds | 24.1 ms (23.9 ms to 24.8 ms) | 26.6 ms | 26.8 ms | 0.70 MB |
| end to end | ThresholdSVM predict_cvar, 2,000 rows | 1.06 ms (1.05 ms to 1.06 ms) | 1.12 ms | 1.23 ms | 0.39 MB |
| end to end | CVaRSVM fit, 500 x 20 | 12.5 ms (12.4 ms to 13.6 ms) | 17.3 ms | 18.4 ms | 0.75 MB |
| end to end | CVaRSVM certify, 50 x 20, exact rationals | 8.75 ms (8.69 ms to 8.85 ms) | 9.12 ms | 9.81 ms | 0.16 MB |
| end to end | CVaRSVM certify, 100 x 20, exact rationals | 17.6 ms (17.2 ms to 18.8 ms) | 19.8 ms | 21.2 ms | 0.33 MB |
| end to end | CVaRSVM certify, 200 x 20, exact rationals | 24.9 ms (24.4 ms to 26.8 ms) | 31.3 ms | 31.3 ms | 0.65 MB |
share of rows whose exact key the CVaR ranker computes: {'2000 tied rows': 1.0, '20000 tied rows': 1.0, '100000 random rows': 0.0, '10000 distinct rows with equal CVaRs': 1.0, '10000 rows whose CVaRs differ in the last bits': 1.0, '10000 rows over 5 levels': 0.0, '10000 rows over 50 levels': 0.0, '10000 rows over 500 levels': 0.0, '10000 rows on extreme levels': 0.0}
