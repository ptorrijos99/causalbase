# Benchmarks

Measured on one laptop, with 5000 rows per network sampled from networks of the [Bayesian Network Repository](https://www.bnlearn.com/bnrepository/). Structures and scores are exact; timings are not, so read them as orders of magnitude.

## Every estimator on the bundled networks

The five networks in `causalbase.datasets`, each with its bundled sample, with the default settings except where noted: `OrderSearch` and `FLOP` with `max_iter=20, random_state=0` and no time limit, tabu search with `tabu_length=100, max_tabu_moves=100`, and `ExactSearch` only up to `child`. All share the BDeu score with the default prior, so `score_` compares them directly:

| Network | Variables | GES | XGES | Hill climbing | Tabu | OrderSearch | FLOP | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cancer | 5 | -10406.1 | -10406.1 | -10406.1 | -10406.1 | -10406.1 | -10406.1 | -10406.1 |
| asia | 8 | -11292.4 | -11292.4 | -11292.4 | -11292.4 | -11292.4 | -11292.4 | -11292.4 |
| child | 20 | -62114.4 | -62114.4 | -62428.0 | -62217.5 | -62114.4 | -62114.4 | -62114.4 |
| insurance | 27 | -67131.2 | -67098.0 | -67277.4 | -67277.4 | -67067.3 | -67067.3 | |
| alarm | 37 | -53644.3 | -53504.7 | -53993.6 | -53704.0 | -53504.7 | -53504.7 | |

The SHD between the learned and the true CPDAG, which does not depend on the member of the class a search returns:

| Network | GES | XGES | Hill climbing | Tabu | OrderSearch | FLOP | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| cancer | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| asia | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| child | 0 | 0 | 15 | 4 | 0 | 0 | 0 |
| insurance | 25 | 15 | 28 | 28 | 13 | 13 | |
| alarm | 11 | 4 | 36 | 15 | 4 | 4 | |

And the seconds each took, after a warm-up fit so that compilation is not counted:

| Network | GES | XGES | Hill climbing | Tabu | OrderSearch | FLOP | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| cancer | 0.00 | 0.01 | 0.00 | 0.01 | 0.03 | 0.01 | 0.02 |
| asia | 0.01 | 0.03 | 0.00 | 0.01 | 0.11 | 0.03 | 0.22 |
| child | 0.04 | 0.30 | 0.01 | 0.03 | 0.59 | 0.25 | 472 |
| insurance | 0.06 | 1.14 | 0.02 | 0.04 | 1.80 | 1.34 | |
| alarm | 0.06 | 0.46 | 0.03 | 0.09 | 3.73 | 2.83 | |

On the three smallest networks GES already reaches the optimum that `ExactSearch` proves. On `insurance` and `alarm` the searches over orders find networks of higher score than GES, closer to the true ones, in a few seconds; XGES matches them on `alarm` in a fraction of that time. Hill climbing over DAGs is the fastest and stops lowest, and tabu search recovers part of the difference on `child` and `alarm`.

## GES on larger networks

GES with the default settings on one sample of each network, with the SHD and SMHD between the learned and the true DAG:

| Network | Variables | Seconds | Edges | True edges | SHD | SMHD |
|---|---:|---:|---:|---:|---:|---:|
| cancer | 5 | 0.01 | 3 | 4 | 1 | 2 |
| asia | 8 | 0.02 | 7 | 8 | 2 | 1 |
| child | 20 | 0.08 | 25 | 25 | 2 | 0 |
| insurance | 27 | 0.10 | 44 | 52 | 17 | 19 |
| water | 32 | 0.07 | 31 | 66 | 50 | 88 |
| mildew | 35 | 0.09 | 33 | 46 | 22 | 40 |
| alarm | 37 | 0.10 | 47 | 46 | 10 | 11 |
| hailfinder | 56 | 0.15 | 62 | 66 | 58 | 72 |
| hepar2 | 70 | 0.12 | 71 | 123 | 64 | 73 |
| win95pts | 76 | 0.16 | 109 | 112 | 38 | 50 |
| pathfinder | 109 | 0.34 | 157 | 195 | 203 | 245 |
| andes | 223 | 0.38 | 286 | 338 | 60 | 147 |
| diabetes | 413 | 2.48 | 583 | 602 | 309 | 251 |
| pigs | 441 | 0.88 | 592 | 592 | 0 | 0 |
| link | 724 | 1.89 | 855 | 1125 | 679 | 987 |
| munin | 1041 | 4.06 | 994 | 1397 | 1234 | 1603 |

Runtime follows how dense and interconnected a network is more than its size: `pigs` has more variables than `diabetes` and finishes faster. For comparison, causal-learn's GES on the same data takes 53 s on `alarm` and does not finish `andes` in half an hour.

## GES, XGES-0 and XGES

The same data, the mean over three samples of each network (one for `munin` and `link`), with the SHD between the learned and the true DAG:

| Network | Variables | GES SHD | XGES-0 SHD | XGES SHD | GES (s) | XGES-0 (s) | XGES (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| child | 20 | 2.0 | 2.0 | 2.0 | 0.02 | 0.03 | 0.18 |
| insurance | 27 | 21.7 | 21.7 | 12.0 | 0.03 | 0.04 | 0.60 |
| water | 32 | 45.0 | 45.0 | 41.3 | 0.02 | 0.03 | 0.22 |
| mildew | 35 | 22.0 | 22.0 | 22.0 | 0.03 | 0.04 | 0.10 |
| alarm | 37 | 10.0 | 4.0 | 4.0 | 0.03 | 0.04 | 0.18 |
| hailfinder | 56 | 55.3 | 55.3 | 58.3 | 0.05 | 0.06 | 0.33 |
| hepar2 | 70 | 62.7 | 62.7 | 61.3 | 0.04 | 0.05 | 0.42 |
| win95pts | 76 | 37.7 | 26.7 | 19.3 | 0.06 | 0.08 | 0.77 |
| pathfinder | 109 | 202.0 | 202.7 | 245.0 | 0.12 | 0.15 | 4.74 |
| andes | 223 | 59.7 | 59.7 | 61.0 | 0.14 | 0.16 | 4.31 |
| link | 724 | 679 | 689 | | 0.67 | 1.10 | |
| munin | 1041 | 1234 | 1219 | | 1.60 | 1.91 | |

XGES-0 moves clearly closer to the truth on `alarm` and `win95pts`, and stays within a few edges of GES elsewhere, for up to two thirds more time. XGES gains most on `insurance` and `win95pts`; on `pathfinder` it reaches a higher score with a structure further from the true one, whose near-deterministic tables the BDeu score rewards with extra parents.

On linear Gaussian data from random graphs (the setting of Nazaret and Blei: Erdős–Rényi DAGs with `rho` edges per variable on average, weights L1-normalised per child, BIC with a penalty of 2, 10,000 rows, five graphs per row), GES adds far more edges than the true graph has and does not remove them, and XGES recovers the true equivalence class almost exactly up to three edges per variable. The SHD here is between CPDAGs:

| Variables | rho | True edges | GES SHD | XGES-0 SHD | XGES SHD | GES (s) | XGES-0 (s) | XGES (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 2 | 46 | 17.0 | 7.8 | 1.6 | 0.02 | 0.03 | 0.36 |
| 25 | 3 | 73 | 43.8 | 34.6 | 1.8 | 0.02 | 0.04 | 1.16 |
| 25 | 4 | 99 | 61.2 | 43.6 | 18.2 | 0.03 | 0.06 | 1.40 |
| 50 | 2 | 96 | 34.8 | 13.0 | 2.4 | 0.04 | 0.05 | 1.28 |
| 50 | 3 | 148 | 57.6 | 41.0 | 2.2 | 0.05 | 0.10 | 3.30 |
| 50 | 4 | 205 | 80.2 | 39.8 | 13.6 | 0.06 | 0.12 | 5.06 |

## PC and CD-NOD against causal-learn

`PC` and `CDNOD` against causal-learn 0.1.4.4's `pc` and `cdnod` with their defaults, at `alpha=0.05`, after a warm-up run so that compilation is not counted, and the best of three runs on the networks under 100 variables. The chi-square test runs on the sample of each network; Fisher's z on 5000 rows of a linear Gaussian model on the same graph; CD-NOD, with Fisher's z, on 6000 rows from three domains in which about a third of the variables change the mean of their noise. causalbase runs on one thread (`n_jobs=1`) and on every thread (`n_jobs=-1`); causal-learn has one, and its runs were stopped at 900 s. Seconds, with the number of tests causalbase ran and the speedup on one thread:

PC with the chi-square test:

| Network | Variables | Tests | causal-learn | causalbase, 1 thread | causalbase, every thread | Speedup | Same graph |
|---|---:|---:|---:|---:|---:|---:|---|
| alarm | 37 | 7,642 | 3.01 | 0.115 | 0.029 | 26x | Yes |
| hailfinder | 56 | 14,004 | 5.63 | 0.157 | 0.036 | 36x | Yes |
| hepar2 | 70 | 32,921 | 14.3 | 0.755 | 0.133 | 19x | Yes |
| win95pts | 76 | 28,166 | 12.8 | 0.575 | 0.076 | 22x | Yes |
| andes | 223 | 193,635 | 210 | 3.49 | 0.652 | 60x | Yes |
| link | 724 | 9,187,042 | | 519 | 50.5 | | |
| munin | 1041 | 120,342,401 | | | 158 | | |

PC with Fisher's z:

| Network | Variables | Tests | causal-learn | causalbase, 1 thread | causalbase, every thread | Speedup | Same graph |
|---|---:|---:|---:|---:|---:|---:|---|
| alarm | 37 | 11,543 | 1.80 | 0.011 | 0.012 | 160x | Yes |
| hailfinder | 56 | 1,149,046 | 177 | 0.460 | 0.067 | 385x | Yes |
| hepar2 | 70 | 197,814 | 34.0 | 0.086 | 0.047 | 394x | Yes |
| win95pts | 76 | 40,152 | 9.03 | 0.032 | 0.033 | 283x | Yes |
| andes | 223 | 1,921,235 | > 900 | 0.999 | 0.598 | > 900x | |
| link | 724 | 29,051,252 | | 9.76 | 3.33 | | |

CD-NOD with Fisher's z:

| Network | Variables | Tests | causal-learn | causalbase, 1 thread | causalbase, every thread | Speedup | Same graph |
|---|---:|---:|---:|---:|---:|---:|---|
| alarm | 37 | 19,039 | 3.05 | 0.016 | 0.015 | 188x | Yes |
| hailfinder | 56 | 318,250 | 49.1 | 0.132 | 0.043 | 373x | All but one edge |
| hepar2 | 70 | 226,924 | 38.1 | 0.091 | 0.045 | 417x | Yes |
| win95pts | 76 | 179,946 | 32.3 | 0.091 | 0.050 | 355x | All but one edge |
| andes | 223 | 3,456,682 | > 900 | 1.27 | 0.659 | > 700x | |
| link | 724 | 2,199,638,674 | | | 183 | | |

Both libraries run the same tests and return the same graph wherever causal-learn's is acyclic. The two exceptions are CD-NOD on `hailfinder` and `win95pts`, where a collider closes a directed cycle in causal-learn's graph and causalbase, which does not orient it, points that one edge the other way. The gap is narrower with the discrete tests because a test reads every row in either library, and what causalbase saves is the Python around each test and the counting it carries over from one conditioning set to the next. Fisher's z works from the correlation matrix, so a test costs microseconds and nearly all of causal-learn's time goes to the Python around it. Threads pay off when a level has many pairs with many sets to test, as on the larger networks, and do little on `alarm`, which takes milliseconds either way.

The cost of PC is the number of tests, and that follows the number of subsets of the neighbours of the densest variables more than the number of variables. On `munin` the chi-square search ends at level 5. Fisher's z on its linear Gaussian data, though, keeps a variable with 35 neighbours: level 8 alone runs 511 million tests in 50 s on every thread, each level costing about two and a half times the one before, so that run was stopped. The chi-square search on `pathfinder` and `pigs` grows in the same way (23 million tests at level 4 and 27 million at level 5). `max_cond_size` bounds the levels, and the cost with them, at the price of the separations that need larger sets.

## Against earlier versions

GES and its scores were written inside fedcausal and went through three unreleased versions there before they moved here. The first was plain Python and the second compiled its counting, path checks and CPDAG completion. The same data and the same structure prior through both, on the same machine:

| Network | Variables | Python (s) | Compiled (s) | Speedup |
|---|---:|---:|---:|---:|
| alarm | 37 | 0.89 | 0.05 | 18x |
| hailfinder | 56 | 2.26 | 0.10 | 23x |
| win95pts | 76 | 3.59 | 0.15 | 24x |
| pathfinder | 109 | 7.14 | 0.33 | 22x |
| andes | 223 | 24.8 | 0.72 | 34x |
| pigs | 441 | 113.5 | 2.71 | 42x |

Both versions learn structures with the same number of edges and the same BDeu score on every network in the table. The prior was the first version's default, one parent expected per `n_rows - 1` candidates, which the second expresses as `expected_parents=(n_vars - 1) / (n_rows - 1)`.

The third version, whose GES is the one in causalbase, counts families without sorting rows and completes the CPDAG over neighbour lists. With the same prior, measured back to back against the second:

| Network | Variables | Second (s) | causalbase (s) | Speedup |
|---|---:|---:|---:|---:|
| pathfinder | 109 | 0.62 | 0.42 | 1.5x |
| diabetes | 413 | 7.9 | 2.8 | 2.8x |
| link | 724 | 17.3 | 1.6 | 11x |
| munin | 1041 | 41.3 | 4.1 | 10x |

Both learn the same CPDAG on all four. With the default prior a few networks (`win95pts` and `munin` in the first table) end at a different structure of the same score, up to rounding, because ties between equally good operators break differently now that the score sums its terms in another order.
