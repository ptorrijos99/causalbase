# Benchmarks

The networks are those of the [Bayesian Network Repository](https://www.bnlearn.com/bnrepository/), with 5000 rows sampled from each. The score-based searches ran on one thread of an Intel Xeon E5-2650 at 2 GHz, a server processor of 2012, so a recent laptop should be faster; PC, CD-NOD and the versions before 0.3.0 were timed on a laptop. Structures and scores are exact, and timings vary from run to run.

## Every estimator on the bundled networks

The five networks in `causalbase.datasets`, each with its bundled sample, with the default settings except where noted: `OrderSearch` and `FLOP` with `max_iter=20, random_state=0` and no time limit, tabu search with `tabu_length=100, max_tabu_moves=100`, and `ExactSearch` only up to `child`. All share the BDeu score with the default prior, so `score_` compares them directly:

| Network | Variables | GES | XGES | Hill climbing | Tabu | OrderSearch | FLOP | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cancer | 5 | -10406.1 | -10406.1 | -10406.1 | -10406.1 | -10406.1 | -10406.1 | -10406.1 |
| asia | 8 | -11292.4 | -11292.4 | -11292.4 | -11292.4 | -11292.4 | -11292.4 | -11292.4 |
| child | 20 | -62114.4 | -62114.4 | -62244.6 | -62114.4 | -62114.4 | -62114.4 | -62114.4 |
| insurance | 27 | -67131.2 | -67098.0 | -67720.9 | -67180.6 | -67067.3 | -67067.3 |  |
| alarm | 37 | -53644.3 | -53504.7 | -53762.4 | -53699.8 | -53504.7 | -53504.7 |  |

The SHD between the learned and the true CPDAG, which does not depend on the member of the class a search returns:

| Network | GES | XGES | Hill climbing | Tabu | OrderSearch | FLOP | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| cancer | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| asia | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| child | 0 | 0 | 5 | 0 | 0 | 0 | 0 |
| insurance | 25 | 15 | 35 | 21 | 13 | 13 |  |
| alarm | 11 | 4 | 17 | 13 | 4 | 4 |  |

And the seconds each took, after a warm-up fit so that compilation is not counted:

| Network | GES | XGES | Hill climbing | Tabu | OrderSearch | FLOP | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| cancer | 0.01 | 0.01 | 0.00 | 0.03 | 0.02 | 0.01 | 0.02 |
| asia | 0.01 | 0.02 | 0.00 | 0.03 | 0.06 | 0.06 | 0.26 |
| child | 0.03 | 0.09 | 0.01 | 0.06 | 0.29 | 0.47 | 817 |
| insurance | 0.04 | 0.25 | 0.03 | 0.13 | 0.97 | 1.67 |  |
| alarm | 0.05 | 0.13 | 0.03 | 0.08 | 1.30 | 2.84 |  |

On the three smallest networks GES already reaches the optimum that `ExactSearch` proves. On `insurance` and `alarm` the searches over orders find networks of higher score than GES, closer to the true ones, in one to three seconds; XGES matches them on `alarm` in a tenth of that time. Hill climbing over DAGs is the fastest and stops lowest, and tabu search recovers the difference on `child` and part of it on `insurance` and `alarm`.

## GES on larger networks

GES with the default settings on one sample of each network, with the SHD and SMHD between the learned and the true DAG:

| Network | Variables | Seconds | Edges | True edges | SHD | SMHD |
|---|---:|---:|---:|---:|---:|---:|
| cancer | 5 | 0.01 | 3 | 4 | 1 | 2 |
| asia | 8 | 0.01 | 7 | 8 | 2 | 1 |
| child | 20 | 0.03 | 25 | 25 | 2 | 0 |
| insurance | 27 | 0.04 | 44 | 52 | 17 | 19 |
| water | 32 | 0.04 | 36 | 66 | 55 | 85 |
| mildew | 35 | 0.08 | 33 | 46 | 22 | 40 |
| alarm | 37 | 0.05 | 47 | 46 | 10 | 11 |
| hailfinder | 56 | 0.09 | 62 | 66 | 58 | 72 |
| hepar2 | 70 | 0.06 | 71 | 123 | 64 | 73 |
| win95pts | 76 | 0.09 | 109 | 112 | 38 | 50 |
| pathfinder | 109 | 0.27 | 155 | 195 | 201 | 236 |
| andes | 223 | 0.31 | 286 | 338 | 60 | 147 |
| diabetes | 413 | 9.43 | 583 | 602 | 309 | 249 |
| pigs | 441 | 1.54 | 592 | 592 | 0 | 0 |
| link | 724 | 3.60 | 855 | 1125 | 679 | 987 |
| munin | 1041 | 9.74 | 984 | 1397 | 1222 | 1574 |

Runtime follows how dense a network is and how many values its variables take more than its size: `pigs` has more variables than `diabetes`, whose variables have up to 21 values, and finishes six times faster.

## GES, XGES-0 and XGES

The same data, the mean over three samples of each network (one from `diabetes` on), with the SHD between the learned and the true DAG:

| Network | Variables | GES SHD | XGES-0 SHD | XGES SHD | GES (s) | XGES-0 (s) | XGES (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| child | 20 | 2.0 | 2.0 | 2.0 | 0.03 | 0.03 | 0.09 |
| insurance | 27 | 21.7 | 21.7 | 12.0 | 0.04 | 0.05 | 0.28 |
| water | 32 | 50.7 | 50.7 | 47.0 | 0.03 | 0.04 | 0.12 |
| mildew | 35 | 22.7 | 22.7 | 22.7 | 0.08 | 0.08 | 0.15 |
| alarm | 37 | 10.0 | 4.0 | 4.0 | 0.05 | 0.05 | 0.14 |
| hailfinder | 56 | 55.3 | 55.3 | 58.3 | 0.09 | 0.10 | 0.29 |
| hepar2 | 70 | 62.7 | 62.7 | 61.3 | 0.06 | 0.07 | 0.26 |
| win95pts | 76 | 37.7 | 26.7 | 19.3 | 0.09 | 0.11 | 0.54 |
| pathfinder | 109 | 201.0 | 201.7 | 244.3 | 0.28 | 0.31 | 3.64 |
| andes | 223 | 59.7 | 59.7 | 61.0 | 0.31 | 0.34 | 2.02 |
| diabetes | 413 | 309 | 309 | 275 | 9.43 | 9.39 | 26.3 |
| pigs | 441 | 0 | 0 | 0 | 1.54 | 1.65 | 7.20 |
| link | 724 | 679 | 692 | 486 | 3.60 | 3.75 | 41.2 |
| munin | 1041 | 1222 | 1207 | 1042 | 9.74 | 9.83 | 54.9 |

XGES-0 moves clearly closer to the truth on `alarm` and `win95pts`, and stays within a few edges of GES on most of the others, for at most a third more time. XGES takes from 2 to 13 times as long as GES. It gains most on `insurance`, `win95pts`, `diabetes`, `link` and `munin`. On `pathfinder` it reaches a higher score with a structure further from the true one, whose near-deterministic tables the BDeu score rewards with extra parents.

On linear Gaussian data from random graphs (the setting of Nazaret and Blei: Erdős–Rényi DAGs with `rho` edges per variable on average, weights L1-normalised per child, BIC with a penalty of 2, 10,000 rows, five graphs per row), GES adds far more edges than the true graph has and does not remove them. XGES, FLOP and `OrderSearch` recover the true class with 50 variables but for a few edges; on the densest graphs of 25 variables FLOP and `OrderSearch`, here with `max_iter=20`, get closer than XGES. The SHD is between CPDAGs:

| Variables | rho | True edges | GES SHD | XGES-0 SHD | XGES SHD | FLOP SHD | OrderSearch SHD | GES (s) | XGES-0 (s) | XGES (s) | FLOP (s) | OrderSearch (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 2 | 47 | 12.0 | 8.2 | 0.0 | 0.0 | 0.6 | 0.01 | 0.01 | 0.08 | 0.10 | 0.28 |
| 25 | 3 | 77 | 38.6 | 24.6 | 14.6 | 5.4 | 5.4 | 0.01 | 0.01 | 0.22 | 0.15 | 0.53 |
| 25 | 4 | 98 | 53.0 | 50.6 | 21.8 | 5.2 | 5.2 | 0.01 | 0.01 | 0.44 | 0.20 | 0.97 |
| 50 | 2 | 99 | 27.4 | 10.8 | 1.2 | 1.2 | 1.2 | 0.02 | 0.02 | 0.25 | 0.24 | 0.74 |
| 50 | 3 | 149 | 73.0 | 30.8 | 1.8 | 1.8 | 1.8 | 0.02 | 0.02 | 0.56 | 0.36 | 1.23 |
| 50 | 4 | 207 | 89.2 | 43.8 | 4.8 | 4.0 | 4.2 | 0.02 | 0.03 | 1.44 | 0.51 | 2.31 |

## Against other libraries

One sample of 5000 rows of each data set through every library, on one thread of the same processor model, compilation left out. Each cell has the seconds and, in parentheses, the SHD between the learned and the true CPDAG; an empty cell was not run, or was stopped before it ended. causalbase adds its default structure prior, which favours sparse graphs, in both tables. On discrete data all use BDeu with an equivalent sample size of 1:

| Library | alarm | win95pts | andes | pigs |
|---|---:|---:|---:|---:|
| causalbase, GES | 0.07 (4) | 0.14 (37) | 0.44 (51) | 1.82 (0) |
| causalbase, XGES | 0.16 (2) | 0.65 (12) | 1.78 (51) | 7.32 (0) |
| causalbase, hill climbing | 0.05 (21) | 0.11 (47) | 0.39 (51) | 2.20 (140) |
| bnlearn 5.2.1, hill climbing | 0.45 (17) | 2.13 (80) | 13.5 (101) | 68.5 (140) |
| bnlearn 5.2.1, tabu | 1.61 (17) | 4.09 (83) | 20.3 (106) | 122 (0) |
| pgmpy 1.1.2, hill climbing | 15.7 (42) | 129 (149) |  |  |
| causal-learn 0.1.4.8, GES | 110 (4) |  |  |  |

On Gaussian data from random graphs with 50, 100 and 200 variables and about two edges per variable, all use BIC with a penalty of 2. Both FLOPs run 20 kicks, and bnlearn's tabu search keeps a list of 100 graphs, here and above:

| Library | 50 variables | 100 variables | 200 variables |
|---|---:|---:|---:|
| causalbase, GES | 0.02 (51) | 0.04 (71) | 0.10 (48) |
| causalbase, XGES | 0.46 (0) | 1.11 (0) | 1.67 (0) |
| causalbase, FLOP | 0.39 (0) | 0.85 (0) | 2.40 (0) |
| causalbase, hill climbing | 0.07 (79) | 0.13 (116) | 0.41 (260) |
| pcalg 2.7-12, GES | 0.52 (27) | 2.54 (0) | 6.64 (45) |
| xges 0.1.6, XGES | 33.7 (0) | 192 (0) | 685 (4) |
| flopsearch 0.3.0, FLOP | 0.95 (0) | 3.29 (0) | 15.3 (4) |
| bnlearn 5.2.1, hill climbing | 7.03 (57) | 16.4 (148) | 89.8 (360) |
| bnlearn 5.2.1, tabu | 11.1 (26) | 46.5 (75) | 134 (302) |

The same algorithm need not give the same graph in two libraries. pcalg's GES adds a turning phase and repeats its phases until none improves, which brings it closer to the truth than the two phases of `GES`, as here; with those two phases alone and no structure prior, it and `GES` have the same mean SHD in each of the six settings of the previous table. `XGES` is closer to the truth than either, and faster than pcalg's GES here. The `xges` package is the Python implementation by the authors of XGES, who also have one in C++ that is not measured here. bnlearn and causalbase break ties between equal moves in different ways, so their climbs end at different networks.

## PC and CD-NOD against causal-learn

`PC` and `CDNOD` against causal-learn 0.1.4.4's `pc` and `cdnod` with their defaults, at `alpha=0.05`, after a warm-up run so that compilation is not counted, and the best of three runs on the networks under 100 variables. The chi-square test runs on the sample of each network; Fisher's z on 5000 rows of a linear Gaussian model on the same graph; CD-NOD, with Fisher's z, on 6000 rows from three domains in which about a third of the variables change the mean of their noise. All of it ran on a laptop. causalbase runs on one thread (`n_jobs=1`) and on every thread (`n_jobs=-1`); causal-learn has one, and its runs were stopped at 900 s. Seconds, with the number of tests causalbase ran and the speedup on one thread:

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

The third version, which causalbase had up to 0.3.0, counts families without sorting rows and completes the CPDAG over neighbour lists. With the same prior, measured back to back against the second:

| Network | Variables | Second (s) | causalbase 0.3.0 (s) | Speedup |
|---|---:|---:|---:|---:|
| pathfinder | 109 | 0.62 | 0.42 | 1.5x |
| diabetes | 413 | 7.9 | 2.8 | 2.8x |
| link | 724 | 17.3 | 1.6 | 11x |
| munin | 1041 | 41.3 | 4.1 | 10x |

Both learn the same CPDAG on all four.

After 0.3.0 the searches moved whole into compiled code. Seconds with 0.3.0 and with this version, on one thread of the same machine and the data of this page, with `max_iter=5` in `OrderSearch` and `FLOP`:

| Data | GES | XGES | Hill climbing | OrderSearch | FLOP |
|---|---:|---:|---:|---:|---:|
| alarm | 0.23 → 0.07 | 0.86 → 0.16 | 0.18 → 0.05 | 7.48 → 0.88 | 2.04 → 1.02 |
| win95pts | 0.44 → 0.14 | 4.23 → 0.65 | 0.35 → 0.11 | 26.5 → 6.39 | 12.1 → 4.66 |
| andes | 1.23 → 0.44 | 16.2 → 1.78 | 1.23 → 0.39 | 116 → 8.22 | 41.1 → 22.6 |
| pigs | 3.68 → 1.82 | 29.4 → 7.32 | 4.18 → 2.20 |  |  |
| link | 7.74 → 3.72 |  |  |  |  |
| Gaussian, 50 variables | 0.18 → 0.02 | 14.6 → 0.46 | 0.07 → 0.07 | 80.3 → 0.96 | 19.1 → 0.13 |
| Gaussian, 100 variables | 0.39 → 0.04 | 30.2 → 1.11 | 0.13 → 0.13 | 144 → 2.01 | 70.1 → 0.28 |
| Gaussian, 200 variables | 0.72 → 0.10 | 34.6 → 1.67 | 0.41 → 0.41 | 335 → 6.19 |  |
| mildew | 0.14 → 0.07 |  |  |  |  |
| pathfinder | 0.64 → 0.26 |  |  |  |  |
| diabetes | 19.3 → 9.19 |  |  |  |  |
| munin | 18.8 → 9.49 |  |  |  |  |

Wherever a search ran with both versions it has the same score and SHD, except hill climbing on discrete data, which breaks ties differently: its SHD goes from 22 to 21 on `alarm`, 45 to 47 on `win95pts`, 152 to 51 on `andes` and 135 to 140 on `pigs`.
