# Benchmarks

The networks are those of the [Bayesian Network Repository](https://www.bnlearn.com/bnrepository/), with 5000 rows sampled from each. Except where noted, the score-based searches ran on one thread of an Intel Xeon E5-2650 at 2 GHz, a server processor of 2012, so a recent laptop should be faster; the versions before 0.3.0 were timed on a laptop. Structures and scores are exact, and timings vary from run to run.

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

The mean over ten samples of 5000 rows of each network, with the SHD between the learned and the true DAG and the seconds on one thread of an Intel Xeon Gold 5218 at 2.3 GHz:

| Network | Variables | GES SHD | XGES-0 SHD | XGES SHD | GES (s) | XGES-0 (s) | XGES (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| child | 20 | 2.0 | 2.0 | 2.0 | 0.02 | 0.02 | 0.05 |
| insurance | 27 | 22.4 | 21.3 | 11.4 | 0.02 | 0.03 | 0.17 |
| water | 32 | 50.5 | 50.5 | 49.1 | 0.02 | 0.02 | 0.07 |
| mildew | 35 | 22.3 | 22.3 | 22.3 | 0.06 | 0.06 | 0.12 |
| alarm | 37 | 8.2 | 4.3 | 4.0 | 0.03 | 0.03 | 0.09 |
| hailfinder | 56 | 55.2 | 55.2 | 58.9 | 0.09 | 0.09 | 0.26 |
| hepar2 | 70 | 62.5 | 62.5 | 60.8 | 0.04 | 0.04 | 0.18 |
| win95pts | 76 | 38.8 | 27.9 | 18.7 | 0.06 | 0.07 | 0.34 |
| pathfinder | 109 | 203.4 | 204.1 | 243.5 | 0.30 | 0.32 | 2.50 |
| andes | 223 | 57.8 | 57.8 | 58.4 | 0.30 | 0.32 | 1.58 |
| diabetes | 413 | 314.2 | 313.8 | 272.6 | 6.91 | 6.99 | 17.6 |
| pigs | 441 | 0.0 | 0.0 | 0.0 | 2.14 | 2.19 | 8.90 |
| link | 724 | 682.1 | 706.0 | 440.1 | 4.60 | 4.66 | 38.4 |
| munin | 1041 | 1208.5 | 1192.3 | 1016.7 | 12.3 | 12.2 | 59.1 |

XGES-0 moves clearly closer to the truth on `alarm` and `win95pts`, and stays within a few edges of GES on most of the others, though `link` is an exception, for at most a fifth more time. XGES takes from 2 to 8 times as long as GES. It gains most on `insurance`, `win95pts`, `diabetes`, `link` and `munin`. On `pathfinder` it reaches a higher score with a structure further from the true one, whose near-deterministic tables the BDeu score rewards with extra parents.

On linear Gaussian data from random graphs (the setting of Nazaret and Blei: Erdős–Rényi DAGs with `rho` edges per variable on average, weights L1-normalised per child, BIC with a penalty of 2, 10,000 rows, five graphs per row), GES adds far more edges than the true graph has and does not remove them. XGES, FLOP and `OrderSearch` recover the true class with 50 variables but for a few edges; on the densest graphs of 25 variables FLOP and `OrderSearch`, here with `max_iter=20`, get closer than XGES. The SHD is between CPDAGs:

| Variables | rho | True edges | GES SHD | XGES-0 SHD | XGES SHD | FLOP SHD | OrderSearch SHD | GES (s) | XGES-0 (s) | XGES (s) | FLOP (s) | OrderSearch (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 2 | 47 | 12.0 | 8.2 | 0.0 | 0.0 | 0.6 | 0.01 | 0.01 | 0.08 | 0.10 | 0.28 |
| 25 | 3 | 77 | 38.6 | 24.6 | 14.6 | 5.4 | 5.4 | 0.01 | 0.01 | 0.22 | 0.15 | 0.53 |
| 25 | 4 | 98 | 53.0 | 50.6 | 21.8 | 5.2 | 5.2 | 0.01 | 0.01 | 0.44 | 0.20 | 0.97 |
| 50 | 2 | 99 | 27.4 | 10.8 | 1.2 | 1.2 | 1.2 | 0.02 | 0.02 | 0.25 | 0.24 | 0.74 |
| 50 | 3 | 149 | 73.0 | 30.8 | 1.8 | 1.8 | 1.8 | 0.02 | 0.02 | 0.56 | 0.36 | 1.23 |
| 50 | 4 | 207 | 89.2 | 43.8 | 4.8 | 4.0 | 4.2 | 0.02 | 0.03 | 1.44 | 0.51 | 2.31 |

## The default structure prior

Every score has a structure prior by default, `expected_parents=1.0`. These tables compare it with the plain score, `expected_parents=None`, by the mean SHD between the learned and the true CPDAG. First the discrete networks, with BDeu and ten samples of each:

| Network | Variables | GES, 500 rows | with the prior | XGES, 500 rows | with the prior | GES, 5000 rows | with the prior | XGES, 5000 rows | with the prior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| child | 20 | 13.8 | 14.4 | 13.0 | 14.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| insurance | 27 | 36.5 | 34.4 | 33.3 | 30.9 | 27.7 | 27.6 | 13.7 | 13.4 |
| water | 32 | 75.5 | 58.4 | 75.2 | 58.9 | 63.3 | 53.5 | 62.0 | 51.6 |
| mildew | 35 | 48.2 | 48.3 | 48.2 | 48.3 | 24.3 | 24.3 | 24.3 | 24.3 |
| alarm | 37 | 17.7 | 12.3 | 14.2 | 7.3 | 8.5 | 6.9 | 3.8 | 2.2 |
| hailfinder | 56 | 69.8 | 65.7 | 70.5 | 65.7 | 57.0 | 55.2 | 60.7 | 58.9 |
| hepar2 | 70 | 130.0 | 108.4 | 134.2 | 108.4 | 65.7 | 65.0 | 64.9 | 64.5 |
| win95pts | 76 | 167.8 | 56.2 | 174.3 | 44.9 | 101.0 | 36.2 | 90.9 | 15.9 |
| pathfinder | 109 | 422.0 | 252.9 | 454.2 | 256.9 | 306.5 | 243.3 | 314.3 | 275.8 |
| andes | 223 | 293.4 | 128.8 | 326.2 | 124.9 | 109.4 | 55.6 | 111.7 | 56.2 |
| diabetes | 413 | 611.2 | 538.2 | 604.2 | 537.4 | 332.5 | 311.8 | 214.1 | 271.2 |
| pigs | 441 | 2.1 | 1.5 | 0.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| link | 724 |  | 819.4 |  | 718.0 |  | 661.6 |  | 397.3 |
| munin | 1041 |  | 1345.6 |  | 1296.0 |  | 1211.1 |  | 1021.9 |

Without the prior no search had ended after an hour on `link` and `munin`, whose cells are empty. The samples declare every state of each variable, and some variables take only one of theirs in all the rows, 59 of 724 in the first sample of `link` and 326 of 1041 in that of `munin`. Plain BDeu gains by joining those variables to each other, so the search fills the graph with their edges. Read as a table, with only the states that appear, the same 5000 rows take GES from 9 to 70 seconds without the prior, and its mean SHD is 1683 on `link` and 1498 on `munin`, against the 662 and 1211 of the table with it.

And Gaussian data from random graphs, with BIC and 30 graphs per row:

| Variables | Edges per variable | GES, 1000 rows | with the prior | XGES, 1000 rows | with the prior | GES, 10,000 rows | with the prior | XGES, 10,000 rows | with the prior |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 1 | 22.3 | 3.3 | 19.2 | 0.4 | 8.0 | 2.2 | 7.4 | 0.6 |
| 50 | 2 | 82.0 | 59.5 | 25.8 | 3.8 | 80.6 | 71.1 | 4.7 | 0.4 |
| 50 | 3 | 271.8 | 217.7 | 80.8 | 69.1 | 324.2 | 302.8 | 41.0 | 39.9 |
| 100 | 1 | 74.9 | 5.1 | 72.1 | 1.1 | 30.4 | 1.5 | 27.3 | 0.4 |
| 100 | 2 | 147.8 | 82.5 | 59.4 | 7.3 | 131.1 | 95.0 | 25.8 | 0.7 |
| 100 | 3 | 547.0 | 380.1 | 161.0 | 25.4 | 820.9 | 687.0 | 201.1 | 137.8 |

Without the prior the searches keep many edges that are not in the true network: on `win95pts` with 5000 rows XGES has 71 extra edges, and 2 with the prior. The price is some more missing edges, 12 instead of 10 there and 53 instead of 39 on `andes`. It does not always pay: XGES ends farther from the truth on `diabetes` with 5000 rows, and both searches do on `child` with 500 rows and, by a tenth of an edge, on `mildew`. A larger `expected_parents` weakens the prior.

## The insertions of LGES

Less greedy equivalence search (Ejaz and Bareinboim, [2025](https://arxiv.org/abs/2506.22331)) does not join two variables if one of the valid Inserts between them lowers the score. causalbase does not have this rule: the [default structure prior](#the-default-structure-prior) already keeps out the edges it is meant to avoid. The table has the mean SHD between the learned and the true CPDAG over 30 Gaussian graphs per column, with one edge per variable, the density in the authors' code, first with BIC alone and then with the default prior. "With the rule" is the conservative version, the more accurate of the two in the article:

| Score | Search | 50 variables, 1000 rows | 150 variables, 1000 rows | 50 variables, 10,000 rows | 150 variables, 10,000 rows |
|---|---|---:|---:|---:|---:|
| BIC, `expected_parents=None` | GES | 22.3 | 158.4 | 8.0 | 63.2 |
| | GES with the rule | 12.7 | 119.0 | 3.7 | 32.1 |
| | XGES | 19.2 | 157.6 | 7.4 | 59.8 |
| | XGES with the rule | 11.7 | 139.6 | 3.1 | 29.4 |
| BIC and the default prior | GES | 3.3 | 7.5 | 2.2 | 3.3 |
| | GES with the rule | 3.8 | 8.4 | 0.5 | 4.5 |
| | XGES | 0.4 | 2.1 | 0.6 | 0.5 |
| | XGES with the rule | 0.5 | 2.6 | 0.4 | 0.2 |

On the discrete networks above, all with the default prior, the rule leaves GES farther from the true class on 11 of 14 with 500 rows. With 5000 it is farther on 6 and closer on 4: `win95pts` goes from 36.2 to 51.1 and `water` from 53.5 to 49.6. A child with several parents has few rows for each combination of their values, so an Insert can lower the score although the two variables are dependent.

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

`PC` and `CDNOD` against causal-learn 0.1.4.8's `pc` and `cdnod` with their defaults, at `alpha=0.05`, after a warm-up run so that compilation is not counted. The chi-square test runs on the sample of each network; Fisher's z on 5000 rows of a linear Gaussian model on the same graph; CD-NOD, with Fisher's z, on 6000 rows from three domains in which about a third of the variables change the mean of their noise. causalbase runs on one thread (`n_jobs=1`) and on 16; causal-learn has one, and it was not run on `link` and `munin`. Seconds, with the number of tests causalbase ran and the speedup on one thread:

PC with the chi-square test:

| Network | Variables | Tests | causal-learn | causalbase, 1 thread | causalbase, 16 threads | Speedup | Same graph |
|---|---:|---:|---:|---:|---:|---:|---|
| alarm | 37 | 7,642 | 4.30 | 0.199 | 0.058 | 22x | Yes |
| hailfinder | 56 | 14,004 | 7.89 | 0.346 | 0.091 | 23x | Yes |
| hepar2 | 70 | 32,921 | 20.1 | 0.961 | 0.240 | 21x | Yes |
| win95pts | 76 | 28,166 | 16.5 | 0.650 | 0.151 | 25x | Yes |
| andes | 223 | 193,635 | 204 | 4.70 | 1.06 | 44x | Yes |
| link | 724 | 9,187,042 | | 631 | 64.8 | | |
| munin | 1041 | 120,342,401 | | | 162 | | |

PC with Fisher's z:

| Network | Variables | Tests | causal-learn | causalbase, 1 thread | causalbase, 16 threads | Speedup | Same graph |
|---|---:|---:|---:|---:|---:|---:|---|
| alarm | 37 | 9,572 | 2.79 | 0.018 | 0.008 | 151x | Yes |
| hailfinder | 56 | 1,142,514 | 307 | 0.654 | 0.065 | 470x | Yes |
| hepar2 | 70 | 394,786 | 107 | 0.232 | 0.033 | 460x | All but 2 edges |
| win95pts | 76 | 45,877 | 14.3 | 0.058 | 0.016 | 247x | Yes |
| andes | 223 | 1,012,467 | 408 | 0.575 | 0.107 | 709x | Yes |
| link | 724 | 13,450,408 | | 6.50 | 1.10 | | |

CD-NOD with Fisher's z:

| Network | Variables | Tests | causal-learn | causalbase, 1 thread | causalbase, 16 threads | Speedup | Same graph |
|---|---:|---:|---:|---:|---:|---:|---|
| alarm | 37 | 31,944 | 8.46 | 0.030 | 0.021 | 280x | All but 1 edge |
| hailfinder | 56 | 358,977 | 82.3 | 0.205 | 0.041 | 402x | All but 3 edges |
| hepar2 | 70 | 311,746 | 73.4 | 0.162 | 0.044 | 453x | Yes |
| win95pts | 76 | 215,136 | 53.4 | 0.125 | 0.025 | 427x | All but 7 edges |
| andes | 223 | 6,924,225 | 2304 | 2.33 | 0.750 | 988x | All but 16 edges |
| link | 724 | 5,695,009,559 | | | 353 | | |

Both libraries run the same tests and find the same skeleton in every case. They orient some edges in different ways on five of the networks, those in which two colliders ask for opposite directions and causal-learn's graph ends with a directed cycle; causalbase's never has one. The gap is narrower with the discrete tests because a test reads every row in either library, and what causalbase saves is the Python around each test and the counting it carries over from one conditioning set to the next. Fisher's z works from the correlation matrix, so a test costs microseconds and nearly all of causal-learn's time goes to the Python around it. Threads pay off when a level has many pairs with many sets to test, as on the larger networks, and do little on `alarm`, which takes milliseconds either way.

The cost of PC is the number of tests, and that follows the number of subsets of the neighbours of the densest variables more than the number of variables: CD-NOD on `link` runs 5.7 billion, nearly fifty times those of the chi-square search on the larger `munin`. `max_cond_size` bounds the levels, and the cost with them, at the price of the separations that need larger sets.

## Mixed data, missing values and latent variables

Averages over ten random problems, with the median time on one thread; a distance is the SHD to the true class, or to the true PAG, and in parentheses the same distance without directions, that is, the edges missing plus the extra ones. The data come from linear models unless it says otherwise.

**Amounts and categories.** Networks of 20 variables and 30 edges in which each variable is an amount or a category of three levels with the same probability. In the curved ones, amounts act on others along a line, a sine or a parabola. bnlearn's mixed score and test model an amount by one regression per configuration of its categorical parents, and do not allow an arc from an amount to a category, which half of the arcs between the two kinds are here; so the number in parentheses is the fairer one for it. The last row is the usual way out, to cut each amount into four bins of equal frequency.

| Method | Linear, 1000 rows | Linear, 5000 rows | Curved, 1000 rows | Curved, 5000 rows | Time, 5000 rows (s) |
|---|---:|---:|---:|---:|---:|
| `XGES`, `"mixed_bic"` | 2.7 (1.8) | 0.6 (0.6) | 4.0 (2.8) | 4.2 (3.0) | 0.15 |
| `GES`, `"mixed_bic"` | 6.3 (3.5) | 3.4 (2.5) | 7.8 (4.5) | 9.6 (4.5) | 0.07 |
| `PC`, `"mixed"`, `alpha=0.01` | 13.0 (3.7) | 5.4 (1.2) | 12.2 (1.3) | 9.4 (1.7) | 0.07 |
| bnlearn 5.2.1, tabu, `bic-cg` | 20.6 (10.7) | 26.2 (13.3) | 21.8 (9.0) | 24.9 (12.4) | 0.26 |
| bnlearn 5.2.1, PC, `mi-cg`, `alpha=0.01` | 24.0 (12.5) | 23.8 (14.3) | 24.9 (14.9) | 29.5 (17.4) | 1.5 |
| Four bins, `XGES`, BDeu | 18.8 (9.3) | 10.9 (3.4) | 20.8 (10.1) | 12.6 (4.2) | 0.13 |

**Missing values.** 3000 rows of `alarm` and 2000 of a Gaussian network of 20 variables and 30 edges, with a tenth or three tenths of the values removed at random. bnlearn's `structural.em` runs hill climbing with BDe and the Gaussian BIC, and imputes by likelihood weighting; what the same search learns from the whole table is next to it, since it starts from a worse place than `XGES`. causal-learn's test-wise deletion (`mvpc`) stops with an error in four of the ten Gaussian tables with three tenths missing, and its average is over the other six.

| Method | `alarm`, 10 % | `alarm`, 30 % | Gaussian, 10 % | Gaussian, 30 % | Time, 30 % (s) |
|---|---:|---:|---:|---:|---:|
| `XGES`, whole table | 2.5 (2.1) | 2.5 (2.1) | 0.7 (0.1) | 0.1 (0.1) | |
| `XGES`, `missing="em"` | 3.1 (3.0) | 14.3 (9.5) | 1.6 (0.6) | 0.1 (0.1) | 0.88 / 0.14 |
| `XGES`, filled with the mode or the mean | 28.0 (19.5) | 42.6 (26.9) | 8.6 (6.6) | 26.7 (21.2) | |
| `GES`, `missing="em"` | 5.5 (3.6) | 15.2 (10.1) | 6.8 (4.3) | 12.5 (8.7) | 0.50 / 0.06 |
| `PC`, whole table | | | 9.8 (3.9) | 8.2 (3.8) | |
| `PC`, `missing="em"` | | | 10.6 (4.2) | 7.9 (3.9) | 0.09 |
| bnlearn 5.2.1, hill climbing, whole table | 33.0 (17.2) | 33.0 (17.2) | 16.4 (10.3) | 28.5 (16.9) | |
| bnlearn 5.2.1, `structural.em` | 32.9 (17.3) | 41.0 (22.2) | 16.1 (9.8) | 43.8 (32.3) | 141 / 34 |
| causal-learn 0.1.4.8, PC, `mvpc` | | | 12.7 | 8.8 | 2.1 |

**Latent variables.** Linear Gaussian networks with 1.5 edges per variable and a tenth as many latent variables again, FCI with `alpha=0.01`. causal-learn runs with its defaults and pcalg with sets of up to three variables, as `FCI`; at its own default, without a limit, pcalg had not finished after ten minutes with 25 variables and 1000 rows. Each cell has the seconds and the SHD to the true PAG:

| Variables | Rows | causalbase | causal-learn 0.1.4.8 | pcalg 2.7-12 |
|---:|---:|---:|---:|---:|
| 10 | 1000 | 0.003 (11.7) | 0.15 (12.4) | 0.18 (11.7) |
| 10 | 10,000 | 0.007 (7.8) | 0.18 (8.1) | 0.20 (9.4) |
| 25 | 1000 | 0.011 (24.5) | 0.96 (24.8) | 5.5 (27.6) |
| 25 | 10,000 | 0.025 (24.1) | 1.8 (24.5) | 5.6 (25.3) |
| 50 | 1000 | 0.10 (46.7) | 4.1 (48.5) | 104 (52.0) |
| 50 | 10,000 | 0.08 (33.7) | | 50 (38.8) |

The three find nearly the same edges and differ in some marks, because on a sample the tests contradict each other and each library settles the conflicts its own way. With tests that never err, `dag_to_pag` and pcalg's `dag2pag` agree on every mark, which the tests check.

## Data from interventions

Linear Gaussian networks with two edges per variable, 60 rows of observations and 60 from each of a set of experiments, which set two variables at a time and each variable once. Ten networks of each size, every library on one thread of the same processor, all with the BIC and no structure prior. Each cell has the seconds and, in parentheses, the mean SHD between the learned and the true interventional class:

| Search | 20 variables | 50 variables | 100 variables | 200 variables |
|---|---:|---:|---:|---:|
| pcalg 2.7-12, `gies` | 0.025 (5.9) | 0.129 (21.4) | 0.734 (46.4) | 3.36 (97.5) |
| `GIES` | 0.005 (5.9) | 0.012 (21.4) | 0.036 (46.4) | 0.15 (97.5) |
| `GES` | 0.004 (13.2) | 0.011 (28.3) | 0.030 (75.3) | 0.13 (120.9) |
| `XGES` | 0.023 (2.6) | 0.101 (12.6) | 0.470 (31.4) | 2.97 (90.1) |
| `FLOP`, 20 kicks | 0.046 (2.3) | 0.212 (11.9) | 0.688 (30.3) | 2.28 (87.3) |
| `XGES`, not told of the experiments | (27.5) | (42.7) | (80.0) | (143.8) |

`GIES` ends at the score and the SHD of pcalg's in the 40 networks, 5 to 23 times faster. `XGES` scores at least as high in all of them, and higher in 23. The last row learns from the same rows as if they were all observations.

The rows that score each variable are as many for all of them here. When they are not, `causalbase` takes for each variable the logarithm of its own rows in the penalty, and pcalg that of all the rows by default, so their scores differ.

## Causal effects

`possible_effects` against `ida` in pcalg 2.7-12, on linear Gaussian networks with 1.5 edges per variable and 500 rows, for ten networks of each size and 30 pairs of each in which the first variable causes the second. Both get the true CPDAG. The error is the root mean square difference from the true effect over the pairs whose effect the CPDAG determines, about seven in ten; the values are those that each lists per pair, and the time is the median per pair, on one thread of a Xeon E5-2697 v4.

| Variables | Method | Error | Values per pair | Time (ms) |
|---:|---|---:|---:|---:|
| 20 | causalbase | 0.067 | 1.42 | 3.5 |
| 20 | pcalg, `optimal` | 0.067 | 1.93 | 94 |
| 20 | pcalg, `local` | 0.175 | 1.93 | 25 |
| 50 | causalbase | 0.059 | 1.32 | 7.3 |
| 50 | pcalg, `optimal` | 0.059 | 1.80 | 223 |
| 50 | pcalg, `local` | 0.150 | 1.80 | 95 |
| 100 | causalbase | 0.063 | 1.34 | 11 |
| 100 | pcalg, `optimal` | 0.063 | 1.99 | 899 |
| 100 | pcalg, `local` | 0.188 | 1.99 | 313 |

pcalg's `optimal` adjusts for the same set, so its error is the same; the values it lists beyond ours are repeated. `local`, its default, adjusts for the parents of the cause, and its error is two to three times larger.

With the CPDAG learned from the same rows, the error depends above all on how good the graph is. With `XGES` it is 0.12, 0.40 and 0.08 for 20, 50 and 100 variables, over the pairs with one possible effect in that graph; `ida` with pcalg's own `ges`, on the same pairs, gives 0.65, 0.56 and 0.31.

DoWhy 0.14 takes a DAG. On 50 pairs of five of the networks with 50 variables, given the true DAG, `total_effect` takes 5 ms and has an error of 0.077, and DoWhy's backdoor linear regression 3.3 s and 0.113, with the adjustment set it chooses by default.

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
