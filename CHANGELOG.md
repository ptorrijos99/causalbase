# Changelog

All notable changes to causalbase are listed here. The project follows [semantic versioning](https://semver.org/); before 1.0.0, a minor release may change the API, and the changelog says how.

## 0.5.0 (2026-12-30)

Adds the heuristic order for the fusion of several DAGs, which `fusion` now takes by default.

### Added

- `causalbase.metrics.fusion_order`, the order of the greedy heuristic of Puerta et al. (2021) for the fusion of several DAGs, and `fusion` takes it when no order is given. It computes again only the costs that each step changes: 0.6 seconds for ten networks of 724 variables, where fedcausal 1.0.0 took 105 for the same order.

## 0.4.2 (2026-12-28)

Fixes the scores of categorical data when a variable has a single value in the rows.

### Fixed

- The scores of categorical data gave a family 0 when one of its parents had a single value in the data and the counting went by rows, as it does with several parents of many values. The searches then took that variable as a very good parent, and stopped at worse networks: on `barley`, whose `pesticid` never changes in 5000 rows, the BDeu of GES goes up by about 1100. Data without constant columns were not affected.

## 0.4.1 (2026-12-23)

The fusion similarity is closer to its exact value when it is not asked to be exact, and takes less time when it is.

### Changed

- `fsim` and `smallest_fusion` with `exact=False` run an iterated local search over orders instead of a single one. On 1018 pairs of networks the value was above the best known one in 1.9% of them, instead of 16.9%, and by 0.13% on average, instead of 4.3%. It takes about four times as much processor time: milliseconds up to 55 variables, and about one second for 76 to 109.
- With `exact=True`, the default, they prune the search with lower bounds and give the solver a smaller model. The values are the same wherever both versions prove them, with 18% less processor time on those pairs, and 87.6% of the pairs do not need the solver, instead of 82%.
- The `fusion` extra needs OR-Tools 9.15 or later; it was 9.10.

## 0.4.0 (2026-12-23)

Constraint-based causal discovery (conditional independence tests, PC, CD-NOD and FCI, which allows for latent variables), tables with both amounts and categories and with missing values, data from interventions, causal effects in a known or learned graph, figures of the learned networks, the fusion similarity between two DAGs, edge frequencies by resampling, background knowledge with directions and tiers in every estimator, and much faster searches.

### Added

- `causalbase.constraint`, with the conditional independence tests `FisherZ` (continuous data), `ChiSquare` and `GSquare` (discrete data) and `DSeparation`, the oracle of a known DAG, each with `test(x, y, cond)` and `pvalue(x, y, cond)`; `make_ci_test` builds them by name. Fisher's z drops a conditioning variable the others determine instead of failing on a singular matrix. The discrete tests sum over the configurations of the conditioning set that occur in the data, and give each the degrees of freedom of the levels it shows.
- `PC`, also importable from `causalbase`, and the function behind it, `pc(test, alpha, max_cond_size)`: the PC algorithm with an order-independent skeleton (PC-stable), colliders from the separating sets and Meek's rules, returning the CPDAG, the separating sets and the number of tests in a `PCResult`. Each level of the skeleton search runs in compiled code over `n_jobs` threads, with the same result for any number of them.
- `CDNOD` and `cdnod`: CD-NOD (Huang et al., JMLR 2020) for data whose mechanisms change between domains, sites or over time. The context is passed to `fit(X, c)` as an array or as a column of `X`; it is never a child, `changing_` lists the variables whose mechanisms change with it, and `cpdag_` and `augmented_cpdag_` are the graph without and with it.
- Both return the graph causal-learn's `pc` and `cdnod` return with their defaults on the same tests, which the tests check on 60 problems, except where causal-learn's graph has a directed cycle, from a collider or from a Meek rule it does not check well enough; `PC` and `CDNOD` skip any orientation that would close one. On one thread and networks of 37 to 223 variables they run 20 to 60 times faster than causal-learn with the chi-square test and 150 to 400 times faster with Fisher's z, PC and CD-NOD alike (see the benchmarks).
- `FCI`, also importable from `causalbase`, and `fci`: the FCI algorithm (Zhang, 2008), for data in which some common causes are not observed. It returns a `PAG`, the new graph class of `causalbase.graph`, which says of each edge whether one variable causes the other, a latent one causes both, or the data cannot tell. `dag_to_pag(dag, latent)` gives the PAG of a known DAG, `DSeparation` takes `latent`, and `shd`, `compare_edges` and `plot_graph` take PAGs. Of the background knowledge it takes tiers, roots and leaves. `max_dsep_size`, 3 by default, bounds the sets of its second search, whose number would otherwise explode with some tens of variables.
- Mixed data. `criterion="mixed_bic"` in every score-based estimator, with `MixedBICScore` behind it, and `test="mixed"` in PC, CD-NOD and FCI, with `MixedTest`, learn from tables with both amounts and categories. The type of each column says which it is (`MixedDataset`, `as_mixed`). Amounts act through their powers up to `degree`, 3 by default, so both also find curved relations between amounts.
- Missing values. `missing="em"` in every estimator but RCD learns from the values that are there: by expectation maximisation for amounts and mixed data, structural EM for categories with a score, and by leaving out of each test the rows that lack one of its variables for categories with a test. The default, `"error"`, still refuses them.
- Data from interventions. `fit(X, interventions=...)` in every estimator with a score takes the variables that each row set, by name or index, or a matrix of booleans. A variable is then scored on the rows that did not set it (Cooper and Yoo, 1999), and `cpdag_` is the interventional class (Hauser and Bühlmann, 2012), with more directions than observations give. `targets_` keeps the distinct experiments, `score(X, interventions=...)` and `Bootstrap.fit(X, interventions=...)` take them, and so do `make_score` and the search functions through it; `dag_to_cpdag(dag, targets)` gives the class of a known DAG.
- `GIES`, also importable from `causalbase`: GES with a third phase that turns edges around, the three repeated until none improves the score, as in pcalg. `GES(turning=True)` and `ges(score, turning=True)` are the same. On 40 networks of 20 to 200 variables it learns what pcalg's `gies` learns, 5 to 23 times faster.
- `causalbase.effects`. `total_effect` estimates how much one variable changes when another is set to a value, with its standard error, from amounts, categories or both, and also with missing values. `possible_effects` gives the estimate for each answer that a CPDAG leaves open, each once (Guo and Perković, 2021). `adjustment_set` finds what to adjust for, the most precise set when every variable is observed (Henckel, Perković and Maathuis, 2022), and `is_adjustment_set` checks one, in DAGs, CPDAGs with or without known directions, and PAGs. With 20 to 100 variables `possible_effects` is 27 to 80 times faster than `ida` of pcalg with its optimal sets, with the same error. An effect that the graph does not determine raises the new `NotIdentifiedError`.
- `Bootstrap`, in `causalbase.resampling`: fits any estimator to resamples of the rows and counts how often each edge comes back and in which direction, with the graph of the edges above a threshold; `graph(threshold, agreement)` also asks how many of those graphs have to agree on a direction to keep it. The resamples can be bootstrap ones or halves of the data, and `n_jobs` learns several at once.
- Background knowledge with directions. `Knowledge`, now importable from `causalbase`, takes `required_arcs`, `forbidden_arcs`, `tiers` (groups of variables in the order they happen), `roots` and `leaves` besides the pairs `required` and `forbidden`, by name or by index, and refuses what contradicts itself. Every estimator and every search function takes it as `knowledge`, and `cpdag_` then holds only the DAGs of the class that agree with it; `Knowledge.class_of` gives the same for a true DAG, and `plot_graph` compares with it.
- `python -m causalbase compile` and `causalbase.compile_kernels()` compile every kernel at once, in parallel, so that no first fit has to wait. A fit that compiles for more than two seconds says so in a warning.
- `causalbase.plot`, with matplotlib as the new `plot` extra (`pip install "causalbase[plot]"`). `plot_graph` draws a DAG, a CPDAG or a fitted estimator in layers, ordered to cross few arcs, with every arc routed around the nodes, and, given the true network, colours each edge as correct, in the wrong direction, extra or missing, with the count of each in the legend. `plot_trace` draws the best score of one or more searches against time or iterations, and `layered_layout` gives the positions `plot_graph` uses. `plot_graphs` puts several graphs side by side with every variable in the same place, `plot_edges` draws the edge frequencies of a `Bootstrap`, split by direction, `plot_effects` causal effects with their confidence intervals, and `set_style` gives any other matplotlib figure the same look.
- `causalbase.metrics.fsim`, the fusion similarity of Puerta et al. (2021) between two DAGs, which counts the adjacencies their fusion adds to each and so measures how their conditional independences differ, with `smallest_fusion`, `fusion` and `minimal_imap` behind it. The value is exact: the fusion is the smallest over every order of the variables, where the original definition takes one heuristic order, which gives an upper bound. Pairs the search does not settle go to OR-Tools, the new `fusion` extra (`pip install "causalbase[fusion]"`); `exact=False` gives a fast upper bound, and each result carries a lower bound and the order.
- `causalbase.metrics.sid`, the structural intervention distance of Peters and Bühlmann (2015): the number of ordered pairs whose interventional distribution comes out wrong when the parents of the treatment in the learned DAG are used as the adjustment set, with the adjustment criterion of Shpitser, VanderWeele and Robins (2010). It gives the same values as `structIntervDist` of the R package SID, which the tests check when R is installed. One compiled walk over the graph finds every pair a node gets wrong, so graphs of 1000 variables take tens of milliseconds.
- `causalbase.metrics.compare_edges` and `EdgeComparison`: the edges of a learned graph sorted into correct, misoriented, extra and missing, one entry per pair that `shd` counts.
- `DAG.to_dot`, `PDAG.to_dot`, `DAG.to_networkx` and `PDAG.to_networkx`, to hand a graph to Graphviz or networkx.
- `fit` warns if BDeu runs without a structure prior on variables that take a single value in the rows but have other states declared, since the search may then add many wrong edges and take hours.
- `criterion="bds"` in every estimator and in `make_score`, for `BDeuScore(sparse=True)`, with either structure prior.
- `polish="xges"` in `flop` and `FLOP`: every local search ends with XGES from its network, as in `OrderSearch`, and the polished networks are the ones compared and kicked; `"none"`, the default, is FLOP as published.
- The examples draw their figures, and nine are new: the exact optimum against a search over orders, non-Gaussian data with RCD, the choice of score, PC and CD-NOD on data from several regions, where pooling them misleads PC, edge frequencies, mixed data with gaps and a latent cause, causal effects, experiments, and a real study from start to finish. The documentation has a page on which estimator to choose, and the functions of the API have an example of their use.

### Changed

- `RCD` now defaults to `method="exact"` (HC), and `rcd` to `method="sort"`, the most accurate of the methods that read only the cumulants; both were `"deflation"`. Every RCD function defaults to `lambda_selection="fixed"` instead of `"bic"`. On simulated linear models with 20 variables, 2000 rows and five noise distributions, `"exact"` recovered the most ancestor pairs and edges, followed by `"sort"` and `"deflation"`, and the fixed penalty gave slightly more accurate edges than BIC with every method. Pass `method="deflation", lambda_selection="bic"` for the results of 0.3.0.
- The searches run in compiled code from end to end. GES, XGES, the order searches and FLOP with a Gaussian score used to go back to Python at every step. On one thread and the data of the benchmarks, GES is 2 to 10 times faster than in 0.3.0, XGES 4 to 30 times, `OrderSearch` 4 to 80 times, and FLOP about twice as fast on discrete data and over 100 times on Gaussian data, with the same networks.
- FLOP with a Gaussian score takes the best parent at each step of its grow-shrink instead of the first, in random order, that improves, so the network it returns for a given `random_state` may differ from that of 0.3.0. `random_state` still draws the kicks.
- Discrete scores count faster, with bitsets of the rows of each cell or in one pass over the rows, and sum their terms exactly, so a family has one score whatever the order of its parents or the way it was counted. Scores may differ from those of 0.3.0 in the last bits, and hill climbing, which meets many moves of equal score, may break a tie another way and end at a different network, better or worse.
- `Knowledge` no longer has `may_add` and `may_remove`, which served the searches. `Knowledge.from_pairs`, `impose` and `causalbase.search.Knowledge` still work.
- The first fit after installing compiles more code than before, and takes about one and a half times as long on discrete data and over twice as long on continuous data. Later fits load it from the cache, and `python -m causalbase compile` does it beforehand.
- Learning with a discrete score from columns that look continuous (many distinct numeric values), or with a Gaussian score from columns that look like categories, warns.

### Fixed

- GES and XGES stopped as soon as they came back to a graph they had left, which happens with scores that are not score-equivalent (BDs, or a score of one's own), and could return a network with almost no edges. They now go on without the steps that brought them back, and XGES judges its forced deletions by the score of the networks they lead to.
- XGES could run for ever with a Gaussian score when a column was an exact combination of others.
- `ExactSearch` and `exact_search` scored BDs as BDeu in their counting kernels, so with `BDeuScore(sparse=True)` they could return a network that was not the best under BDs. They now score it as the searches do.

## 0.3.0 (2026-12-03)

The order searches end each local search with XGES by default, as the published ILS-GES does, so their results change; BDs joins the discrete scores, and GES and XGES stop on scores that are not score-equivalent.

### Changed

- `OrderSearch`, `order_search` and `PolishedILS` end each local search with XGES by default (`polish="xges"`), as the published ILS-GES does; `polish="ges"` gives the previous behaviour, cheaper but with lower scores on large networks.

### Added

- `order_search` and `PolishedILS` take `kick` (`"mixed"`, `"topo"` or `"swaps"`), `accept` (`"ties"` or `"strict"`) and `polish="none"`, to change each step of the search for ablations; the defaults give the published search.
- `BDeuScore(..., sparse=True)` (and `TetradBDeuReference(..., sparse=True)`) is the BDs score of Scutari (2016): the equivalent sample size is spread over the parent configurations that appear in the data only. With every configuration observed it equals BDeu; BDeu itself is unchanged.

### Fixed

- GES and XGES no longer run for ever with a score that is not score-equivalent, such as BDs: a step may then claim a gain that the equivalence class does not have, and the climb, or XGES's rounds of forced deletions, could come back to a graph they had left. They now stop when a graph repeats. The check runs only for scores whose new attribute `score_equivalent` is false: BDs, and by default any score written on `FamilyScore`; BDeu, BIC, Gaussian BIC and BGe set it, so their searches skip it and give the same results as before.

## 0.2.0 (2026-11-27)

Every search takes every score, every score runs on compiled kernels, and the six estimators and their functions share one interface, which breaks the API of 0.1.0 as listed below. BGe is new, and RCD and the other cumulant methods for linear non-Gaussian models move here from fedcausal.

### Breaking changes

- `ges` and `xges` return a `SearchResult`, as the other searches do, instead of a `PDAG`: the learned class is `result.cpdag`, one DAG of it `result.dag`. `SearchResult` gained `cpdag` for every search, and `n_iter`, `trace` and `info` are now filled in by GES (Inserts and Deletes applied) and XGES (operators applied).
- Every estimator takes the same score parameters first, in the order `criterion`, `ess`, `expected_parents`, `prior`, `penalty_discount`, `alpha_w`, and `n_jobs` last. `OrderSearch`, `FLOP`, `HillClimbing` and `ExactSearch` gained `criterion`, `penalty_discount` and `alpha_w`; `GES` and `XGES` gained `alpha_w` and `n_jobs`. A positional first argument, which used to be `ess`, is now the criterion, and `OrderSearch` takes `max_iter` before `time_limit`, as `FLOP` does.
- Every estimator's `fit` is `fit(X, y=None, initial_graph=None)`, and every one keeps `dag_`, `cpdag_`, `score_`, `n_iter_`, `trace_` and `adjacency_`. `GES` and `XGES` gained `n_iter_` and `trace_`, and the others gained `initial_graph` (the first order of the order searches, and the first solution of `ExactSearch`'s integer program).
- `n_jobs` belongs to the score. `BICScore`, `GaussianBICScore` and `BGeScore` take it as `BDeuScore` did, and `exact_search` no longer has its own; it uses the score's. `n_jobs=-1` means every thread numba has, everywhere. The discrete scores used to count GES's batches on every thread numba had whatever `n_jobs` said; they now use `n_jobs`, 1 by default, which on the bundled networks is as fast.
- `exact_search` no longer refuses discrete data of 32768 rows or more, or with more than 255 levels: it scores such data through the score's own batches, more slowly.
- SciPy is a dependency: Numba compiles the linear algebra of the Gaussian kernels through it.
- The Gaussian BIC drops a parent that the others determine exactly instead of fitting it by least squares, which gives the same residual; its values may differ from 0.1.0's in the last digits.

### Scores

- `BGeScore(data, *, alpha_mu=1.0, alpha_w=None, expected_parents=1.0, n_jobs=1)`, the Bayesian marginal likelihood of a linear Gaussian model under a normal-Wishart prior (Geiger and Heckerman, 1994; Kuipers, Moffa and Heckerman, 2014), with the prior mean at the sample means and `alpha_w` at `n_vars + 2` by default, as in bnlearn. Markov equivalent DAGs score the same. The estimators and `make_score` take it as `criterion="bge"`, with `ess` as `alpha_mu`.
- The Gaussian BIC and BGe run on compiled kernels that factor the parents' block of the covariance (or scale) matrix once per batch of candidates, with a Cholesky decomposition that drops linearly dependent parents. FLOP on the Gaussian BIC over 30 variables runs about ten times faster than in 0.1.0.
- `make_score` takes every parameter of every score, `alpha_w` and `n_jobs` included, and builds the score of every estimator.
- `FamilyScore.local_scores_add(node, parents, candidates)`, the batch the order searches, hill climbing and FLOP call; with it every `FamilyScore`, including one of one's own, works with every search. `FamilyScore` takes `n_jobs`.
- `CONTINUOUS_SCORES` in `causalbase.scores` names the scores that take a `ContinuousDataset`.

### Searches

- Every search function takes its score first and its starting point second (a graph for `ges`, `xges` and `hill_climbing`, an order for `order_search`, `flop` and `exact_search`, whose `initial_order` was keyword-only).
- `order_search`, `flop`, `hill_climbing`, `pair_polish`, `OrderScorer`, `PolishedILS` and `exact_search` take any `FamilyScore`. `PolishedILS.ess` and `PolishedILS.data` are `None` for a score without them.
- `exact_search` walks the parent sets of every score with compiled kernels: the counting kernels of BDeu also score the discrete BIC, and new kernels score the Gaussian BIC and BGe by one elimination step per set, about a tenth of a microsecond each, so 20 Gaussian variables take a second or two. The discrete BIC is pruned with the bound of de Campos and Ji (2011) and the Gaussian BIC with the likelihood of the family of every other variable; BGe is not pruned. A score of one's own is walked in Python.
- The estimators live with their functions: `GES`, `XGES` and `HillClimbing` in `causalbase.search.estimator`, `OrderSearch` and `FLOP` in `causalbase.order.estimator`, `ExactSearch` in `causalbase.exact.estimator`. Their public import paths do not change.

### Memory

- `OrderScorer` used to keep a score for every variable of every parent set it visited, so its memory grew with the length of the search (about 12 GB on munin, with 1041 variables, after 30 minutes). It now keeps, for each parent set, only the toggles that improve on it, which are the only ones a climb, a replay or `breaks` can take, and one answer object per result shared by every predecessor set that reaches it. Searches and their results are unchanged.
- `cache_mb`, in `OrderScorer`, `order_search`, `flop`, `OrderSearch` and `FLOP`: a memory budget for the caches of local scores and visited parent sets, 2048 MiB by default except in `OrderScorer` (unbounded). When a query leaves them above it, every cache drops its oldest quarter. Results do not change, since a dropped entry is computed again when needed; a tight budget only costs time. `OrderScorer.cache_nbytes` is the estimate the budget is checked against, and `flop` reports the scores it dropped in `info["cache_evicted"]`.

### Linear non-Gaussian models

- `causalbase.lingam`, the cumulant methods for linear non-Gaussian models, moved from fedcausal so that the centralised ones live with the other methods that learn from one table. fedcausal 1.0.0 imports them from here and keeps its federated names.
- `RCD`, also importable from `causalbase`: the causal order from the third- or fourth-order cumulants of the data, then the coefficients by adaptive lasso or OLS, with fitted `causal_order_`, `coef_`, `dag_` and `adjacency_`. Its options are those of fedcausal's `FedRCD`; HC-LiNGAM is `RCD(method="sort")` and HC `RCD(method="exact")`, and both reproduce the orders and coefficients of the original implementation.
- The functions behind it, on the statistics rather than the data: `moment_sums` and `cumulants_from_sums`, which merge the sums of any number of blocks of rows exactly; `rcd` on the cumulants, `rcd_exact` on a table and `exact_order` with the deflation left to the caller; the tau discriminators `tau_matrix_3rd` and `tau_matrix_4th`; and `estimate_b_from_cov` and `estimate_b_lasso_from_cov` for the coefficients on a known order.

### Datasets

- `causalbase.datasets.fetch_network(name, sample)` downloads one of the 100 samples of 5000 rows of 226 benchmark networks, the 24 discrete networks of bnlearn's repository and the 202 of bnRep, from their Zenodo records (10.5281/zenodo.14917795 and 10.5281/zenodo.23561524, at pinned versions), with the network itself, and keeps the files in a local cache (`get_data_home`). Every download is checked against its checksum, and an interrupted one leaves nothing in the cache. `list_remote_networks` lists them with their number of variables.
- `causalbase.io.load_bif` and `parse_bif` read networks in BIF, the text format of both repositories, into the `DiscreteBN` that `load_xbif` gives; on the 221 networks published in both formats, the two readers give the same states, parents and tables.
- `DiscreteDataset.from_csv` also takes a file opened in binary mode.

## 0.1.0 (2026-11-27)

First release. causalbase is the part of [fedcausal](https://github.com/ptorrijos99/fedcausal) that learns from data held in one place, made a package of its own; fedcausal 1.0.0 keeps the federated methods and depends on it.

### Estimators

- `GES` and `XGES`, greedy equivalence search (Chickering, 2002) and extremely greedy equivalence search (Nazaret and Blei, 2024), on BDeu, BIC or Gaussian BIC, with required and forbidden adjacencies, a parent cap and the one-edge-faithfulness screen of fGES. `XGES(extended=False)` is XGES-0.
- `OrderSearch`: iterated local search over variable orders, scoring each order by the best network consistent with it and ending each local search with GES or XGES started from that network, so that arcs the order rules out can still be added.
- `FLOP`: the search over orders of Wienöbst, Henckel and Weichwald (2026), on BDeu.
- `HillClimbing`: hill climbing or tabu search over DAGs, with random restarts.
- `ExactSearch`: the network of highest score by dynamic programming over subsets (Silander and Myllymäki, 2006), or the best one under a parent limit by integer programming with SCIP (the `exact` extra), which needs at most 64 variables.
- All of them follow scikit-learn's parameter protocol without depending on it, have `dag_`, `cpdag_`, `adjacency_`, `score_`, `n_iter_` and `trace_` after `fit`, and score held-out rows by their log likelihood with `score(X)`.

### Functions and building blocks

- The functions behind the estimators on BDeu, each returning a `SearchResult(dag, score, n_iter, trace, info)`: `causalbase.order.order_search` and `flop`, `causalbase.search.hill_climbing` and `causalbase.exact.exact_search`. They take `random_state`, `max_iter`, `n_restarts`, `time_limit` and `n_jobs` with scikit-learn's meaning, and the order searches start by default from a topological order of the network GES learns on the same score.
- `causalbase.order.OrderScorer` (the best network consistent with an order, by an exact and incremental greedy climb per node), `InsertionSearch`, `IteratedLocalSearch` and `pair_polish` (parents that only help together).
- `ges(score, initial_graph=None, ...)` and `xges(...)` run either phase alone, from any starting graph, restricted to candidate pairs if given.

### Scores

- `BDeuScore(data, *, ess=1.0, expected_parents=1.0, prior="bernoulli", n_jobs=1)`. The default Bernoulli structure prior gives each possible parent the probability `expected_parents / (n_vars - 1)`; `prior="tetrad"` is Tetrad 7.6.5's prior, `k log p + (m - k) log(1 - p)` with `p = expected_parents / m` and `m = n_rows - 1`, with Tetrad's absolute values. Every search takes either prior, and `make_score("bdeu", data, prior=...)` builds both.
- `BICScore` and `GaussianBICScore`, and `log_likelihood(dag, train, test)`, the held-out likelihood behind `score(X)`.
- A compiled engine scores the families of the order searches, hill climbing, FLOP and exact search, with the same values as `BDeuScore`.

### Data, graphs and metrics

- `causalbase.data`: `DiscreteDataset` and `ContinuousDataset`, and one encoding shared by several tables (`as_discrete_sites`).
- `causalbase.graph`: `DAG`, `PDAG`, the CPDAG of a DAG, Meek's rules, moralization, triangulation, maximal cliques and treewidth.
- `causalbase.metrics`: SHD, SMHD, the precision and recall of edges and skeletons, and `graph_record`, everything worth storing about a learned network.
- `causalbase.io`: XMLBIF networks and forward sampling. `causalbase.datasets`: five networks of the Bayesian Network Repository with a sample of 5000 rows each.
- The base exception is `CausalBaseError`; fedcausal's `FedCausalError` is an alias of it.
