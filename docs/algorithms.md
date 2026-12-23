# Algorithms and options

What each estimator does, what its options change, and how it is made fast. The measurements behind the defaults are in [Benchmarks](benchmarks.md).

GES, GIES and XGES search the space of Markov equivalence classes and return a CPDAG. OrderSearch, FLOP, HillClimbing and ExactSearch search over variable orders or over DAGs and return one DAG; `cpdag_` is then the class of that DAG. RCD learns a linear model from continuous data through its higher-order cumulants, without a score. PC and CD-NOD use no score either: they remove the edges that conditional independence tests reject, and return a CPDAG. FCI works like PC but allows for variables that are not in the data, and returns a PAG.

The seven score-based estimators share one interface. Each takes the parameters of its score first (`criterion`, `ess`, `expected_parents`, `prior`, `penalty_discount`, `alpha_w`, `degree`) and `missing`, its own next and `n_jobs` last; learns with `fit(X, initial_graph=None, interventions=None)`; and keeps `dag_`, `cpdag_`, `score_`, `n_iter_`, `trace_` and `adjacency_`. Behind each there is a function of its subpackage that takes a score object and returns a `SearchResult`, with the network (`dag` and its class, `cpdag`), its `score`, `n_iter`, a `trace` of the best score over time and what else the search reports in `info`.

## Scores and structure priors

All the searches maximise a decomposable score, a sum of one term per node that depends on the node and its parents (a family). On categorical data the default is BDeu, the log marginal likelihood of the data under a Dirichlet prior of equivalent sample size `ess` spread uniformly over the cells of each family. `BICScore` is the penalised log likelihood. On continuous data, `GaussianBICScore` is the BIC of a linear Gaussian model, and `BGeScore` the Bayesian marginal likelihood of the same model under a normal-Wishart prior (Geiger and Heckerman, 1994, with the corrections of Kuipers, Moffa and Heckerman, 2014), the Gaussian counterpart of BDeu: Markov equivalent DAGs score the same. Both are computed from the covariance matrix.

On a table with both kinds of variable, `MixedBICScore` takes every variable as a block of columns and models all of them as one Gaussian. A category with `K` levels gives `K - 1` indicators, as in the degenerate Gaussian score of Andrews, Ramsey and Cooper ([2019](https://proceedings.mlr.press/v104/andrews19a.html)), and an amount gives its powers up to `degree`, as in the basis functions of Ramsey, Andrews and Spirtes ([2025](https://arxiv.org/abs/2510.04276)), so that parents act along curves and not only straight lines. The score of a node is the BIC of its block given those of its parents. It needs only the covariance of the columns, so it takes the time of a Gaussian score with that many variables, and Markov equivalent DAGs score the same. With `degree=1` and no categories it is `GaussianBICScore`. Being a Gaussian over indicators, it adds effects up on the scale of the probabilities; when a category changes the slope of an amount, or the effect on a category saturates, a large sample can show it as an extra edge.

BDs (Scutari, 2016), `criterion="bds"` or `BDeuScore(sparse=True)`, spreads the equivalent sample size of BDeu over the parent configurations that appear in the data only, instead of over all of them; with every configuration observed it is BDeu. It is not score-equivalent, since two DAGs of one equivalence class can leave different configurations unobserved, so a step of GES or XGES may claim a gain that the class does not have. If a climb comes back to a graph it has left, it goes on without Reverses, and if that happens again with Inserts and then Deletes alone, which cannot repeat a graph; XGES keeps a forced deletion by the score of the network it leads to, not by the gains claimed on the way. The check is made only for scores whose `score_equivalent` attribute is false, which are BDs and, by default, any score written on `FamilyScore`. The searches over DAGs and over orders score DAGs directly and need no such check.

| `criterion` | Score | Data | Parameters |
|---|---|---|---|
| `"bdeu"` | `BDeuScore` | Categorical | `ess`, the equivalent sample size; `prior` |
| `"bds"` | `BDeuScore(sparse=True)` | Categorical | As BDeu |
| `"bic"` | `BICScore` | Categorical | `penalty_discount` |
| `"gaussian_bic"` | `GaussianBICScore` | Continuous | `penalty_discount` |
| `"bge"` | `BGeScore` | Continuous | `ess` as `alpha_mu`, the equivalent sample size of the prior on the mean; `alpha_w` |
| `"mixed_bic"` | `MixedBICScore` | Both | `penalty_discount`; `degree`, the highest power of the amounts |

BGe's `alpha_w` is the degrees of freedom of the Wishart prior on the precision matrix, `n_vars + 2` by default as in bnlearn. The prior mean is the vector of sample means and the prior scale `t I` with `t = alpha_mu (alpha_w - n_vars - 1) / (alpha_mu + 1)`, which does not rescale with the data, so standardised columns give every variable the same prior.

A structure prior is added to each family. The default Bernoulli prior makes each of the `n_vars - 1` other variables a parent with probability `expected_parents / (n_vars - 1)`, so a family with `k` parents gains `k log(p / (1 - p))`. `prior="tetrad"` is the prior of Tetrad 7.6.5's BDeu, `k log p + (m - k) log(1 - p)` with `m = n_rows - 1`, which counts rows instead of variables and keeps the constant, so `score_` is the value Tetrad reports for the same network. With `expected_parents=None` the prior is uniform and the score is plain BDeu, BIC or BGe. The Bernoulli prior depends only on the number of edges, so BDeu and BGe stay score equivalent with it; Tetrad's prior is for BDeu only.

The prior is on by default because a search over many variables compares many possible parents for each node, and some improve the score by chance. With `expected_parents=1.0` every edge pays `log(n_vars - 2)` more, so the threshold grows with the number of candidates, the idea of the extended BIC (Chen and Chen, [2008](https://doi.org/10.1093/biomet/asn034)). In the [benchmarks](benchmarks.md#the-default-structure-prior) it takes XGES on `win95pts` with 5000 rows from an SHD of 91 to 16, and on Gaussian graphs of 100 variables with two edges per variable and 10,000 rows from 26 to 1. It costs some true edges with weak support, and there are data where the plain score ends closer to the truth, such as `diabetes`. A larger `expected_parents` weakens it, and `GridSearchCV` can choose the value on held-out rows. Without the prior, BDeu also joins variables that take one value in every row if the dataset declares other states for them, as the samples of `fetch_network` do, and the search may take hours; `fit` warns of it. A table has no such states, since its categories are the values that appear.

```python
from causalbase.scores import BDeuScore

score = BDeuScore(data, ess=1.0, expected_parents=1.0, prior="tetrad")
score.local_score(3, (0, 5))  # node 3 with parents 0 and 5
score.score_dag(dag)
```

The score objects cache the families they compute, so one object should serve a whole search; they are not safe to share between threads.

All the scores run on compiled kernels: the discrete ones share those that count, and the two Gaussian scores factor the parents' block of their matrix with a Cholesky decomposition that drops a parent the others already determine, so collinear data do not break them. A search reaches its score through two methods, `local_score` and `local_scores_add` (the families of a node with one parent more, in one batch), which every `FamilyScore` has, so a score of one's own works with every search too. `n_jobs`, in every score and estimator, is the number of threads of those kernels (-1 for every thread numba has), and no result depends on it.

## Missing values

A table with missing values is refused unless the estimator is told what to do with them. With `missing="em"`, every estimator but RCD learns from the values that are there. It takes them to be missing at random: whether a value is missing may depend on the values that are present in its row, but not on the missing one itself.

* **Amounts, and amounts with categories.** The Gaussian scores, BGe, the mixed score, Fisher's z and the mixed test need the mean and the covariance of the columns and nothing else, so these are estimated by expectation maximisation (Little and Rubin, 2019) and the search then runs as on complete data. The rows with the same gaps share one step, and the sample size that enters the penalties and the tests is the average number of rows that a pair of variables shares.
* **Categories, with a score.** Structural EM (Friedman, 1997) in its stochastic form: the gaps are filled with draws from the network learned last, the search learns from the filled table, and the two steps repeat until the class of the network stays, 20 times at most. The first draws come from the tree that explains the pairs of variables best (Chow and Liu, 1968). `score_` is then the score of the last filled table.
* **Categories, with a test.** Each test leaves out the rows that lack one of its variables.

On `alarm` with 5000 rows and a fifth of the values removed at random, the SHD of GES is 7 (11 with the whole table) and that of XGES 4, as with the whole table. Filling the gaps first with the mean or the most frequent level does much worse, as the [benchmarks](benchmarks.md#mixed-data-missing-values-and-latent-variables) show.

## Interventions

Some rows may come from experiments that set the value of a variable: a gene knocked out, a dose assigned, a machine switched off. In those rows the variable no longer depends on its causes, and its effects still depend on it, which tells one from the other. `fit` takes which variables each row set, in every estimator with a score:

```python
from causalbase import GIES

drugs = [None] * 400 + ["Mek"] * 400 + [["Akt", "S6"]] * 400  # one entry per row
model = GIES("gaussian_bic").fit(frame, interventions=drugs)
model.cpdag_, model.targets_
```

A matrix of booleans of the shape of the table, or a DataFrame with a column for each variable that was ever set, works too.

* **The score** of a variable given its parents is computed from the rows that did not set it (Cooper and Yoo, 1999), with the sample size of those rows. It makes no difference how the values were set or whether they varied. An intervention that only disturbs a variable, without fixing it, can be given the same way: its rows are left out for that variable alone.
* **The class** gets smaller. An experiment settles the direction of every edge between a variable that it set and one that it did not, and others follow from these. `cpdag_` holds the DAGs that agree with the learned one on all of them, its interventional essential graph, and `dag_to_cpdag(dag, targets)` is the same for a known DAG, which is what to compare with when measuring errors. It also tells which experiment to do next, as [Learn from experiments](auto_examples/12_interventions.rst) shows.
* **A variable that every row sets**, such as the treatment of a randomised trial, is left without causes.

The columns and rows are otherwise those of any other table: amounts, categories or both, with missing amounts or not. Missing categories, with structural EM, and Tetrad's prior are not available with interventions. `score(X, interventions=...)` leaves out how likely the values set are, and `Bootstrap.fit(X, interventions=...)` resamples each experiment on its own.

GIES was published for interventions, and Chen and Markham ([2026](https://proceedings.mlr.press/v343/chen26a.html)) take FLOP to them with the same kind of score (I-FLOP). XGES was published for observations only. LGIES, of Ejaz and Bareinboim ([2025](https://arxiv.org/abs/2506.22331)), takes from it the order of the operators, deletions before insertions, and inserts edges with more care; running the whole of XGES, with its forced deletions, on this score and these classes is a combination of causalbase. On simulated Gaussian networks it learns better networks than GIES (see the [benchmarks](benchmarks.md#data-from-interventions)), but no guarantee has been proved for it.

If the experiments are known but not what they act on, [CD-NOD](#cdnod) finds the variables that change between them. For the size of an effect, give `total_effect` the rows in which nothing was set, or at most the cause.

## Background knowledge

What is known of the graph before seeing the data goes into a `Knowledge`, which every estimator takes as `knowledge`, and what they learn agrees with it. Variables go by name or by column index.

```python
from causalbase import GES, Knowledge

knowledge = Knowledge(
    tiers=[["age", "sex"], ["smoking", "diet"], ["cancer"]],
    required_arcs=[("smoking", "cancer")],
    forbidden_arcs=[("diet", "smoking")],
)
GES(knowledge=knowledge).fit(frame)
```

| Parameter | What it says |
|---|---|
| `required`, `forbidden` | Pairs that are adjacent, or that are not, whatever the direction. |
| `required_arcs`, `forbidden_arcs` | Arcs `(cause, effect)` that are in the graph, or that are not. |
| `tiers` | Groups of variables in the order they happen: no arc goes from a group to an earlier one. A mapping from each variable to its moment works too, as in `tiers={"age": 0, "cancer": 2}`. Variables in no group are free, and arcs within a group are allowed. |
| `roots` | Variables without causes, such as an assigned treatment. |
| `leaves` | Variables without effects. |

Knowledge that contradicts itself (a pair required and forbidden, required arcs that make a cycle) is refused with the reason before the search starts.

The class of graphs that a search returns gets smaller too. Two DAGs that the data cannot tell apart may differ in an edge whose direction is known, so `cpdag_` holds the DAGs of the class that agree with the knowledge: the known directions, and those that follow from them by Meek's four rules. An edge it leaves undirected appears in both directions among those DAGs. `knowledge.class_of(true_dag)` is the same for a known DAG, which is what to compare `cpdag_` with when measuring errors.

How each estimator applies it:

* **GES and XGES** apply an operator only if some DAG of the class it leads to agrees with the knowledge. Both therefore move through classes that hold at least one possible DAG, as Larsen, Ekstrøm and Petersen ([2025](https://arxiv.org/abs/2502.06232)) do for tiers.
* **OrderSearch and FLOP** search only the orders that some DAG that agrees can have, and give each variable its required parents and no forbidden one.
* **HillClimbing** discards the moves that would break it.
* **ExactSearch** scores only the parent sets allowed, so it returns the best of the networks that agree. Tiers make it faster, since most sets need not be scored.
* **PC and CDNOD** never test a required pair, condition only on variables that may be parents of one of the two ends, and orient the known edges before the colliders. With a sample this means fewer tests, and it may keep edges that a test given a later variable would have removed.
* **FCI** takes only the order in time: tiers, roots and leaves. An arrowhead goes at the later end of each edge, and no pair is tested given what comes after both. Required and forbidden edges are refused, since an edge of a PAG need not be an arc.
* **RCD** takes as the next source only a variable whose known causes are already in the order, and estimates coefficients for the allowed arcs only; the required ones are not penalised.

How much it helps depends on how much the data leave open. Below, the SHD between the learned class and the true one, without knowledge and with the variables split into four tiers of equal size that follow the true network, on one sample of 5000 rows each:

| Data | GES | XGES | HillClimbing | PC |
|---|---:|---:|---:|---:|
| Gaussian, 50 variables | 51 → 13 | 0 → 0 | 79 → 15 | 62 → 32 |
| Gaussian, 100 variables | 87 → 11 | 0 → 0 | 141 → 54 | 50 → 37 |
| `alarm` | 4 → 2 | 2 → 2 | 21 → 17 | 4 → 3 |
| `win95pts` | 37 → 29 | 12 → 14 | 47 → 31 | 72 → 51 |
| `andes` | 51 → 51 | 51 → 51 | 51 → 51 | 188 → 160 |

With tiers more edges have a direction, so more can be wrong: that is the case of XGES on `win95pts`, which joins the same variables both times. The order searches also have fewer orders to visit, and `OrderSearch` takes from a third to a half of the time on these data. A short search can end lower than without tiers, since it has fewer ways out of a local optimum; more iterations help.

## GES

Greedy Equivalence Search (Chickering, 2002) moves between Markov equivalence classes. A forward phase applies the Insert that most improves the score until none does; a backward phase does the same with Delete. The result is a CPDAG: directed edges are compelled, undirected ones are those the data cannot orient.

```python
GES(
    criterion="bdeu",
    ess=1.0,
    expected_parents=1.0,
    prior="bernoulli",
    penalty_discount=1.0,
    alpha_w=None,
    degree=3,
    missing="error",
    max_parents=None,
    max_t_size=None,
    required=None,
    forbidden=None,
    one_edge_faithfulness=False,
    n_jobs=1,
    knowledge=None,
)
```

| Option | Default | What it does |
|---|---|---|
| `criterion` | `"bdeu"` | The score. `"bdeu"`, `"bds"` and `"bic"` take categorical data; `"gaussian_bic"` and `"bge"` take continuous data and score a linear Gaussian model from its covariance matrix; `"mixed_bic"` takes both. |
| `ess` | `1.0` | Equivalent sample size of the BDeu score, or of BGe's prior on the mean. Larger values favour denser graphs. |
| `expected_parents` | `1.0` | Structure prior, added to any criterion: each of the `m = n_vars - 1` possible parents of a node is present with probability `expected_parents / m`, capped at one half. `None` is the uniform prior, the plain score. |
| `prior` | `"bernoulli"` | Which structure prior. `"tetrad"`, for BDeu and BDs only, is Tetrad 7.6.5's, `k log p + (m - k) log(1 - p)` with `p = expected_parents / m` and `m = n_rows - 1`: the same Bernoulli prior with the number of rows in place of the number of variables, so `score_` is Tetrad's value. GES searches it through the Bernoulli BDeu with that `p`, which ranks the families of a node the same way. |
| `penalty_discount` | `1.0` | Multiplier of the penalty of the BIC scores, `log(n) / 2` per free parameter. |
| `alpha_w` | `None` | Degrees of freedom of BGe's Wishart prior; `None` is `n_vars + 2`. |
| `degree` | `3` | Highest power of the amounts in `"mixed_bic"`; 1 sees linear relations only. |
| `missing` | `"error"` | Missing values are refused; `"em"` learns from the values that are there. See [Missing values](#missing-values). |
| `max_parents` | `None` | Most parents an Insert may give a node. |
| `max_t_size` | `None` | Largest set of neighbours an Insert orients into its head. `None` tries every set that can be valid, as Chickering defines the operator. |
| `one_edge_faithfulness` | `False` | Join two variables only if the score finds them dependent on their own, as fGES does (Ramsey et al., 2017). |
| `turning` | `False` | Add a third phase that turns edges around, and repeat the three until none improves the score. It is on in [GIES](#gies). |
| `n_jobs` | `1` | Threads of the score's compiled kernels, -1 for all; the result does not depend on it. |
| `knowledge` | `None` | What is known of the graph beforehand; see [Background knowledge](#background-knowledge). |

**The subsets of an Insert.** An Insert orients into its head a set `T` of the head's undirected neighbours, and it is valid only if `T`, together with the neighbours the new parent already shares with the head, forms a clique. The search therefore grows `T` one node at a time and drops any set that stops being a clique, together with all its supersets, so the uncapped scan, which is the operator as Chickering defines it, costs about what a cap of two costs on every benchmark network and learns the same structures. A cap still bounds the work when the neighbours of a node form a large clique.

**One-edge faithfulness.** fGES speeds GES up by never joining two variables that the score finds independent on their own, a check made once, before the search. On continuous data from sparse graphs this pays: over 1000 variables with one edge per variable on average it is five times faster and closer to the truth. On the discrete benchmark networks it saves no time and loses edges whose dependence only shows given other parents (`link` goes from an SHD of 679 to 816), so it is off by default.

**Less greedy insertions.** The rule of LGES (Ejaz and Bareinboim, 2025), which joins no pair of variables with a valid Insert that lowers the score, is not an option: with the default structure prior it brings no steady gain on continuous data, and it loses edges on discrete data with few rows. The [benchmarks](benchmarks.md#the-insertions-of-lges) have the comparison.

`fit(X, initial_graph=dag)` starts the search from a DAG, or from the class of a PDAG, instead of the empty graph; every estimator takes it, the order searches as the first order.

**Model selection.** `score(X)` is the mean log likelihood per row of held-out data under the learned DAG, its parameters learned from the training rows: the Bayesian predictive likelihood with a BDeu prior of equivalent sample size `ess` on categorical data, which is the same for every DAG of the equivalence class, and the maximum-likelihood linear Gaussian model on continuous data (over the blocks of columns, on mixed data). scikit-learn's parameter searches use it, so `GridSearchCV(GES(), {"expected_parents": [0.5, 1, 2]}).fit(frame)` picks the prior on held-out rows. `causalbase.scores.log_likelihood(dag, train, test)` is the same number for any DAG.

**Background knowledge.** `GES(knowledge=...)` takes a `Knowledge`, as every estimator does; see [Background knowledge](#background-knowledge). `required` and `forbidden` are a shorthand for its pairs without a direction. The functional form, `causalbase.search.ges(score, initial_graph=None, ...)`, also takes `candidates`, a set of ordered pairs to restrict the search to, and runs either phase alone.

### How it is made fast

* **Scoring.** The families an Insert compares share their parents, so the rows are grouped once by the configuration of those parents, and each candidate parent is then counted within the groups, without sorting: with bitsets of its values when the groups are few, in one pass over the rows otherwise. The terms of the score are read from a table by count and summed exactly, so a family scores the same, bit for bit, whether it is counted in a batch or alone, and whichever way it is counted. The Gaussian scores factor the shared parents once and score each candidate from the factor, with two inner products. Every score is kept in hash tables that the compiled search reads, and the search leaves compiled code only to ask for the families they lack.
* **Evaluating operators.** Operators are evaluated a child at a time. Every candidate parent with the same neighbours in common with the child shares its candidate subsets, so one traversal of the graph decides the path condition for all of them. The subsets are grown as cliques, so the ones that cannot be valid are never visited, and a restriction to candidate pairs (the screen of `one_edge_faithfulness`, say) removes the other parents before anything is counted.
* **Re-scoring.** After a step only the children whose neighbourhood changed, or one of whose undirected neighbours did, are re-scored. Validity also depends on paths elsewhere in the graph, so the best operator is re-checked before it is applied, and when nothing improves every child is re-scored once more before the phase stops. Each phase therefore ends where no operator of its own kind improves the score: no Insert after the forward phase, no Delete after the backward one. An Insert may improve again once the backward phase has removed edges; XGES, below, is the search that ends where no operator of any kind does.
* **Completion.** After each step the graph is completed to its CPDAG with a Dor-Tarsi extension and Chickering's (1995) edge labelling, both over neighbour and parent lists, and only the pairs whose marks changed are written back.

## GIES

Greedy Interventional Equivalence Search (Hauser and Bühlmann, 2012) is GES with a third phase, in which edges are turned around while that improves the score, and the three phases are repeated until none changes the graph. It was made for data with [interventions](#interventions), where the two phases of GES stop early more often, and it is the default choice for them when time matters: it takes little more than GES. XGES takes interventions as well and usually ends at a better network.

`GIES` takes the options of `GES` with `turning=True`, and without interventions it is GES with that third phase. The function behind it is `causalbase.search.ges(score, turning=True)`.

## XGES

Extremely Greedy Equivalence Search (Nazaret and Blei, 2024) moves through the same space as GES with the same score and the same operators, plus a Reverse, which turns a directed edge round. What changes is the order. GES adds edges until none helps and only then removes them, so an edge added early, when the graph was still empty, can keep out the edges that would have explained the data better, and the backward phase cannot undo that. XGES-0 applies at every step the best Delete that improves the score; if there is none, the best Reverse; and only then the best Insert. XGES then forces out each edge of that result in turn, bars the search from putting it back in the same direction, runs XGES-0 again from there, and keeps the result if it scores higher, until no forced deletion pays.

```python
XGES(
    criterion="bdeu",
    ess=1.0,
    expected_parents=1.0,
    prior="bernoulli",
    penalty_discount=1.0,
    alpha_w=None,
    degree=3,
    missing="error",
    max_parents=None,
    max_t_size=None,
    required=None,
    forbidden=None,
    one_edge_faithfulness=False,
    extended=True,
    n_jobs=1,
    knowledge=None,
)
```

The options are those of `GES`; `extended=False` runs XGES-0 alone. Both keep GES's guarantee: with a consistent score and enough data, they return the true equivalence class.

XGES-0 takes up to a fifth more time than GES on the discrete networks and up to two thirds more on continuous data, since every step re-scores the Deletes and Reverses of the children it touches as well as the Inserts; XGES takes from 2 to 8 times as long as GES on the discrete networks, and more on dense continuous graphs, where GES is fastest. On continuous data from random graphs XGES is much closer to the truth than GES, so it is the one to start from there. On the discrete networks XGES-0 gains on `alarm`, `win95pts` and `munin`, loses on `link` and stays close to GES elsewhere, and XGES gains most on `insurance`, `win95pts`, `link` and `munin` but loses on `pathfinder`, where a higher BDeu score goes with a structure further from the true one. The figures are in [Benchmarks](benchmarks.md).

A forced deletion starts from what it changed, since the rest of the graph is already at XGES-0's optimum, and an Insert or Reverse can only become valid where the deletion cut a path, so each trial re-scores the children from which a changed node can be reached instead of every child. An accepted trial is followed by a full XGES-0 pass. As in the authors' code, a bar stays once its deletion is accepted (their paper lifts it after the trial); because a bar can then hold back an improving operator, the search ends with XGES-0 free of bars and starts over if that improves, so the result is a local optimum for Delete, Reverse and Insert alike.

## OrderSearch

A variable order fixes, for every node, the set of variables that may be its parents: those before it. Given an order, the nodes no longer constrain each other, so the best network consistent with it is found node by node, and the search moves through orders instead of through graphs, where every move must keep the graph acyclic. `OrderSearch` is an iterated local search over orders whose local searches end with GES or XGES.

```python
OrderSearch(
    criterion="bdeu",
    ess=1.0,
    expected_parents=1.0,
    prior="bernoulli",
    penalty_discount=1.0,
    alpha_w=None,
    degree=3,
    missing="error",
    n_restarts=2,
    polish="xges",
    n_pair_candidates=0,
    init="ges",
    max_iter=None,
    time_limit=60.0,
    random_state=None,
    n_jobs=1,
    knowledge=None,
)
```

**Scoring an order.** For each node, `OrderScorer` climbs greedily among the node's predecessors, adding or removing the parent of largest gain while the gain is positive, as in MCTS-BN. The climb is deterministic, so its result depends only on the predecessor set, and when that set changes the scorer replays the stored path instead of climbing again: a candidate that was never chosen can be removed without changing anything, and a new one changes the path only if it beats a step that was taken. The answer is the one a climb from scratch gives. With `n_restarts`, each node climbs again without the first parent the previous climb chose, and keeps the best family.

**The local search.** A move takes one variable and reinserts it at the position of the order that scores best, the neighbourhood of OBS and BOSS. All positions are scored in one sweep in which the variable jumps over its neighbours one at a time; a jump changes only the two nodes involved, and most jumps provably change neither, so the scorer is asked only about the rest. The search moves until no reinsertion improves the order. Then XGES (or GES, with `polish="ges"`) starts from the order's network and adds the arcs the order rules out, which several coordinated reinsertions would otherwise be needed to reach.

**The iterated search.** It starts from a topological order of the network GES (or XGES, `init="xges"`) learns on the same score; that first network is learned before `time_limit` starts counting. Each iteration kicks the best network found so far, half the time to a random topological order of it and otherwise to that order with `ceil(ln p)` random transpositions, runs a local search from there, and moves to the result if it scores at least as well, so plateaus are crossed. `max_iter` counts kicks; at least one of `max_iter` and `time_limit` must be set. With an integer `random_state` and `max_iter` alone the result is reproducible.

**Parents that only help together.** A greedy climb adds one parent at a time, so it never finds a family whose parents have no effect on their own, such as a noisy XOR. With `n_pair_candidates=k`, each local search also tries, for every node where no single parent helps, the best pair among the `k` candidates of largest single gain (`causalbase.order.pair_polish`), keeping the graph acyclic.

## FLOP

FLOP (Wienöbst, Henckel and Weichwald, 2026) is another search over orders, here on any of the scores, BDeu by default, where the original uses the Gaussian BIC. It differs from `OrderSearch` in the scorer and the moves. For each node it runs a non-greedy grow-shrink, warm-started from the node's previous parents: candidates are visited in random order and any that improves is added, then any parent whose removal improves is removed. Its local search reinserts every variable at its best position, visiting them in their current order, and its iterated search kicks the best order with `round(ln p)` random swaps, rebuilds the parent sets from scratch, and moves only to a strictly better order. It does not end its local searches with GES. With the Gaussian scores the whole search runs in compiled code.

```python
FLOP(
    criterion="bdeu",
    ess=1.0,
    expected_parents=1.0,
    prior="bernoulli",
    penalty_discount=1.0,
    alpha_w=None,
    degree=3,
    missing="error",
    init="ges",
    max_iter=None,
    time_limit=60.0,
    random_state=None,
    n_jobs=1,
    knowledge=None,
)
```

The implementation follows `flopsearch` 0.3.0. `n_iter_` counts kicks, and the function behind it, `causalbase.order.flop`, also returns the best order and the parent sets in `info`.

## HillClimbing

The classic score-based search over DAGs, as bnlearn's `hc` and `tabu`. From the empty graph, or from `initial_graph` in `causalbase.search.hill_climbing`, it applies the valid addition, deletion or reversal of an arc with the largest gain until none improves. Ties go to the move with the smallest index, so the search is deterministic. A move changes at most two families, so only their gains are scored again.

```python
HillClimbing(
    criterion="bdeu",
    ess=1.0,
    expected_parents=1.0,
    prior="bernoulli",
    penalty_discount=1.0,
    alpha_w=None,
    degree=3,
    missing="error",
    tabu_length=0,
    max_tabu_moves=0,
    n_restarts=0,
    perturbation=1,
    time_limit=None,
    random_state=None,
    n_jobs=1,
    knowledge=None,
)
```

| Option | Default | What it does |
|---|---|---|
| `tabu_length` | `0` | With a positive value, tabu search: the best move whose DAG is not among the last `tabu_length` visited is applied even if it loses score. |
| `max_tabu_moves` | `0` | Tabu search stops after this many moves without improving its best DAG. |
| `n_restarts` | `0` | Climbs after the first, each from the best DAG so far perturbed by `perturbation` random moves. |
| `time_limit` | `None` | Seconds for the whole run. |

A hill climb over DAGs stops at the first network no single arc change improves, which on the bundled networks is often well below what GES reaches; tabu search and restarts close part of the gap (see [Benchmarks](benchmarks.md)).

## ExactSearch

The network of highest score, found by dynamic programming over subsets of variables (Silander and Myllymäki, 2006). For every node the score of every possible parent set is computed, and a set is kept only if it beats all its subsets. The best network over a set `W` of variables is then the best, over the variable `v` of `W` that comes last, of the best network over `W - v` plus the best parent set of `v` inside `W - v`. Most of the time goes into scoring the `2^(p-1)` parent sets of each node, and the search skips the supersets of a set that a bound on the score proves cannot be useful.

```python
ExactSearch(
    criterion="bdeu",
    ess=1.0,
    expected_parents=1.0,
    prior="bernoulli",
    penalty_discount=1.0,
    alpha_w=None,
    degree=3,
    missing="error",
    max_parents=None,
    time_limit=None,
    n_jobs=1,
    knowledge=None,
)
```

Time and memory grow as `p 2^p`, and compiled kernels walk the parent sets of every score on `n_jobs` threads. For BDeu and the discrete BIC they count the rows of each set: the 20 variables of `child` take about a quarter of an hour on one thread of the machine of the [benchmarks](benchmarks.md), most of it scoring parent sets, and 27 variables need about 6 GB of memory. The counts are 16-bit, so data of 32768 rows or more, or with more than 255 levels, goes through the score's own batches instead, more slowly. The Gaussian scores move from a set to its extension by one elimination step on their matrix, which costs about a tenth of a microsecond per set: 20 variables take a second or two. A score of one's own is walked in Python, one batch of extensions per set.

Each score prunes with a bound of its own. On BDeu, every factor of the marginal likelihood written as a Polya urn is at most 1, which bounds a superset by its number of non-empty cells. On the discrete BIC, the log likelihood is at most 0, so the penalty of one more parent alone bounds every superset (de Campos and Ji, 2011). On the Gaussian BIC, no family of a node is more likely than the one with every other variable as a parent, so that likelihood, less the penalty, bounds them. BGe has no bound here, since its marginal likelihood carries no penalty term to compare with, so every parent set is scored; the result is still the optimum.

With `max_parents`, the search is an integer program in the style of GOBNILP (Cussens, 2011; Bartlett and Cussens, 2017), solved with SCIP through PySCIPOpt (`pip install "causalbase[exact]"`): one binary variable per candidate parent set of at most `max_parents` variables, exactly one chosen per node, and acyclicity imposed by cluster constraints, added when a solution violates them. SCIP starts from the best network consistent with the order GES learns. The result is optimal among the DAGs whose families have at most `max_parents` parents, and the global optimum only if no larger family would have been a candidate, which is not checked. Parent sets are 64-bit masks, so this search takes at most 64 variables. With `time_limit` it returns the best network SCIP found in time, and the function behind it, `causalbase.exact.exact_search`, says in `info["status"]` whether it was proved optimal.

## RCD

Unlike the searches above, `RCD` scores no graph. It assumes a linear structural equation model `x = Bx + e` with `B` acyclic and non-Gaussian noise, which makes the causal order identifiable, and reads that order off the third- and fourth-order cumulants of the data. Under Gaussian noise every DAG of a Markov equivalence class fits the data equally well and no method of this kind can recover the order, so such data are better left to `GES(criterion="gaussian_bic")`.

```python
RCD(method="exact", order=4, pruning="adaptive_lasso", lambda_selection="fixed", knowledge=None)
```

The data are reduced to moment sums about the column means, and from them to unbiased cumulant estimates (the k-statistics). For a pair of variables, a tau discriminator measures how much their joint cumulants depart from what they would be if the first were a cause of the second; summed over the other variables, the smallest total marks the most exogenous variable, the source. `order=4` uses the fourth-order discriminator, which needs excess kurtosis in the noise, and `order=3` the third-order one, which needs skew. What follows each source is what `method` sets:

| `method` | After each source | Passes over the data |
|---|---|---|
| `"exact"` (default) | Removes it from the data, `x_j -= beta_j * x_s`, and computes the cumulants again | `p - 1` |
| `"sort"` | Nothing: the order is a single sort by the tau row sums | 1 |
| `"deflation"` | Removes it from the cumulants with the OLS coefficients `cov[j, s] / var[s]`, and looks for the next source among the rest | 1 |
| `"ratio"` | Removes it from the cumulants with cumulant-ratio coefficients, as FedISHC does | 1 |

Two published methods are settings of this one. HC-LiNGAM (Chen et al., 2025) is `RCD(method="sort")` and HC, from the same paper, `RCD(method="exact")`; both give the orders and coefficients of the original implementation, which `tests/lingam/test_reference_implementation.py` checks. Deflating the cumulants is exact in the population limit. On a sample, each step works on statistics that earlier steps already deflated, so an error made early carries into every later step; `"exact"` avoids that drift at the price of a pass over the data per variable, which matters most with few variables or noise close to Gaussian, where the tau signal is weak to begin with. On simulated linear models with 20 variables, 2000 rows and five noise distributions, `"exact"` recovers the most ancestor pairs and edges, followed by `"sort"` and then `"deflation"`, so `"exact"` is the default; `"sort"` is the best choice when the data can be read only once.

Once the order is fixed, each variable is regressed on the ones before it, from the covariance alone. `pruning="adaptive_lasso"` (Zou, 2006) sets the coefficients of absent edges to zero, with the penalty fixed at 0.01 times the mean variance of the predecessors (`lambda_selection="fixed"`, the default, which gave slightly more accurate edges in the same simulations) or chosen by BIC over a grid of 20 (`"bic"`); `pruning=None` is ordinary least squares, which keeps every predecessor as a parent, so `dag_` is then complete. The fitted model has `causal_order_`, `coef_` (with `coef_[child, parent]` the coefficient of `parent` in `child`'s equation), `dag_` and `adjacency_`.

The functions behind the estimator work on the statistics, so data that do not fit in memory can be read in chunks:

```python
from causalbase.lingam import cumulants_from_sums, moment_sums, rcd

stats = cumulants_from_sums([moment_sums(chunk) for chunk in chunks])
result = rcd(stats)  # method="sort", the best of the one-pass methods
result.causal_order, result.coef, result.to_dag(threshold=0.1)
```

The moment sums of each chunk are taken about the chunk's own mean and moved exactly to the pooled mean when they are merged, so they keep their precision wherever the data are located and the result is the same as for the whole table. `rcd_exact(x)` runs the exact method on a table, and `exact_order(first, deflate)` runs its search with the deflation left to the caller, which is how `fedcausal` runs FedRCD over sites that keep their data.

## PC

`PC` is the constraint-based counterpart of GES (Spirtes, Glymour and Scheines, 2000). It starts from the complete graph and removes the edge between two variables as soon as a conditional independence test finds them independent given some set of their neighbours; the sets are tried by levels, all those of size 0, then of size 1, and so on while some variable has enough neighbours. The unshielded triples `x - y - z` (with `x` and `z` apart) whose middle node is not among the sets that separated the ends become colliders `x -> y <- z`, and Meek's rules orient what follows from them. Under faithfulness and with correct tests the result is the CPDAG of the true DAG, the same class GES returns.

```python
PC(
    alpha=0.05,
    test="fisherz",
    max_cond_size=None,
    n_jobs=1,
    degree=3,
    missing="error",
    knowledge=None,
)
```

| `test` | Test | Data |
|---|---|---|
| `"fisherz"` (default) | `FisherZ`: Fisher's z of the partial correlation, against the standard normal | Continuous |
| `"chisq"` | `ChiSquare`: Pearson's chi-square, summed over the configurations of the conditioning set | Discrete |
| `"gsq"` | `GSquare`: the G-test (likelihood ratio), likewise | Discrete |
| `"mixed"` | `MixedTest`: a likelihood ratio between blocks of columns, those of `MixedBICScore` | Both |

`alpha` is the significance level: a pair is independent when the p-value exceeds it, so a smaller `alpha` removes fewer edges. `max_cond_size` caps the levels, which bounds the number of tests at the price of extra edges. The tests of a level grow with the binomial coefficient of a variable's neighbours, so a variable that the tests keep adjacent to many others makes PC slow whatever the implementation: on `pathfinder`, whose hub has 62 states and keeps some seventy neighbours, the fourth level alone takes 23 million tests, and `pigs` needs 27 million at the fifth.

The skeleton is PC-stable (Colombo and Maathuis, 2014): the neighbours of each variable are read at the start of each level and the edges found independent are removed together at its end, so the skeleton does not depend on the order of the columns. At each level every subset is tested, from both ends of the edge, and the nodes of all the subsets that separated the pair are kept (`separating_nodes` of the result); a triple is a collider only when its middle node is in none of them. With a perfect test this is the usual rule, since a non-collider lies in every set that separates the ends of its triple and a collider in none. On a sample, two colliders can claim the same edge in opposite directions; the first one oriented keeps it, visiting the triples by middle node and then by ends. These are the choices of causal-learn's `pc` with its defaults (`stable=True`, `uc_rule=0`, `uc_priority=2`), so the two return the same graph on the same tests, which `tests/constraint/test_causallearn.py` checks on 60 problems. They differ only where causal-learn's graph has a directed cycle, which a sample can bring about in two ways: its check for cycles in Meek's rules keeps an incomplete set of ancestors and lets some through, and it does not check the colliders at all, though three of them can orient the sides of a square that a fourth would close. causalbase skips a collider or a rule that would close a cycle with the edges already directed, and so never returns one.

Fisher's z drops a conditioning variable that the others determine, from the partial correlation and from the count `|S|` in `sqrt(n - |S| - 3)`, so collinear data do not break it, and returns a p-value of 1 when the sample is too small to say anything (`n - |S| - 3 <= 0`) or a variable is constant. The discrete tests count only the configurations of the conditioning set that occur in the data. Each contributes `(r - 1)(c - 1)` degrees of freedom, with `r` and `c` the levels of the two variables seen in it, since an empty row or column of its table has no expected count to compare with; when no freedom is left, the p-value is 1.

The mixed test compares each variable with the powers, or the levels, of the other and keeps the smaller of the two p-values, doubled. It conditions on more powers than it tests, up to `2 * degree + 1`, because what a cubic leaves of a curved effect of the conditioning set passes for a dependence between the two variables when the sample is large.

The tests are objects with a `pvalue(x, y, cond)` method, and `pc` takes any of them, as the score-based searches take any score:

```python
from causalbase.constraint import DSeparation, FisherZ, pc

result = pc(FisherZ(data), alpha=0.01)
result.cpdag, result.sepsets, result.n_tests
pc(DSeparation(true_dag)).cpdag  # the oracle: the CPDAG of true_dag
```

`DSeparation` answers from a known DAG, which separates the algorithm from the noise of a sample; a test of one's own subclasses `CITest` and implements `test`.

### How it is made fast

The built-in tests run a whole level of the skeleton search in compiled code, with no call back to Python per test. The pairs of a level are spread over `n_jobs` threads, a few at a time since their cost varies widely, and each writes its outcome to a slot of its own, so the result is the same whatever the number of threads; edges are removed only once the level is done, as PC-stable requires anyway. Within a pair, the conditioning sets are visited in lexicographic order, in which consecutive sets share a prefix, and what the prefix fixes is kept: the rows of the Cholesky factor of the correlation block for Fisher's z, which works from the correlation matrix computed once, and the configuration index of every row for the discrete tests, which only add the variables that changed. The discrete tests count into a table indexed by configuration when it is small, and otherwise number the configurations that occur, through a lookup table that never needs clearing or, when there are too many to index, by sorting the rows. A pair is tested from both ends, and the upper end skips the sets made only of neighbours of the lower end, which the lower end tests: on `alarm` this saves about a third of the tests, and the results are those of testing every set from both ends.

## CDNOD

CD-NOD (Huang et al., JMLR 2020) learns from data whose causal mechanisms change between domains, sites, hospitals or over time. It adds a context variable C, the index of the domain or of the time, which stands for the unobserved factors that change, and runs PC over the variables and C together. A variable that stays dependent on C given every set of the others has a mechanism that changes with C, and keeps an edge to it; these are `changing_`. Nothing causes the context, so every edge at C is oriented out of it, and the changes orient edges that PC alone cannot: for `C -> x - y` with C and `y` apart, `x -> y` if `x` separates C from `y`, and `C -> x <- y` otherwise (the generalisation of invariance in the paper). Colliders and Meek's rules then orient the rest, as in PC.

```python
from causalbase import CDNOD

model = CDNOD(alpha=0.05, test="fisherz").fit(X, c)  # c: the domain of each row
model.changing_  # the variables whose mechanisms change with C
model.cpdag_  # the graph over the variables of X
model.augmented_cpdag_  # the same with C, its last node
```

`c` is an array with one value per row, or the name or position of a column of `X`, which is then taken out of the variables. The test runs on C as on any other variable. With the discrete tests each value of C is a level. With Fisher's z C is read as a number, so the test sees changes that are linear in it, which is any change when there are two domains; with several domains whose changes do not follow their numbering, a discrete test, or one variable per domain, suits it better. `cdnod(test, context=-1)` is the function behind the estimator, on a test whose data hold C as a column.

The paper's third step, which orients the edges between two changing variables by the independence of their changes, needs kernel embeddings of the changing mechanisms and is not implemented (nor is it in causal-learn); those edges are oriented by the rules above only. As with PC, `tests/constraint/test_causallearn.py` checks that causal-learn's `cdnod` returns the same graph on the same problems, and the d-separation oracle that CD-NOD returns the class of the augmented DAG with every edge at C directed out of it.

## FCI

PC, GES and the rest take every common cause of two variables to be in the data. When one is not, the two variables stay dependent whatever is held fixed, and those estimators draw an arc between them. FCI (Spirtes, Meek and Richardson, 1995; Zhang, 2008) learns a partial ancestral graph (PAG), whose edges tell these cases apart.

| Edge | What it says |
|---|---|
| `a --> b` | `a` causes `b`, perhaps through other variables. |
| `a <-> b` | Neither causes the other: a latent variable causes both. |
| `a o-> b` | `b` does not cause `a`. Either `a` causes `b`, a latent variable causes both, or both things happen. |
| `a o-o b` | They depend on each other whatever is held fixed, and the data do not tell why. |

```python
from causalbase import FCI

model = FCI(alpha=0.01, test="fisherz").fit(frame)
model.pag_.edges()  # [(0, 'o->', 1), (1, '<->', 2), ...]
model.pag_.causes(1, 2)  # True, False, or None when the data do not tell
```

It takes the options of `PC`, tests and `missing` included, and `max_dsep_size`. The skeleton starts like PC's. Two variables that are not adjacent in the true graph may, with latent variables, be separated only by sets that go beyond their neighbours, so after orienting the colliders FCI tests each remaining edge again given the subsets of its possible separating set (Possible-D-SEP). Only the variables of the same biconnected component as the edge can be in it, which leaves out most of them on sparse graphs (Colombo et al., 2012). The marks then come from the colliders and from Zhang's rules R1 to R4 and R8 to R10, which with correct tests find every mark that the independences settle. Rules R5 to R7 serve only for selection bias, which is not allowed for: the data must not be selected by a consequence of the variables, as when only the patients admitted to a hospital are recorded.

`dag_to_pag(dag, latent)` gives the PAG of a DAG some of whose nodes are not observed, which is what to compare with when the true graph is known. `shd`, `compare_edges` and `plot_graph` take PAGs, and `fci(test, alpha)` is the function behind the estimator; `DSeparation(dag, latent=[...])` is the oracle to try it with.

The number of those subsets grows fast, so `max_dsep_size` bounds them, at 3 by default, and `None` tries them all. On linear Gaussian samples with 50 variables, a tenth as many latent ones and 10,000 rows, the SHD to the true PAG is 38.7 without the second search, 36.5 with sets of up to 3, and 37.1 with sets as large as the largest one that separated a pair in the first search, which takes thirty times longer. With tests that never err, a pair that only a larger set separates would keep its edge.

Asking for less has a price: where every common cause is in the data, FCI leaves circles where PC draws arcs.

## Bootstrap

A search returns one graph and does not say which of its edges a slightly different sample would have kept. `Bootstrap` fits any estimator to resamples of the rows and counts, for each pair of variables, the graphs in which they are adjacent, and in how many of those the edge has each direction.

```python
Bootstrap(
    estimator,
    n_resamples=100,
    sample_size=1.0,
    replace=True,
    threshold=0.5,
    n_jobs=1,
    random_state=None,
)
```

`edges_` lists the edges with their frequencies, `edge_frequencies_` and `arrow_frequencies_` have them as matrices, and `graph_` keeps the edges at least as frequent as `threshold`; `graph(threshold)` gives the graph for another threshold without learning again. An edge takes a direction there when more than half of the graphs that have it agree on one, so the result summarises the graphs and need not be an equivalence class.

Resamples drawn with replacement repeat rows, which scores and tests take for new evidence, so some edges come back often that the data do not support. `replace=False` with `sample_size=0.5` learns from halves of the data instead, which usually brings back fewer false edges and misses more of the weak true ones. The threshold matters at least as much. GES adds false edges on continuous data, and most of them come and go between resamples: with 100 linear Gaussian variables, 2000 rows and 50 resamples, the SHD to the true class is 80 for GES on the whole data, 40 for the edges in half of the graphs and 29 for those in 80 % of them. XGES, which already makes few such mistakes, gains nothing in accuracy, and there the frequencies only tell how firm each edge is.

`n_jobs` learns several graphs at once, in threads, with the same result.

## Causal effects

A graph says what causes what, and `causalbase.effects` how much. The effect of `x` on `y` is the change in the mean of `y`, or in the probability of one of its levels, when `x` is set to another value, by every way that leads from one to the other.

```python
from causalbase.effects import possible_effects, total_effect

effect = total_effect(dag, frame, "dose", "pain")
effect.value, effect.standard_error, effect.interval(0.95), effect.adjustment
possible_effects(model.cpdag_, frame, "dose", "pain")  # one per answer the graph leaves open
```

| Option | What it changes |
|---|---|
| `levels` | The change in `x`, `(before, after)`. One unit by default, or from the first level to the second of a category with two. |
| `outcome` | If `y` is a category, the level whose probability changes. |
| `exclude` | Variables that cannot be adjusted for. |
| `missing` | `"em"` estimates from the values that are there. |

**What to adjust for.** `adjustment_set(graph, x, y)` gives a set of variables that is valid in every graph the given one stands for, or `None` if there is none, and `is_adjustment_set` checks one of your own. They follow the generalised adjustment criterion (Perković et al., 2018), which misses no valid set, on DAGs, on CPDAGs, also with the directions that background knowledge adds, and on PAGs, where some variables may be latent. Without excluded nor latent variables the set is the one with the most precise estimate in a linear model (Henckel, Perković and Maathuis, 2022): it takes what explains `y` and leaves out what only explains `x`. Otherwise it is the smallest that works nearest to `y`, in the sense that nothing can be left out of it.

**When the graph does not say.** If the effect depends on a direction that the graph leaves open, or no adjustment gives it, `total_effect` raises `NotIdentifiedError`. For the first case, `possible_effects` gives an estimate for each value the effect may have, with the directions it goes with: what IDA does (Maathuis, Kalisch and Bühlmann, 2009), but settling only the edges on which the effect depends (Guo and Perković, 2021), so that none comes twice. The smallest in absolute value is an effect that `x` has whichever graph is the true one. It does not take PAGs.

**The estimate.** If all the variables used are categories, the rows with each level of `x` are compared within every combination of the others. If some combinations lack one of the levels, a minimal adjustment set is tried instead, and the rows that still have nothing to be compared with are left out, with a warning that says how many they are. Otherwise it is a linear regression in which effects add up, with a standard error that allows for noise of unequal variance (HC3). A curved relation, or a dose that acts differently on men and women, comes out as an average. With missing values, the regression comes from the EM algorithm and the error from 100 resamples.

The standard error takes the graph as known. When the same data gave the graph it is optimistic, and halving the rows, one half to learn and the other to estimate, avoids it.
