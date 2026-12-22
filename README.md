# causalbase

[![CI](https://github.com/ptorrijos99/causalbase/actions/workflows/ci.yml/badge.svg)](https://github.com/ptorrijos99/causalbase/actions/workflows/ci.yml)
[![Docs](https://github.com/ptorrijos99/causalbase/actions/workflows/docs.yml/badge.svg)](https://ptorrijos99.github.io/causalbase/)
[![PyPI](https://img.shields.io/pypi/v/causalbase.svg)](https://pypi.org/project/causalbase/)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24594415.svg)](https://doi.org/10.5281/zenodo.24594415)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/ptorrijos99/causalbase/blob/main/LICENSE)

causalbase learns the structure of Bayesian networks from data: which variables cause which, from a table of observations, experiments or both. It has the classic searches and recent ones (GES, GIES, XGES, searches over variable orders, FLOP, hill climbing, exact search, RCD, PC, CD-NOD, FCI), compiled with Numba so that they run on networks of a thousand variables, behind one scikit-learn interface, with the benchmark networks and the metrics to check what they learn, and figures to see it.

<p align="center">
  <img src="https://raw.githubusercontent.com/ptorrijos99/causalbase/main/docs/_static/readme_graph.png" alt="The insurance network learned by OrderSearch, with each edge coloured as correct, in the wrong direction, extra or missing against the true network" width="760">
</p>

## Installation

```bash
pip install "causalbase[plot]"
python -m causalbase compile
```

The second command compiles the kernels for your processor, which takes about a minute and is needed once. `pip` cannot run it for you; if you skip it, everything works the same, but the first fit of each estimator has to compile what it uses.

causalbase needs Python 3.10 or later, NumPy, SciPy, pandas and Numba; the `plot` extra adds matplotlib for the figures, `exact` adds SCIP, for the integer program of `ExactSearch` under a parent limit, and `fusion` adds OR-Tools, for the pairs of graphs that the fusion similarity `fsim` does not settle by search.

## Quick start

```python
from causalbase import GES
from causalbase.datasets import load_alarm
from causalbase.plot import plot_graph

bundle = load_alarm()  # 37 variables, 5000 rows, bundled with the package

model = GES().fit(bundle.data)  # also takes a DataFrame or an array
model.adjacency_  # the learned equivalence class, with the variable names
plot_graph(model, truth=bundle.truth)  # each edge coloured against the true network
```

Every distinct value of a column is a level, so a numeric column is read as categories, with a warning if it looks continuous; continuous data takes `criterion="gaussian_bic"` or `criterion="bge"`, and a table with both amounts and categories `criterion="mixed_bic"`. With `missing="em"` the table may have missing values. The [examples](https://ptorrijos99.github.io/causalbase/auto_examples/index.html) go further: comparing the searches, the exact optimum, non-Gaussian data, background knowledge, the choice of score, PC and CD-NOD on data from several regions, a survey with mixed columns, gaps and an unobserved cause, causal effects, experiments, and a real study from start to finish.

## The estimators

| Estimator | Returns | Search |
|---|---|---|
| `GES` | The equivalence class | Greedy equivalence search (Chickering, 2002) |
| `GIES` | The equivalence class, smaller with interventions | Greedy interventional equivalence search (Hauser and Bühlmann, 2012): GES with a phase that turns edges around, for data in which experiments set some variables |
| `XGES` | The equivalence class | Extremely greedy equivalence search (Nazaret and Blei, 2024), which also deletes and reverses edges as it goes |
| `OrderSearch` | A DAG | Iterated local search over variable orders, each local search ended by XGES (ILS-GES) |
| `FLOP` | A DAG | FLOP's search over orders (Wienöbst, Henckel and Weichwald, 2026) |
| `HillClimbing` | A DAG | Hill climbing or tabu search over DAGs, with restarts |
| `ExactSearch` | The best DAG | Dynamic programming, or integer programming under a parent limit |
| `RCD` | A DAG and its coefficients | The causal order of a linear model with non-Gaussian noise, from higher-order cumulants; HC-LiNGAM and HC (Chen et al., 2025) are among its settings |
| `PC` | The equivalence class | Conditional independence tests (Fisher's z, chi-square, G-test) remove edges, order-independent (PC-stable); colliders and Meek's rules orient the rest |
| `CDNOD` | The equivalence class, and the variables whose mechanisms change | CD-NOD (Huang et al., 2020): PC over the variables and a domain or time index, never a child |
| `FCI` | A partial ancestral graph (PAG) | FCI (Zhang, 2008): the same tests when some common causes may not be in the data; the graph tells causes from latent common causes |

All but RCD, PC, CDNOD and FCI take the score by name, with the same parameters: `criterion="bdeu"` (the default), `"bds"` or `"bic"` on categorical data, `"gaussian_bic"` or `"bge"` on continuous data, and `"mixed_bic"` on both together. BDeu comes with two structure priors, a Bernoulli prior on each possible parent and Tetrad 7.6.5's, whose scores it reproduces.

Every estimator follows scikit-learn's conventions (hyperparameters in the constructor, `fit` to learn, results ending in an underscore) without depending on it, so `clone`, `GridSearchCV` and pipelines work, and `score(X)` is the log likelihood of held-out rows. Behind each one there is a function that takes a score object and returns a `SearchResult`, for those who want to choose the starting point, the limits or the score themselves:

```python
from causalbase.order import order_search
from causalbase.scores import BDeuScore

score = BDeuScore(bundle.data, prior="tetrad")
result = order_search(score, max_iter=20, random_state=0)
result.dag, result.score, result.trace  # trace: when the best score improved
```

What is known beforehand goes in a `Knowledge`, which every estimator takes: arcs that must or cannot be there, and the order of the variables in time.

```python
from causalbase import Knowledge

known = Knowledge(
    tiers=[["age", "sex"], ["smoking"], ["cancer"]], required_arcs=[("smoking", "cancer")]
)
GES(knowledge=known)
```

If some rows come from experiments that set a variable, `interventions` says which, one entry per row, and the learned class has more directions than observations could give. Every estimator with a score takes it:

```python
from causalbase import GIES

GIES("gaussian_bic").fit(frame, interventions=[None] * 400 + ["dose"] * 400)
```

`Bootstrap` takes any of the estimators, learns from many resamples of the rows, and says how often each edge comes back and in which direction:

```python
from causalbase import Bootstrap

Bootstrap(GES(), n_resamples=100, random_state=0).fit(bundle.data).edges_
```

`causalbase.effects` takes the graph from there: what to adjust for, and how much one variable changes when another is set to a value. Where the data leave a direction open, it gives the effect for each answer:

```python
from causalbase.effects import possible_effects, total_effect

total_effect(bundle.truth, bundle.data, "PULMEMBOLUS", "SHUNT")
possible_effects(model.cpdag_, bundle.data, "LVFAILURE", "HISTORY")
```

`causalbase.plot` draws all of it: `plot_graph` and `plot_graphs` the networks, against the true one if it is known, `plot_edges` what `Bootstrap` counts, `plot_effects` the effects with their intervals and `plot_trace` how a search went.

Besides the five bundled networks, `fetch_network` downloads from Zenodo 100 samples of each of the 24 discrete networks of bnlearn's repository and of the 202 of bnRep, and keeps them in a local cache.

## Speed

The searches run in compiled code from end to end. On one thread of a server processor of 2012, GES learns `andes` (223 variables, 5000 rows) in 0.3 s and `munin` (1041 variables) in 10 s, and XGES, which recovers better networks, takes 2 and 55 s. On `alarm`, GES takes less than a tenth of a second and causal-learn's 110 s; on Gaussian data with 200 variables, XGES takes 1.7 s and pcalg's GES 6.6 s. PC and CD-NOD run each level of their search in compiled code, over threads if asked: on one thread they are 20 to 60 times faster than causal-learn's with the chi-square test and 150 to 400 times faster with Fisher's z. FCI learns from 50 variables in a tenth of a second, against 4 s for causal-learn's and 104 s for pcalg's. On data with experiments, `GIES` learns the same networks as pcalg's `gies`, 5 to 23 times faster. With a tenth of the values of `alarm` missing, XGES learns a network about as close to the true one as from the whole table (an SHD of 3.1 against 2.5). The possible effects of one variable on another among 100 take 11 ms, against 0.9 s with pcalg's `ida`, with the same error. The [benchmarks](https://ptorrijos99.github.io/causalbase/benchmarks.html) have the full tables, with how close each network is to the true one, for every estimator and against other libraries.

## Documentation

- [Getting started](https://ptorrijos99.github.io/causalbase/quickstart.html)
- [Examples](https://ptorrijos99.github.io/causalbase/auto_examples/index.html), with figures, from a first network to [a real study from start to finish](https://ptorrijos99.github.io/causalbase/auto_examples/13_real_study.html)
- [Choose an estimator](https://ptorrijos99.github.io/causalbase/choosing.html): which one fits your data and your question
- [Algorithms](https://ptorrijos99.github.io/causalbase/algorithms.html): what each search does and what its options change
- [API reference](https://ptorrijos99.github.io/causalbase/api.html)
- [Validation](https://ptorrijos99.github.io/causalbase/validation.html): what the test suite checks

Learning from data spread across sites that cannot share it is the job of [fedcausal](https://github.com/ptorrijos99/fedcausal), which is built on causalbase.

## Development

```bash
git clone https://github.com/ptorrijos99/causalbase
cd causalbase
pip install -e ".[dev]"
pytest
```

[CONTRIBUTING.md](https://github.com/ptorrijos99/causalbase/blob/main/CONTRIBUTING.md) has the checks a pull request must pass and how the tests are written; the documentation builds with `pip install -e ".[docs]"` and `sphinx-build -b html docs docs/_build/html`.

## Citation

If you use causalbase in a scientific publication, please cite:

```bibtex
@software{causalbase,
  author = {Torrijos, Pablo and G{\'a}mez, Jos{\'e} A. and Puerta, Jos{\'e} M.},
  title = {causalbase: Bayesian network structure learning and causal discovery},
  year = {2026},
  doi = {10.5281/zenodo.24594415},
  url = {https://github.com/ptorrijos99/causalbase}
}
```

The DOI always resolves to the latest version; every release also has its own DOI on [Zenodo](https://doi.org/10.5281/zenodo.24594415). The same information is in [`CITATION.cff`](https://github.com/ptorrijos99/causalbase/blob/main/CITATION.cff), which GitHub shows as "Cite this repository".

## References

- Andrews, B., Ramsey, J., & Cooper, G. F. (2019). Learning high-dimensional directed acyclic graphs with mixed data-types. *PMLR* 104, 4-21.
- Bartlett, M., & Cussens, J. (2017). Integer linear programming for the Bayesian network structure learning problem. *Artificial Intelligence*, 244, 258-271.
- Chen, W., et al. (2025). Higher order cumulants-based method for direct and efficient causal discovery. *IEEE Transactions on Neural Networks and Learning Systems*.
- Chen, L., & Markham, A. (2026). I-FLOP: Fast learning of order and parents from interventional data. *PGM 2026*, PMLR 343, 246-273.
- Chickering, D. M. (1995). A transformational characterization of equivalent Bayesian network structures. *UAI '95*, 87-98.
- Chickering, D. M. (2002). Optimal structure identification with greedy search. *Journal of Machine Learning Research*, 3, 507-554.
- Colombo, D., & Maathuis, M. H. (2014). Order-independent constraint-based causal structure learning. *Journal of Machine Learning Research*, 15, 3741-3782.
- Cooper, G. F., & Yoo, C. (1999). Causal discovery from a mixture of experimental and observational data. *UAI '99*, 116-125.
- Cussens, J. (2011). Bayesian network learning with cutting planes. *UAI '11*.
- Friedman, N. (1997). Learning belief networks in the presence of missing values and hidden variables. *ICML '97*, 125-133.
- Guo, F. R., & Perković, E. (2021). Minimal enumeration of all possible total effects in a Markov equivalence class. *PMLR* 130, 2395-2403.
- Hauser, A., & Bühlmann, P. (2012). Characterization and greedy learning of interventional Markov equivalence classes of directed acyclic graphs. *Journal of Machine Learning Research*, 13, 2409-2464.
- Henckel, L., Perković, E., & Maathuis, M. H. (2022). Graphical criteria for efficient total effect estimation via adjustment in causal linear models. *Journal of the Royal Statistical Society: Series B*, 84(2), 579-599.
- Huang, B., Zhang, K., Zhang, J., Ramsey, J., Sanchez-Romero, R., Glymour, C., & Schölkopf, B. (2020). Causal discovery from heterogeneous/nonstationary data. *Journal of Machine Learning Research*, 21(89), 1-53.
- Nazaret, A., & Blei, D. (2024). Extremely greedy equivalence search. *UAI 2024*, PMLR 244, 2716-2745.
- Puerta, J. M., Aledo, J. A., Gámez, J. A., & Laborda, J. D. (2021). Efficient and accurate structural fusion of Bayesian networks. *Information Fusion*, 66, 155-169.
- Ramsey, J., Andrews, B., & Spirtes, P. (2025). Scalable causal discovery from recursive nonlinear data via truncated basis function scores and tests. *arXiv:2510.04276*.
- Ramsey, J., Glymour, M., Sanchez-Romero, R., & Glymour, C. (2017). A million variables and more: the Fast Greedy Equivalence Search algorithm for learning high-dimensional graphical causal models. *International Journal of Data Science and Analytics*, 3(2), 121-129.
- Scutari, M. (2016). An empirical-Bayes score for discrete Bayesian networks. *Proceedings of the Eighth International Conference on Probabilistic Graphical Models*, PMLR 52, 438-448.
- Silander, T., & Myllymäki, P. (2006). A simple approach for finding the globally optimal Bayesian network structure. *UAI '06*.
- Sugiyama, K., Tagawa, S., & Toda, M. (1981). Methods for visual understanding of hierarchical system structures. *IEEE Transactions on Systems, Man, and Cybernetics*, 11(2), 109-125.
- Torrijos, P., Stella, F., Gámez, J. A., & Puerta, J. M. (2026). Federated causal discovery via regression-directed cumulants. *Probabilistic Graphical Models (PGM 2026)*.
- Wienöbst, M., Henckel, L., & Weichwald, S. (2026). Embracing discrete search: A reasonable approach to causal structure learning. *ICLR 2026*.
- Zhang, J. (2008). On the completeness of orientation rules for causal discovery in the presence of latent confounders and selection bias. *Artificial Intelligence*, 172(16-17), 1873-1896.
- Zou, H. (2006). The adaptive lasso and its oracle properties. *Journal of the American Statistical Association*, 101(476), 1418-1429.

## License

MIT. See [LICENSE](https://github.com/ptorrijos99/causalbase/blob/main/LICENSE), and [NOTICE](https://github.com/ptorrijos99/causalbase/blob/main/NOTICE) for the bundled networks.
