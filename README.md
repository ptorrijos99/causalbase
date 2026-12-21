# causalbase

[![CI](https://github.com/ptorrijos99/causalbase/actions/workflows/ci.yml/badge.svg)](https://github.com/ptorrijos99/causalbase/actions/workflows/ci.yml)
[![Docs](https://github.com/ptorrijos99/causalbase/actions/workflows/docs.yml/badge.svg)](https://ptorrijos99.github.io/causalbase/)
[![PyPI](https://img.shields.io/pypi/v/causalbase.svg)](https://pypi.org/project/causalbase/)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24594415.svg)](https://doi.org/10.5281/zenodo.24594415)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/ptorrijos99/causalbase/blob/main/LICENSE)

causalbase learns the structure of Bayesian networks from data: which variables cause which, from a table of observations. It has the classic searches and recent ones (GES, XGES, searches over variable orders, FLOP, hill climbing, exact search, RCD), compiled with Numba so that they run on networks of a thousand variables, behind one scikit-learn interface, with the benchmark networks and the metrics to check what they learn, and figures to see it.

<p align="center">
  <img src="https://raw.githubusercontent.com/ptorrijos99/causalbase/main/docs/_static/readme_graph.png" alt="The insurance network learned by OrderSearch, with each edge coloured as correct, in the wrong direction, extra or missing against the true network" width="760">
</p>

## Installation

```bash
pip install "causalbase[plot]"
```

causalbase needs Python 3.10 or later, NumPy, SciPy, pandas and Numba; the `plot` extra adds matplotlib for the figures, `exact` adds SCIP, for the integer program of `ExactSearch` under a parent limit, and `fusion` adds OR-Tools, for the pairs of graphs that the fusion similarity `fsim` does not settle by search. The kernels are compiled the first time they are used and cached on disk, so the first fit in a new environment takes a few seconds longer than the next ones.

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

Every distinct value of a column is a level, so a numeric column is read as categories; continuous data takes `criterion="gaussian_bic"` or `criterion="bge"`. The [examples](https://ptorrijos99.github.io/causalbase/auto_examples/index.html) go further: comparing the searches, the exact optimum, non-Gaussian data, background knowledge, the choice of score, and PC and CD-NOD on data from several regions.

## The estimators

| Estimator | Returns | Search |
|---|---|---|
| `GES` | The equivalence class | Greedy equivalence search (Chickering, 2002) |
| `XGES` | The equivalence class | Extremely greedy equivalence search (Nazaret and Blei, 2024), which also deletes and reverses edges as it goes |
| `OrderSearch` | A DAG | Iterated local search over variable orders, each local search ended by XGES (ILS-GES) |
| `FLOP` | A DAG | FLOP's search over orders (Wienöbst, Henckel and Weichwald, 2026) |
| `HillClimbing` | A DAG | Hill climbing or tabu search over DAGs, with restarts |
| `ExactSearch` | The best DAG | Dynamic programming, or integer programming under a parent limit |
| `RCD` | A DAG and its coefficients | The causal order of a linear model with non-Gaussian noise, from higher-order cumulants; HC-LiNGAM and HC (Chen et al., 2025) are among its settings |
| `PC` | The equivalence class | Conditional independence tests (Fisher's z, chi-square, G-test) remove edges, order-independent (PC-stable); colliders and Meek's rules orient the rest |
| `CDNOD` | The equivalence class, and the variables whose mechanisms change | CD-NOD (Huang et al., 2020): PC over the variables and a domain or time index, never a child |

All but RCD, PC and CDNOD take the score by name, with the same parameters: `criterion="bdeu"` (the default), `"bds"` or `"bic"` on categorical data, and `"gaussian_bic"` or `"bge"` on continuous data. BDeu comes with two structure priors, a Bernoulli prior on each possible parent and Tetrad 7.6.5's, whose scores it reproduces.

Every estimator follows scikit-learn's conventions (hyperparameters in the constructor, `fit` to learn, results ending in an underscore) without depending on it, so `clone`, `GridSearchCV` and pipelines work, and `score(X)` is the log likelihood of held-out rows. Behind each one there is a function that takes a score object and returns a `SearchResult`, for those who want to choose the starting point, the limits or the score themselves:

```python
from causalbase.order import order_search
from causalbase.scores import BDeuScore

score = BDeuScore(bundle.data, prior="tetrad")
result = order_search(score, max_iter=20, random_state=0)
result.dag, result.score, result.trace  # trace: when the best score improved
```

Besides the five bundled networks, `fetch_network` downloads from Zenodo 100 samples of each of the 24 discrete networks of bnlearn's repository and of the 202 of bnRep, and keeps them in a local cache.

## Speed

GES counts in compiled code, checks paths and completes the CPDAG over neighbour lists, and re-scores after each step only the part of the graph the step changed. On a laptop it learns `andes` (223 variables, 5000 rows) in under half a second and `munin` (1041 variables) in about 4 s; causal-learn's GES takes 53 s on `alarm` and does not finish `andes` in half an hour. PC and CD-NOD run each level of their search in compiled code, over threads if asked: on one thread they are 20 to 60 times faster than causal-learn's with the chi-square test and 150 to 400 times faster with Fisher's z. The [benchmarks](https://ptorrijos99.github.io/causalbase/benchmarks.html) have the full tables, for every estimator.

## Documentation

- [Getting started](https://ptorrijos99.github.io/causalbase/quickstart.html)
- [Examples](https://ptorrijos99.github.io/causalbase/auto_examples/index.html), with figures, all of them on bundled or simulated data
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

- Bartlett, M., & Cussens, J. (2017). Integer linear programming for the Bayesian network structure learning problem. *Artificial Intelligence*, 244, 258-271.
- Chen, W., et al. (2025). Higher order cumulants-based method for direct and efficient causal discovery. *IEEE Transactions on Neural Networks and Learning Systems*.
- Chickering, D. M. (1995). A transformational characterization of equivalent Bayesian network structures. *UAI '95*, 87-98.
- Chickering, D. M. (2002). Optimal structure identification with greedy search. *Journal of Machine Learning Research*, 3, 507-554.
- Cussens, J. (2011). Bayesian network learning with cutting planes. *UAI '11*.
- Nazaret, A., & Blei, D. (2024). Extremely greedy equivalence search. *UAI 2024*, PMLR 244, 2716-2745.
- Puerta, J. M., Aledo, J. A., Gámez, J. A., & Laborda, J. D. (2021). Efficient and accurate structural fusion of Bayesian networks. *Information Fusion*, 66, 155-169.
- Ramsey, J., Glymour, M., Sanchez-Romero, R., & Glymour, C. (2017). A million variables and more: the Fast Greedy Equivalence Search algorithm for learning high-dimensional graphical causal models. *International Journal of Data Science and Analytics*, 3(2), 121-129.
- Scutari, M. (2016). An empirical-Bayes score for discrete Bayesian networks. *Proceedings of the Eighth International Conference on Probabilistic Graphical Models*, PMLR 52, 438-448.
- Silander, T., & Myllymäki, P. (2006). A simple approach for finding the globally optimal Bayesian network structure. *UAI '06*.
- Sugiyama, K., Tagawa, S., & Toda, M. (1981). Methods for visual understanding of hierarchical system structures. *IEEE Transactions on Systems, Man, and Cybernetics*, 11(2), 109-125.
- Torrijos, P., Stella, F., Gámez, J. A., & Puerta, J. M. (2026). Federated causal discovery via regression-directed cumulants. *Probabilistic Graphical Models (PGM 2026)*.
- Wienöbst, M., Henckel, L., & Weichwald, S. (2026). Embracing discrete search: A reasonable approach to causal structure learning. *ICLR 2026*.
- Zou, H. (2006). The adaptive lasso and its oracle properties. *Journal of the American Statistical Association*, 101(476), 1418-1429.

## License

MIT. See [LICENSE](https://github.com/ptorrijos99/causalbase/blob/main/LICENSE), and [NOTICE](https://github.com/ptorrijos99/causalbase/blob/main/NOTICE) for the bundled networks.
