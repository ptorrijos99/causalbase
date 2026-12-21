# causalbase

[![CI](https://github.com/ptorrijos99/causalbase/actions/workflows/ci.yml/badge.svg)](https://github.com/ptorrijos99/causalbase/actions/workflows/ci.yml)
[![Docs](https://github.com/ptorrijos99/causalbase/actions/workflows/docs.yml/badge.svg)](https://ptorrijos99.github.io/causalbase/)
[![PyPI](https://img.shields.io/pypi/v/causalbase.svg)](https://pypi.org/project/causalbase/)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24594415.svg)](https://doi.org/10.5281/zenodo.24594415)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/ptorrijos99/causalbase/blob/main/LICENSE)

causalbase learns the structure of Bayesian networks from data. GES and XGES return the Markov equivalence class of the network; the searches over variable orders and over DAGs, and the exact search, return a single DAG; RCD returns the causal order and coefficients of a linear model with non-Gaussian noise, found from the higher-order cumulants of continuous data; PC and CD-NOD learn the equivalence class from conditional independence tests, the second from data whose mechanisms change between domains or over time. Scores and graph routines are compiled with Numba, so GES learns a network of a thousand variables in seconds.

| Estimator | Data | Search |
|---|---|---|
| `GES` | Discrete (BDeu, BIC) or continuous (Gaussian BIC, BGe) | Greedy equivalence search (Chickering, 2002) |
| `XGES` | The same | Extremely greedy equivalence search (Nazaret and Blei, 2024), which also deletes and reverses edges as it goes |
| `OrderSearch` | The same | Iterated local search over variable orders, each local search ended by GES or XGES |
| `FLOP` | The same | FLOP's search over orders (Wienöbst, Henckel and Weichwald, 2026) |
| `HillClimbing` | The same | Hill climbing or tabu search over DAGs, with restarts |
| `ExactSearch` | The same | The network of highest score, by dynamic programming, or the best one under a parent limit, by integer programming |
| `RCD` | Continuous, linear with non-Gaussian noise | The causal order from higher-order cumulants, then the coefficients by adaptive lasso; HC-LiNGAM and HC (Chen et al., 2025) are among its settings |
| `PC` | Continuous (Fisher's z) or discrete (chi-square, G-test) | The PC algorithm, order-independent (PC-stable): edges removed by conditional independence tests, then colliders and Meek's rules |
| `CDNOD` | The same, plus a domain, site or time index | CD-NOD (Huang et al., 2020): PC over the variables and the index, which also finds the variables whose mechanisms change with it |

Every estimator follows scikit-learn's conventions (hyperparameters in the constructor, `fit` to learn, results ending in an underscore) without depending on it, so `clone`, `GridSearchCV` and pipelines work, and `score(X)` is the log likelihood of held-out rows. BDeu comes with two structure priors, a Bernoulli prior on each possible parent and Tetrad 7.6.5's, whose scores it reproduces. Every score-based estimator takes the score by name, `criterion="bdeu"` (the default), `"bic"`, `"gaussian_bic"` or `"bge"`, with the same score parameters, `fit(X, initial_graph=None)` and `n_jobs`.

## Installation

```bash
pip install causalbase
```

causalbase needs Python 3.10 or later, NumPy, pandas and Numba. The integer program of `ExactSearch` under a parent limit also needs SCIP, through PySCIPOpt:

```bash
pip install "causalbase[exact]"
```

The kernels are compiled the first time they are used and cached on disk, so the first fit in a new environment takes a few seconds longer than the next ones.

## Quick start

```python
from causalbase import GES
from causalbase.datasets import load_alarm
from causalbase.metrics import shd

bundle = load_alarm()  # 37 variables, 5000 rows, bundled with the package

model = GES().fit(bundle.data)  # also takes a DataFrame or an array
model.adjacency_  # the learned CPDAG, with the variable names
shd(bundle.truth, model.dag_)  # structural Hamming distance to the true network
```

Every distinct value of a column is a level, so a numeric column is read as categories. Continuous data takes `criterion="gaussian_bic"` or `criterion="bge"`, in any estimator.

Besides the five bundled networks, `fetch_network` downloads from Zenodo 100 samples of each of the 24 discrete networks of bnlearn's repository and of the 202 of bnRep, and keeps them in a local cache:

```python
from causalbase.datasets import fetch_network

bundle = fetch_network("pathfinder", sample=3)  # data, true DAG and network
```

The searches over orders and over DAGs return one network:

```python
from causalbase import OrderSearch

model = OrderSearch(polish="xges", time_limit=60, random_state=0).fit(bundle.data)
model.dag_, model.score_
```

Behind each estimator there is a function that takes the score and returns a `SearchResult` (`dag` and its class `cpdag`, `score`, `n_iter`, `trace`, `info`), for those who want to choose the starting point, the limits or the score object themselves:

```python
from causalbase.order import order_search
from causalbase.scores import BDeuScore

score = BDeuScore(bundle.data, prior="tetrad")
result = order_search(score, polish="xges", max_iter=20, random_state=0)
result.dag, result.score, result.info["accepted"]
```

`causalbase.order` also has the pieces the order searches are built from (`OrderScorer`, `InsertionSearch`, `IteratedLocalSearch`, `pair_polish`), and `causalbase.search.ges`, `xges` and `hill_climbing`, `causalbase.order.flop` and `causalbase.exact.exact_search` are the functions behind the other estimators.

## Speed

GES counts in compiled code, checks paths and completes the CPDAG over neighbour lists, and re-scores after each step only the part of the graph the step changed. On a laptop it learns `andes` (223 variables, 5000 rows) in under half a second and `munin` (1041 variables) in about 4 s; causal-learn's GES takes 53 s on `alarm` and does not finish `andes` in half an hour. The [benchmarks](https://ptorrijos99.github.io/causalbase/benchmarks.html) have the full tables, for every estimator.

## Documentation

- [Installation and quick start](https://ptorrijos99.github.io/causalbase/quickstart.html)
- [Algorithms](https://ptorrijos99.github.io/causalbase/algorithms.html): what each search does and what its options change.
- [API reference](https://ptorrijos99.github.io/causalbase/api.html)
- [Examples](https://ptorrijos99.github.io/causalbase/auto_examples/index.html), which run on the bundled networks.
- [Validation](https://ptorrijos99.github.io/causalbase/validation.html): what the test suite checks.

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

- Zou, H. (2006). The adaptive lasso and its oracle properties. *Journal of the American Statistical Association*, 101(476), 1418-1429.
- Chickering, D. M. (1995). A transformational characterization of equivalent Bayesian network structures. *UAI '95*, 87-98.
- Chickering, D. M. (2002). Optimal structure identification with greedy search. *Journal of Machine Learning Research*, 3, 507-554.
- Silander, T., & Myllymäki, P. (2006). A simple approach for finding the globally optimal Bayesian network structure. *UAI '06*.
- Cussens, J. (2011). Bayesian network learning with cutting planes. *UAI '11*.
- Bartlett, M., & Cussens, J. (2017). Integer linear programming for the Bayesian network structure learning problem. *Artificial Intelligence*, 244, 258-271.
- Ramsey, J., Glymour, M., Sanchez-Romero, R., & Glymour, C. (2017). A million variables and more: the Fast Greedy Equivalence Search algorithm for learning high-dimensional graphical causal models. *International Journal of Data Science and Analytics*, 3(2), 121-129.
- Nazaret, A., & Blei, D. (2024). Extremely greedy equivalence search. *UAI 2024*, PMLR 244, 2716-2745.
- Chen, W., et al. (2025). Higher order cumulants-based method for direct and efficient causal discovery. *IEEE Transactions on Neural Networks and Learning Systems*.
- Torrijos, P., Stella, F., Gámez, J. A., & Puerta, J. M. (2026). Federated causal discovery via regression-directed cumulants. *Probabilistic Graphical Models (PGM 2026)*.
- Wienöbst, M., Henckel, L., & Weichwald, S. (2026). Embracing discrete search: A reasonable approach to causal structure learning. *ICLR 2026*.

## License

MIT. See [LICENSE](https://github.com/ptorrijos99/causalbase/blob/main/LICENSE), and [NOTICE](https://github.com/ptorrijos99/causalbase/blob/main/NOTICE) for the bundled networks.
