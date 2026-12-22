# causalbase

[Source](https://github.com/ptorrijos99/causalbase) | [Issues](https://github.com/ptorrijos99/causalbase/issues) | [Changelog](https://github.com/ptorrijos99/causalbase/blob/main/CHANGELOG.md) | [Citing](citing.md)

causalbase learns the structure of Bayesian networks from data. It has eleven estimators, all following scikit-learn's conventions:

| Estimator | Data | Returns |
|---|---|---|
| {class}`~causalbase.search.GES` | Discrete (BDeu, BDs, BIC), continuous (Gaussian BIC, BGe) or both (mixed BIC) | The equivalence class, by greedy equivalence search |
| {class}`~causalbase.search.GIES` | The same, made for tables with experiments | The equivalence class, by GES with a phase that turns edges around |
| {class}`~causalbase.search.XGES` | The same | The equivalence class, by a search that also deletes and reverses edges |
| {class}`~causalbase.order.OrderSearch` | The same | A DAG, by iterated local search over variable orders |
| {class}`~causalbase.order.FLOP` | The same | A DAG, by FLOP's search over orders |
| {class}`~causalbase.search.HillClimbing` | The same | A DAG, by hill climbing or tabu search |
| {class}`~causalbase.exact.ExactSearch` | The same | The DAG of highest score, or the best one under a parent limit |
| {class}`~causalbase.lingam.RCD` | Continuous, linear with non-Gaussian noise | A causal order and its coefficients, from higher-order cumulants |
| {class}`~causalbase.constraint.PC` | Continuous (Fisher's z), discrete (chi-square, G-test) or both (mixed test) | The equivalence class, from conditional independence tests |
| {class}`~causalbase.constraint.CDNOD` | The same, plus a domain, site or time index | The graph and the variables whose mechanisms change with the index |
| {class}`~causalbase.constraint.FCI` | The same as PC, with common causes that may not be in the data | A PAG, which tells causes from latent common causes |

All but RCD learn from tables with missing values too, with `missing="em"`, and those with a score from [experiments](algorithms.md#interventions) that set some variables, with `interventions`. {class}`~causalbase.resampling.Bootstrap` says how far to trust each edge, and [`causalbase.effects`](api/effects) how much one variable changes another in the learned graph. [Choose an estimator](choosing.md) helps to pick one.

```python
from causalbase import GES
from causalbase.datasets import load_alarm
from causalbase.plot import plot_graph

bundle = load_alarm()
model = GES().fit(bundle.data)
plot_graph(model, truth=bundle.truth)
```

```{image} _static/readme_graph.png
:alt: A learned network with each edge coloured against the true one
:width: 720px
:align: center
```

Learning across sites that cannot share their data is the job of [fedcausal](https://github.com/ptorrijos99/fedcausal), which is built on causalbase.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Getting started
:link: quickstart
:link-type: doc

Installation and a first structure, measured against the true network.
:::

:::{grid-item-card} Choose an estimator
:link: choosing
:link-type: doc

Which one fits your data and your question.
:::

:::{grid-item-card} Algorithms
:link: algorithms
:link-type: doc

What each search does and what its options change.
:::

:::{grid-item-card} API reference
:link: api
:link-type: doc

Parameters, attributes and methods of every class and function.
:::

:::{grid-item-card} Examples
:link: auto_examples/index
:link-type: doc

Thirteen worked examples with their figures, among them a real study from start to finish.
:::
::::

```{toctree}
:maxdepth: 1
:hidden:
:caption: Getting started

install
quickstart
choosing
```

```{toctree}
:maxdepth: 1
:hidden:
:caption: User guide

bring-your-own-data
datasets
algorithms
auto_examples/index
```

```{toctree}
:maxdepth: 2
:hidden:
:caption: Reference

api
benchmarks
validation
citing
Changelog <https://github.com/ptorrijos99/causalbase/blob/main/CHANGELOG.md>
Contributing <https://github.com/ptorrijos99/causalbase/blob/main/CONTRIBUTING.md>
```
