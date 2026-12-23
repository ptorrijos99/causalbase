# Quickstart

## Learn a structure from one table

```python
import pandas as pd

from causalbase import GES

frame = pd.read_csv("survey.csv", dtype=str)
model = GES().fit(frame)
model.adjacency_
```

Every distinct value of a column is one level, so numbers are read as labels too. `fit` learns a CPDAG, the equivalence class of DAGs the data cannot tell apart. In `adjacency_`, `A[i, j] = 1` with `A[j, i] = 0` is a compelled edge `i -> j`, one every DAG of the class shares; both set is an edge whose direction the data does not decide. `cpdag_` is the same graph over column indices, and `dag_` is one DAG of the class.

Continuous data takes `criterion="gaussian_bic"` or `criterion="bge"`, and a table with both amounts and categories `criterion="mixed_bic"`, in this estimator and in every other score-based one. With `missing="em"` the table may have missing values. [Bring your own data](bring-your-own-data.md) has the details.

## Measure it against a known network

```python
from causalbase.datasets import load_asia
from causalbase.metrics import edge_scores, shd

bundle = load_asia()  # data sampled from a known network
model = GES().fit(bundle.data)
shd(bundle.truth, model.dag_)  # structural Hamming distance
edge_scores(bundle.truth, model.dag_).f1_skel
```

`bundle.truth` is already indexed like the data's columns. To compare against a network of your own, load it with `causalbase.io.load_xbif` and re-index it onto the data's column order first. Since `dag_` is one member of an equivalence class, comparing CPDAGs, `shd(dag_to_cpdag(bundle.truth), model.cpdag_)`, does not depend on which member the search returned.

The fusion similarity compares the conditional independences of two DAGs instead of their edges: it counts the adjacencies that the smallest DAG stating only independences of both adds to each of them, so it is zero for two members of the same class and grows with the independences only one states.

```python
from causalbase.metrics import fsim

fsim(bundle.truth, model.dag_).value
```

The value is exact, over every order of the variables. On pairs of sparse graphs of a few dozen variables it takes milliseconds; the pairs that a bounded search does not settle go to a constraint solver, which the `fusion` extra installs, and `fsim(..., exact=False)` gives an upper bound without it, from a local search over orders that most often ends at the exact value.

## See it

`plot_graph` draws the learned graph in layers, every arrow pointing down, an edge the data cannot orient without an arrowhead. Given the true network it colours each edge: blue if it is right, orange if it is in the wrong direction, red if it should not be there, and dashed grey if it is missing.

```python
from causalbase.plot import plot_graph

plot_graph(model, truth=bundle.truth)
```

```{image} _static/readme_graph.png
:alt: A learned network with each edge coloured against the true one
:width: 640px
```

`plot_graphs` puts several graphs side by side with every variable in the same place, and `plot_trace` draws the best score of one or more searches over time. `plot_edges` and `plot_effects` draw what `Bootstrap` and `causalbase.effects` return, and `set_style` gives your own matplotlib figures the same look. `DAG.to_dot` and `PDAG.to_dot` write a graph for Graphviz. The figures need matplotlib (`pip install "causalbase[plot]"`).

## Other searches

`XGES` takes the options of `GES` and searches the same space with deletions and reversals as well. The searches over orders, over DAGs and the exact search return one DAG:

```python
from causalbase import ExactSearch, HillClimbing, OrderSearch

OrderSearch(time_limit=30, random_state=0).fit(bundle.data).score_
HillClimbing(tabu_length=100, max_tabu_moves=100).fit(bundle.data).score_
ExactSearch().fit(bundle.data).score_  # the optimum, for small networks
```

`score_` is the score of the learned network (BDeu unless `criterion` says otherwise), with the structure prior, so it compares the searches directly. `OrderSearch` and `FLOP` run until `time_limit` seconds have passed or `max_iter` kicks are done, and `trace_` records when the best score improved.

## Independence tests instead of a score

`PC` learns the same equivalence class as GES from conditional independence tests, and keeps for each missing edge the set that separated its ends. `CDNOD` learns from data gathered in several domains or over time, given the domain of each row, and finds which mechanisms change between them:

```python
from causalbase import CDNOD, PC

pc = PC(test="chisq", alpha=0.05, n_jobs=-1).fit(bundle.data)
pc.cpdag_, pc.sepsets_, pc.n_tests_

model = CDNOD(test="fisherz").fit(X, c)  # c: the domain or time of each row
model.changing_  # the variables whose mechanisms change with it
```

`test` is `"fisherz"` for continuous data, `"chisq"` or `"gsq"` for categorical data and `"mixed"` for both together, and `alpha` the significance level. `max_cond_size` caps the conditioning sets, which bounds the number of tests when some variable keeps many neighbours.

## When a common cause may be missing from the data

All of the above take every common cause of two variables to be in the table. `FCI` does not. Its graph says of each edge whether one variable causes the other, a latent variable causes both, or the data cannot tell:

```python
from causalbase import FCI

fci = FCI(test="chisq", alpha=0.01).fit(bundle.data)
fci.pag_.edges()  # (0, "-->", 1), (1, "<->", 2), (2, "o->", 3)...
```

## See which edges the data support

`Bootstrap` learns from many resamples of the rows with any estimator, and counts how often each edge comes back and in which direction:

```python
from causalbase import Bootstrap

model = Bootstrap(GES(), n_resamples=100, random_state=0, n_jobs=-1).fit(bundle.data)
model.edges_  # each edge found, its frequency and that of each direction
model.graph(0.8)  # the edges in at least 80 % of the graphs
model.graph(0.8, agreement=0.9)  # with a direction only where over 90 % of those agree
```

## How much one variable changes another

`total_effect` estimates the effect of one variable on another in a known graph, adjusting for what it has to. A learned graph can leave directions open, and `possible_effects` gives the estimate for each answer:

```python
from causalbase.effects import possible_effects, total_effect

total_effect(bundle.truth, bundle.data, "smoke", "dysp")
possible_effects(model.cpdag_, bundle.data, "smoke", "dysp")
```

[Causal effects](algorithms.md#causal-effects) has the options and what the estimate assumes.

## Tune like any scikit-learn estimator

```python
model = GES(expected_parents=0.5, ess=10)
model.set_params(max_t_size=2).get_params()
```

`sklearn.base.clone` works on every estimator. `score(X)` is the mean log likelihood of held-out rows, so a parameter search can choose the hyperparameters:

```python
from sklearn.model_selection import GridSearchCV

frame = load_asia().data.to_pandas()
search = GridSearchCV(GES(), {"expected_parents": [0.5, 1.0, 2.0]}, cv=3).fit(frame)
search.best_params_
```

## The functions behind the estimators

Each estimator calls a function that takes a score object and returns a `SearchResult`. Calling it directly lets one score serve several searches, and lets a search start where another ended:

```python
from causalbase.order import order_search
from causalbase.scores import BDeuScore
from causalbase.search import hill_climbing, ges

score = BDeuScore(bundle.data, prior="tetrad")
start = ges(score).dag
climbed = hill_climbing(score, start)
result = order_search(score, max_iter=10, random_state=0)
result.dag, result.cpdag, result.score, result.n_iter, result.info
```

## Next

[Choose an estimator](choosing.md) says which one fits each kind of data and question. [A real study from start to finish](auto_examples/13_real_study.rst) goes through the whole analysis of a table with no known answer. [Algorithms](algorithms.md) explains every option, and [Bring your own data](bring-your-own-data.md) what the estimators accept.
