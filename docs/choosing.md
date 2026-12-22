# Choose an estimator

{class}`~causalbase.search.XGES` is a good first choice for almost any table: on the [benchmarks](benchmarks.md) it is closer to the true network than {class}`~causalbase.search.GES`, {class}`~causalbase.search.HillClimbing` and {class}`~causalbase.constraint.PC` in most cases, and takes seconds with hundreds of variables. The type of the columns decides its `criterion`, and a few questions decide whether another estimator would serve better.

## By the kind of data

| The columns are | With a score | With a test |
|---|---|---|
| Categories | `criterion="bdeu"`, the default | `test="chisq"` or `"gsq"` |
| Amounts, related along lines | `criterion="gaussian_bic"` or `"bge"` | `test="fisherz"` |
| Amounts, related along curves | `criterion="mixed_bic"` | `test="mixed"` |
| Both | `criterion="mixed_bic"` | `test="mixed"` |

If some values are missing, add `missing="em"`, which every estimator but {class}`~causalbase.lingam.RCD` takes. Filling the gaps with the mean or the most frequent value beforehand does much worse.

## By the question

| What you want or have | Use |
|---|---|
| A network, with no special needs | {class}`~causalbase.search.XGES` |
| The first look at a very large table | {class}`~causalbase.search.GES`, which is several times faster than {class}`~causalbase.search.XGES` |
| The highest score you can get, with time to spare | {class}`~causalbase.order.OrderSearch` or {class}`~causalbase.order.FLOP`, with a `time_limit` |
| Proof that no network scores higher, up to some twenty variables | {class}`~causalbase.exact.ExactSearch` |
| All the directions, from linear data whose noise is not Gaussian | {class}`~causalbase.lingam.RCD` |
| Experiments that set some of the variables | {class}`~causalbase.search.XGES`, or {class}`~causalbase.search.GIES` if it takes too long, with [`interventions`](algorithms.md#interventions) |
| Data from several places or periods, or from experiments whose targets are not known | {class}`~causalbase.constraint.CDNOD`, which also finds what changes between them |
| Common causes that may not be in the table | {class}`~causalbase.constraint.FCI` |
| Conditional independence tests at a level you set, instead of a score | {class}`~causalbase.constraint.PC` |
| To start from a network of your own and improve it by single arcs | {class}`~causalbase.search.HillClimbing`, with `initial_graph` |

{class}`~causalbase.lingam.RCD` relies on the noise being far from Gaussian; when it is close to it, the order it returns means little. {class}`~causalbase.constraint.FCI` assumes less than the others and says less in return, since many of its marks stay open.

## What to do with any of them

* **Say what you know.** The order of the variables in time is often known, and it settles directions that no amount of data would. It goes in a [`Knowledge`](algorithms.md#background-knowledge), which every estimator takes.
* **Check what is stable.** One learned graph does not show which of its edges would come back from another sample. [`Bootstrap`](algorithms.md#bootstrap) does, with any estimator.
* **Compare on held-out rows.** With no true network, `score(X)` on rows that were not used to learn tells which options describe the data better, and `GridSearchCV` works with it. [Choose a score](auto_examples/07_choose_a_score.rst) has an example.
* **Read an edge without direction as such.** Several DAGs explain the same data equally well, and `cpdag_` shows what they agree on. `dag_` is only one of them.
* **Leave out columns computed from others.** A total next to its parts, or a ratio next to its terms, makes a search find the formula.

[A real study from start to finish](auto_examples/13_real_study.rst) goes through these steps on a table with no known answer.
