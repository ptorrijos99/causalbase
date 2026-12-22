# Bring your own data

What a column holds, amounts or categories, decides the score or the test:

| Data | Score (`criterion`) | Test (`test`) |
|---|---|---|
| Categories | `"bdeu"` (default), `"bds"`, `"bic"` | `"chisq"`, `"gsq"` |
| Amounts | `"gaussian_bic"`, `"bge"`, or `"mixed_bic"` for curved relations | `"fisherz"` (default), or `"mixed"` for curved relations |
| Both | `"mixed_bic"` | `"mixed"` |

The scores are for GES, GIES, XGES, OrderSearch, FLOP, HillClimbing and ExactSearch, and the tests for PC, CDNOD and FCI. RCD takes amounts only.

## Tables the estimators accept

A pandas DataFrame, a 2-D array or one of the datasets of `causalbase.data` all work:

```python
import pandas as pd

from causalbase import GES

GES().fit(pd.read_csv("cohort.csv", dtype=str))
GES().fit(array)  # columns are named x0, x1, ...
```

With the scores and tests for categories, every distinct value of a column is one level, so `1, 2, 3` are three categories, not a quantity.

## From a CSV, without guessing

```python
from causalbase.data import DiscreteDataset

data = DiscreteDataset.from_csv("cohort.csv")  # .csv.gz works too
```

`from_csv` reads every value as a label, including `None`, `NA` and `NaN`, which several standard benchmark networks use as real levels. Only an empty or blank field counts as missing, and that raises. Pandas' own reader, by contrast, turns those strings into missing values unless told otherwise (`keep_default_na=False`).

## Continuous data

```python
GES(criterion="gaussian_bic").fit(frame)  # every column numeric
OrderSearch(criterion="bge", time_limit=30).fit(frame)
```

Both scores model each node as a linear Gaussian function of its parents and read only the covariance matrix, so the columns are read as numbers and nothing is discretised. The Gaussian BIC is the penalised likelihood; BGe the Bayesian marginal likelihood, which gives the same score to every DAG of an equivalence class. BGe's prior does not rescale with the data, so standardise the columns if their units differ widely. `causalbase.data.ContinuousDataset.from_csv` and `as_continuous` build the dataset explicitly.

## Amounts and categories in one table

```python
GES(criterion="mixed_bic").fit(frame)
PC(test="mixed").fit(frame)
```

The type of each column decides how it is read: numbers are amounts, and text, booleans and pandas categoricals are categories. A category coded with numbers has to be marked, or its codes pass for amounts:

```python
frame["region"] = frame["region"].astype("category")
```

`causalbase.data.as_mixed(frame)` shows how each column was read. An amount acts on the others through its powers up to `degree`, 3 by default, so curved relations count; `degree=1` keeps to linear ones and needs fewer rows. Both also work on amounts alone, where they find the curved relations that the Gaussian scores and Fisher's z miss.

## Missing values

A table with missing values (`NaN` or `None`) is refused, naming the column, unless the estimator is told to learn from the values that are there:

```python
GES(missing="em").fit(frame)
PC(test="mixed", missing="em").fit(frame)
```

Nothing has to be imputed or dropped beforehand. This holds for data missing at random, where the values present in a row may tell which others are missing but the missing value itself does not. If people with high incomes hide their income, no method that sees only the table can correct for it. [Algorithms](algorithms.md#missing-values) says how each score and test does it. `score(X)` still needs complete rows, and so does the context of `CDNOD`.

## Encoding several tables at once

Several tables over the same variables can share one encoding, so that a value seen in only one table is a level in all of them and every table is scored over the same domains:

```python
from causalbase.data import as_discrete_sites

tables = as_discrete_sites([frame_a, frame_b, frame_c])
```

The tables must share their columns, in the same order.

## How levels are encoded

Within each column, levels are numbered in sorted order of their label, not in order of first appearance. So `["yes", "no"]` encodes `no` as 0 and `yes` as 1, whatever order they show up in the file.

This is a reproducibility choice. Two tables with the same variables but different row orders must agree on the encoding, or graphs learned from them mean different things when compared. Sorting the labels is the simplest rule that guarantees it.

The consequence is that level indices need not match another tool's. Anything computed from the contingency tables (counts, BDeu scores, learned structures) is unaffected, since those are invariant to which integer names which level.

## Loading a network definition

```python
from causalbase.io import load_xbif, forward_sample

bn = load_xbif("alarm.xbif")
data = forward_sample(bn, n=5000, seed=0)
```

`load_xbif` reads XMLBIF and `load_bif` reads BIF, the formats the [Bayesian Network Repository](https://www.bnlearn.com/bnrepository/) publishes; [Benchmark networks](datasets.md) downloads 226 networks with samples already drawn. `forward_sample` draws from the network, which is how the recovery tests generate data with a known answer.

Watch the variable order here: `bn.names` comes from the file and need not match a CSV of the same network. Re-index before comparing, as [Quickstart](quickstart.md) shows.
