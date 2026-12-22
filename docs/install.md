# Install

causalbase needs Python 3.10 or later. pip installs NumPy, SciPy, pandas and Numba with it, which is all the estimators and the bundled networks need.

## From PyPI

```bash
pip install causalbase
python -m causalbase compile
```

The second command compiles the kernels, once, in about a minute; [First use](#first-use) says what happens without it.

The figures of `causalbase.plot` need matplotlib, which the `plot` extra installs:

```bash
pip install "causalbase[plot]"
```

The integer program that `ExactSearch` runs under a parent limit needs SCIP, through PySCIPOpt, which the `exact` extra installs:

```bash
pip install "causalbase[exact]"
```

The fusion similarity `fsim` and `smallest_fusion` are exact on most pairs of graphs without anything else; the pairs their search leaves open go to a constraint solver, OR-Tools, which the `fusion` extra installs:

```bash
pip install "causalbase[fusion]"
```

scikit-learn is not a dependency. The estimators follow its conventions on their own, so `clone`, `GridSearchCV` and pipelines work once it is installed.

## From GitHub

The development version, from the `main` branch:

```bash
pip install git+https://github.com/ptorrijos99/causalbase
```

## From source

To work on the code, clone the repository and install it in editable mode with the tools of the tests, the linter and the type checker:

```bash
git clone https://github.com/ptorrijos99/causalbase
cd causalbase
pip install -e ".[dev]"
pytest
```

`pip install -e ".[docs]"` adds what the documentation needs, and `sphinx-build -b html docs docs/_build/html` builds it.

## First use

The scores, the graph routines and the searches are compiled for your processor by Numba, once, and the machine code is kept on disk next to the package. Do it right after installing:

```bash
python -m causalbase compile
```

It compiles everything in parallel, in about half a minute with 12 cores and somewhat over a minute with 4, and from then on no fit waits, in any session. `causalbase.compile_kernels()` does the same from Python. Each process takes some 300 MB; `--jobs` sets how many there are.

`pip` cannot do it by itself, since installing a wheel runs no code of the package. Without the command, each kernel is compiled the first time it is used: the first fit of each estimator takes from several seconds to a minute, says so in a warning, and the next ones load what was compiled. Upgrading causalbase or Numba, or moving to another processor model, calls for compiling again.

The warning goes through `logging`, under the name `causalbase`.

## Check it worked

```python
from causalbase import GES
from causalbase.datasets import load_asia

print(GES().fit(load_asia().data).adjacency_)
```
