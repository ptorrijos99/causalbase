"""Compiling every kernel at once, instead of the first time each is used."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import causalbase as cb
from causalbase._numba import notice
from causalbase._validation import check_n_jobs

__all__ = ["compile_kernels"]

_SHARED = "CAUSALBASE_COMPILE_FOLDER"
_PATIENCE = 120.0
"""Seconds to wait for a function that another process is compiling."""


def _data(discrete: bool) -> Any:
    from causalbase.data import as_continuous, as_discrete

    x = np.random.default_rng(0).normal(size=(200, 6))
    x[:, 3] += x[:, 0] + x[:, 1]
    x[:, 4] += x[:, 3]
    return as_discrete((x > 0).astype(np.int64)) if discrete else as_continuous(x)


def _score(discrete: bool, n_jobs: int = 1) -> Any:
    from causalbase.scores import make_score

    return make_score("bdeu" if discrete else "gaussian_bic", _data(discrete), n_jobs=n_jobs)


def _searches(discrete: bool) -> None:
    from causalbase.search import ges, hill_climbing

    ges(_score(discrete))
    hill_climbing(_score(discrete))


def _xges(discrete: bool) -> None:
    from causalbase.search import xges

    xges(_score(discrete))


def _operators(discrete: bool) -> None:
    from causalbase.graph import DAG
    from causalbase.graph.cpdag import dag_to_cpdag
    from causalbase.search._engine import INSERT, Engine

    engine = Engine(_score(discrete))
    climb = engine.start(dag_to_cpdag(DAG.from_edges(6, [(0, 1)])))
    engine.operators(climb, INSERT, 2)
    engine.force(climb, INSERT, 3, 4, [])


def _orders(discrete: bool) -> None:
    from causalbase.order import InsertionSearch, OrderScorer

    InsertionSearch(OrderScorer(_score(discrete))).run(range(6), np.random.default_rng(0))


def _flop(discrete: bool) -> None:
    from causalbase.order import flop

    flop(_score(discrete), range(6), max_iter=1, random_state=0)


def _exact(discrete: bool) -> None:
    from causalbase.exact import exact_search
    from causalbase.exact.ilp import limited_candidates

    exact_search(_score(discrete))
    limited_candidates(_score(discrete), 0, 2)


def _tests(discrete: bool) -> None:
    for n_jobs in (1, 2):
        for model in (cb.PC, cb.FCI):
            model(test="chisq" if discrete else "fisherz", n_jobs=n_jobs).fit(_data(discrete))


def _mixed(discrete: bool) -> None:
    if discrete:
        return
    from causalbase.data import as_mixed
    from causalbase.scores import make_score

    data = as_mixed(_data(discrete))
    for n_jobs in (1, 2):
        cb.PC(test="mixed", n_jobs=n_jobs).fit(data)
    score = make_score("mixed_bic", data)
    score.local_scores_add(0, [1], [2, 3])
    score.local_score(0, [1, 2])


def _gaps(discrete: bool) -> None:
    import pandas as pd

    data = _data(discrete)
    table = pd.DataFrame(np.array(data.values, dtype=float), columns=list(data.names))
    table.iloc[::7, 1] = np.nan
    for n_jobs in (1, 2):
        cb.PC(test="chisq" if discrete else "fisherz", missing="em", n_jobs=n_jobs).fit(table)
    cb.GES(criterion="bdeu" if discrete else "gaussian_bic", missing="em").fit(table)


def _threads(discrete: bool) -> None:
    _score(discrete, n_jobs=2).local_scores_add(0, [1], [2, 3, 4])
    _score(discrete).local_score(0, [1, 2])


def _rest(discrete: bool) -> None:
    from causalbase.graph import DAG, dag_to_pag
    from causalbase.metrics import fsim, fusion, shd, sid

    if not discrete:
        cb.RCD().fit(_data(discrete))
        return
    for n in (6, 70):  # sets of nodes fit in a machine word, or do not
        first = DAG.from_edges(n, [(0, 2), (1, 2), (2, 3), (3, 4)])
        second = DAG.from_edges(n, [(2, 0), (1, 4), (2, 3), (4, 5)])
        shd(first, second)
        dag_to_pag(first, [0])
        sid(first, second)
        fsim(first, second, exact=False)
        fusion([first, second])


_GROUPS: tuple[tuple[str, Callable[[bool], None]], ...] = (
    ("tests", _tests),
    ("threads", _threads),
    ("xges", _xges),
    ("flop", _flop),
    ("operators", _operators),
    ("searches", _searches),
    ("orders", _orders),
    ("exact", _exact),
    ("mixed", _mixed),
    ("gaps", _gaps),
    ("rest", _rest),
)
_TASKS = {
    f"{name}-{'discrete' if discrete else 'gaussian'}": (task, discrete)
    for name, task in _GROUPS
    for discrete in (True, False)
}
"""What to run so that every kernel is compiled, each in a process, from the slowest."""


def _claim(path: str, owner: str = "") -> bool:
    """Create the file `path`, signed by `owner`; return whether no other process had."""
    try:
        file = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except (FileExistsError, PermissionError):  # the second, on Windows, as it is removed
        return False
    os.write(file, owner.encode())
    os.close(file)
    return True


def _release(folder: str, owner: str) -> None:
    """Let the others go on without what a process that died had claimed."""
    for claim in Path(folder).iterdir():
        if claim.name != "lock" and claim.suffix != ".done" and claim.read_text() == owner:
            _claim(f"{claim}.done")
    lock = Path(folder, "lock")
    if lock.exists() and lock.read_text() == owner:
        lock.unlink()


def _share_work(folder: str, owner: str) -> bool:
    """Have the processes given `folder` compile each function once among them.

    One that needs what another is compiling waits for it, and loads it from
    numba's cache. The cache is written by one at a time: two that save the same
    function for other types at once can leave the code of one under the types
    of the other. Return whether this numba allows it.
    """
    try:
        from numba.core import caching

        cache: Any = caching.Cache
        load, save = cache.load_overload, cache.save_overload
    except (ImportError, AttributeError):
        return False
    lock = os.path.join(folder, "lock")

    def claim_of(of: Any, sig: Any) -> str:
        key = f"{of._py_func.__module__}.{of._py_func.__qualname__} {sig}"
        return os.path.join(folder, hashlib.sha256(key.encode()).hexdigest())

    def shared_load(self: Any, sig: Any, target: Any) -> Any:
        found = load(self, sig, target)
        claim = claim_of(self, sig)
        if found is not None or _claim(claim, owner):
            return found
        # Waits only go from a function to one it calls, so they cannot form a cycle.
        limit = time.monotonic() + _PATIENCE
        while not os.path.exists(claim + ".done") and time.monotonic() < limit:
            time.sleep(0.01)
        return load(self, sig, target)

    def shared_save(self: Any, sig: Any, data: Any) -> None:
        while not _claim(lock, owner):
            time.sleep(0.002)
        try:
            save(self, sig, data)
        finally:
            os.remove(lock)
            _claim(claim_of(self, sig) + ".done")

    cache.load_overload, cache.save_overload = shared_load, shared_save
    return True


def _run(names: list[str], folder: str | None) -> None:
    """Run some tasks in a process of their own."""
    package = str(Path(cb.__file__).resolve().parents[1])
    paths = [package, *filter(None, [os.environ.get("PYTHONPATH")])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths), _SHARED: folder or ""}
    done = subprocess.run(
        [sys.executable, "-m", "causalbase._compile", *names],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise RuntimeError(f"the kernels of {names} did not compile:\n{done.stderr}")


def compile_kernels(n_jobs: int = -1) -> float:
    """Compile every kernel of the package now, and keep the machine code on disk.

    Otherwise each is compiled the first time it is used, which makes the first
    fit of each estimator wait. It is needed once per environment, and again after
    upgrading causalbase or numba; what is already compiled is not compiled again.
    ``python -m causalbase compile`` does the same.

    Parameters
    ----------
    n_jobs : int, default=-1
        Processes to compile with, each of some 300 MB; -1 is one per core, up to
        one per group of kernels.

    Returns
    -------
    float
        Seconds it took.
    """
    check_n_jobs(n_jobs)
    start = time.perf_counter()
    workers = min((os.cpu_count() or 1) if n_jobs == -1 else n_jobs, len(_TASKS))
    if workers > 1:
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(workers) as pool:

            def run(name: str) -> None:
                try:
                    _run([name], folder)
                except RuntimeError:  # for want of memory, most likely
                    _release(folder, name)

            for _ in pool.map(run, _TASKS):
                pass
    # Whatever is left, all of it with one process.
    _run(list(_TASKS), None)
    return time.perf_counter() - start


def _main(names: list[str]) -> None:
    notice.enabled = False
    folder = os.environ.get(_SHARED)
    if folder and not _share_work(folder, names[0]):
        return  # the last process, which runs alone, compiles it
    for name in names:
        task, discrete = _TASKS[name]
        task(discrete)


if __name__ == "__main__":
    _main(sys.argv[1:])
