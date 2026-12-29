"""Compiling every kernel at once, and the notice when one compiles on the fly."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

FITS = textwrap.dedent(
    """
    import sys
    import numpy as np
    import pandas as pd
    import numba.core.event as event

    compiled = []

    class Listener(event.Listener):
        def on_start(self, e):
            compiled.append(e.data["dispatcher"].py_func.__qualname__)
        def on_end(self, e):
            pass

    event.register("numba:compile", Listener())

    import causalbase as cb
    from causalbase.datasets import load_asia
    from causalbase.metrics import fsim, fusion, shd, sid

    asia = load_asia()
    x = np.random.default_rng(0).normal(size=(300, 8))
    x[:, 3] += x[:, 0] + x[:, 1]
    known = cb.Knowledge(tiers=[[0, 1], [2, 3]], required_arcs=[(0, 3)], required=[(4, 5)])
    orders = dict(max_iter=1, time_limit=None, random_state=0)
    for knowledge in (None, known):
        for criterion in ("bdeu", "bds", "bic", "gaussian_bic", "bge"):
            data = asia.data if criterion in ("bdeu", "bds", "bic") else x
            for cls, options in (
                (cb.GES, {}), (cb.XGES, {}), (cb.HillClimbing, {}), (cb.OrderSearch, orders),
                (cb.FLOP, orders), (cb.ExactSearch, {}), (cb.GES, {"n_jobs": 2}),
            ):
                cls(criterion, knowledge=knowledge, **options).fit(data)
        for test, data in (("chisq", asia.data), ("gsq", asia.data), ("fisherz", x)):
            for n_jobs in (1, 2):
                cb.PC(test=test, n_jobs=n_jobs, knowledge=knowledge).fit(data)
        cb.RCD(knowledge=knowledge).fit(x)
    gaps, labels = pd.DataFrame(x.copy()), asia.data.to_pandas()
    gaps.iloc[::7, 1], labels.iloc[::7, 1] = np.nan, None
    for data, missing in ((x, "error"), (gaps, "em")):
        for cls, options in (
            (cb.GES, {}), (cb.XGES, {}), (cb.HillClimbing, {}), (cb.OrderSearch, orders),
            (cb.FLOP, orders), (cb.ExactSearch, {}),
        ):
            cls("mixed_bic", missing=missing, **options).fit(data)
        for n_jobs in (1, 2):
            cb.PC(test="mixed", missing=missing, n_jobs=n_jobs).fit(data)
    cb.GES(missing="em").fit(labels), cb.GES("bge", missing="em").fit(gaps)
    for test, data in (("chisq", labels), ("gsq", labels), ("fisherz", gaps), ("mixed", gaps)):
        cb.FCI(test=test, missing="em", knowledge=cb.Knowledge(roots=[0])).fit(data)
    learned = cb.GES().fit(asia.data)
    shd(learned.cpdag_, asia.truth), sid(asia.truth, learned.dag_), fsim(asia.truth, learned.dag_)
    fusion([asia.truth, learned.dag_])
    print(sorted(set(compiled)))
    """
)


def _python(code: list[str], cache: object) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "NUMBA_CACHE_DIR": str(cache)}
    done = subprocess.run(
        [sys.executable, *code], capture_output=True, text=True, env=env, timeout=900
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return done


def test_after_the_command_nothing_is_left_to_compile(tmp_path) -> None:  # type: ignore[no-untyped-def]
    said = _python(["-m", "causalbase", "compile", "-j", "4"], tmp_path)
    assert "Done in" in said.stdout and "is compiling" not in said.stderr
    done = _python(["-c", FITS], tmp_path)
    assert done.stdout.strip() == "[]"
    assert "is compiling" not in done.stderr


def test_a_fit_that_compiles_says_so_once(tmp_path) -> None:  # type: ignore[no-untyped-def]
    code = "import causalbase as cb, numpy as np; cb.PC().fit(np.random.normal(size=(50, 4)))"
    fast = "import causalbase._numba as n; n.notice.after = 0.01; "
    said = _python(["-c", fast + code + "; cb.PC(n_jobs=2).fit(np.eye(9))"], tmp_path)
    assert said.stderr.count("python -m causalbase compile") == 1
    assert "compile" not in _python(["-c", fast + code], tmp_path).stderr


def test_a_process_that_dies_leaves_its_work_to_the_rest(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """As one does without memory for what it compiles."""
    from causalbase import _compile

    ran = []

    def run(names: list[str], folder: str | None) -> None:
        ran.append((names, folder))
        if folder and names == ["flop-discrete"]:
            raise RuntimeError("no memory")

    monkeypatch.setattr(_compile, "_run", run)
    _compile.compile_kernels(2)
    assert ran[-1] == (list(_compile._TASKS), None) and len(ran) == len(_compile._TASKS) + 1

    assert _compile._claim(str(tmp_path / "a"), "dead") and _compile._claim(str(tmp_path / "b"))
    assert not _compile._claim(str(tmp_path / "a"), "other")
    _compile._release(str(tmp_path), "dead")  # who waits for "a" waits no longer
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "a.done", "b"]


def test_the_jobs_are_checked() -> None:
    from causalbase import compile_kernels

    with pytest.raises(ValueError, match="n_jobs"):
        compile_kernels(0)
