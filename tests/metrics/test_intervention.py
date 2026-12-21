"""The structural intervention distance, against hand cases, a brute force and R's SID."""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from causalbase.graph import DAG
from causalbase.metrics import shd, sid


def _random_dag(rng: np.random.Generator, p: int, density: float = 0.4) -> DAG:
    perm = rng.permutation(p)
    upper = np.triu(rng.random((p, p)) < density, k=1).astype(int)
    amat = np.zeros((p, p), dtype=int)
    amat[np.ix_(perm, perm)] = upper
    return DAG.from_amat(amat)


def test_a_graph_against_itself_is_zero() -> None:
    for edges in ([(0, 1), (1, 2), (2, 3)], [(0, 1), (0, 2), (1, 3), (2, 3)], []):
        g = DAG.from_edges(4, edges)
        assert sid(g, g.copy()) == 0


def test_can_be_zero_when_the_graphs_differ() -> None:
    # The shortcut 0 -> 2 costs one in SHD and misleads no adjustment.
    truth = DAG.from_edges(3, [(0, 1), (1, 2)])
    with_shortcut = DAG.from_edges(3, [(0, 1), (1, 2), (0, 2)])
    assert shd(truth, with_shortcut) == 1
    assert sid(truth, with_shortcut) == 0


def test_counts_both_pairs_of_a_reversed_edge() -> None:
    assert sid(DAG.from_edges(2, [(0, 1)]), DAG.from_edges(2, [(1, 0)])) == 2


def test_the_empty_graph_against_a_confounded_truth() -> None:
    # Only the two queries whose treatment is the root 2 are right with no adjustment.
    truth = DAG.from_edges(3, [(2, 0), (2, 1), (0, 1)])
    assert sid(truth, DAG(3)) == 4


def test_rejects_mismatched_sizes() -> None:
    with pytest.raises(ValueError, match="node counts differ"):
        sid(DAG(3), DAG(4))


# A brute force from the definitions: d-separation by enumerating every path of
# the moralised ancestral graph, and the adjustment criterion read literally.


def _ancestors(dag: DAG, nodes: set[int]) -> set[int]:
    out, stack = set(nodes), list(nodes)
    while stack:
        for u in dag.parents(stack.pop()):
            if u not in out:
                out.add(u)
                stack.append(u)
    return out


def _d_separated(dag: DAG, x: int, y: int, z: set[int]) -> bool:
    keep = _ancestors(dag, {x, y} | z)
    nbrs: dict[int, set[int]] = {v: set() for v in keep}
    for v in keep:
        pa = [u for u in dag.parents(v) if u in keep]
        for u in pa:
            nbrs[u].add(v)
            nbrs[v].add(u)
        for a, b in itertools.combinations(pa, 2):
            nbrs[a].add(b)
            nbrs[b].add(a)
    seen, stack = {x}, [x]
    while stack:
        for w in nbrs[stack.pop()]:
            if w not in seen and w not in z:
                seen.add(w)
                stack.append(w)
    return y not in seen


def _descendants(dag: DAG, x: int) -> set[int]:
    out, stack = set(), [x]
    while stack:
        for c in dag.children(stack.pop()):
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def _brute_sid(true: DAG, est: DAG) -> int:
    p = true.num_nodes
    wrong = 0
    for x in range(p):
        z = set(est.parents(x))
        for y in range(p):
            if x == y:
                continue
            if y in z:
                wrong += y in _descendants(true, x)
                continue
            on_path = {w for w in _descendants(true, x) if w == y or y in _descendants(true, w)}
            forbidden = set(on_path)
            for w in on_path:
                forbidden |= _descendants(true, w)
            if z & forbidden:
                wrong += 1
                continue
            kept = [
                (a, b) for a in range(p) for b in true.children(a) if not (a == x and b in on_path)
            ]
            cut = DAG.from_edges(p, kept)
            wrong += not _d_separated(cut, x, y, z)
    return wrong


@given(st.integers(min_value=2, max_value=7), st.integers(min_value=0, max_value=2**20))
@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_matches_a_brute_force_from_the_definitions(p: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    truth, est = _random_dag(rng, p), _random_dag(rng, p)
    assert sid(truth, est) == _brute_sid(truth, est)


R_SCRIPT = """
suppressPackageStartupMessages(library(SID))
payload <- jsonlite::fromJSON("{infile}", simplifyVector = FALSE)
out <- numeric(length(payload))
for (i in seq_along(payload)) {
  p <- payload[[i]]$p
  g <- matrix(unlist(payload[[i]]$truth), nrow = p, byrow = TRUE)
  h <- matrix(unlist(payload[[i]]$est), nrow = p, byrow = TRUE)
  out[i] <- structIntervDist(g, h)$sid
}
cat(jsonlite::toJSON(out))
"""
CHECK = (
    'q(status = if (requireNamespace("SID", quietly=TRUE) '
    '&& requireNamespace("jsonlite", quietly=TRUE)) 0 else 1)'
)


def _r_env() -> dict[str, str]:
    """The environment without this Python's folders on PATH, whose DLLs can crash R on Windows."""
    prefix = os.path.normcase(sys.prefix)
    path = [
        d
        for d in os.environ.get("PATH", "").split(os.pathsep)
        if not os.path.normcase(d).startswith(prefix)
    ]
    return {**os.environ, "PATH": os.pathsep.join(path)}


def _rscript() -> str | None:
    exe = shutil.which("Rscript")
    if exe is None:
        return None
    probe = subprocess.run(  # noqa: S603
        [exe, "-e", CHECK], capture_output=True, check=False, env=_r_env()
    )
    return exe if probe.returncode == 0 else None


RSCRIPT = _rscript()


@pytest.mark.skipif(RSCRIPT is None, reason="needs R with the SID and jsonlite packages")
def test_agrees_with_the_r_package(tmp_path) -> None:
    rng = np.random.default_rng(0)
    pairs = [
        (_random_dag(rng, p, d), _random_dag(rng, p, d))
        for p in (3, 5, 8, 12)
        for d in (0.2, 0.5)
        for _ in range(5)
    ]
    payload = [
        {
            "p": t.num_nodes,
            "truth": t.adjacency().astype(int).tolist(),
            "est": e.adjacency().astype(int).tolist(),
        }
        for t, e in pairs
    ]
    assert RSCRIPT is not None
    infile = tmp_path / "pairs.json"
    infile.write_text(json.dumps(payload))
    script = tmp_path / "sid.R"
    script.write_text(R_SCRIPT.replace("{infile}", infile.as_posix()))
    run = subprocess.run(  # noqa: S603
        [RSCRIPT, str(script)], capture_output=True, text=True, check=True, env=_r_env()
    )
    expected = json.loads(run.stdout)
    assert [sid(t, e) for t, e in pairs] == [int(v) for v in expected]
