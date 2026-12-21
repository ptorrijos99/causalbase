"""Record what causal-learn's PC and CD-NOD learn on the problems of ``tests/_constraint_data.py``.

Run from the repository root with causal-learn installed (0.1.4.4 recorded the
file); it writes ``graphs.json`` next to this script. Never record it from
causalbase: the test would then compare causalbase with itself.
"""

from __future__ import annotations

import json
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from causallearn.search.ConstraintBased.CDNOD import cdnod  # noqa: E402
from causallearn.search.ConstraintBased.PC import pc  # noqa: E402

from _constraint_data import cases, problem  # noqa: E402


def _edges(graph: np.ndarray) -> dict[str, list[list[int]]]:
    """causal-learn's G[j, i] = 1, G[i, j] = -1 is i -> j; -1 both ways is i - j."""
    n = len(graph)
    directed = [
        [i, j] for i in range(n) for j in range(n) if graph[i, j] == -1 and graph[j, i] == 1
    ]
    undirected = [
        [i, j] for i in range(n) for j in range(i + 1, n) if graph[i, j] == -1 and graph[j, i] == -1
    ]
    return {"directed": directed, "undirected": undirected}


def main() -> None:
    warnings.filterwarnings("ignore")
    records = []
    for case in cases():
        data = problem(case).astype(float)
        if case["method"] == "pc":
            cg = pc(data, case["alpha"], case["test"], show_progress=False)
        else:
            cg = cdnod(data[:, :-1], data[:, -1:], case["alpha"], case["test"], show_progress=False)
        records.append({**case, **_edges(cg.G.graph)})
    # One case per line, so that a change shows as a one-line diff.
    lines = ",\n".join("  " + json.dumps(record) for record in records)
    head = json.dumps(version("causal-learn"))
    text = f'{{"causal-learn": {head}, "cases": [\n{lines}\n]}}\n'
    (HERE / "graphs.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
