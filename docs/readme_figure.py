"""Draw the figure at the top of the README: python docs/readme_figure.py."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from causalbase import OrderSearch  # noqa: E402
from causalbase.datasets import load_insurance  # noqa: E402
from causalbase.graph import dag_to_cpdag  # noqa: E402
from causalbase.metrics import shd  # noqa: E402
from causalbase.plot import plot_graph  # noqa: E402

bundle = load_insurance()
model = OrderSearch(time_limit=None, max_iter=10, random_state=0).fit(bundle.data)
errors = shd(dag_to_cpdag(bundle.truth), model.cpdag_)
ax = plot_graph(
    model,
    truth=bundle.truth,
    title=f"Insurance, learned by OrderSearch from 5000 rows (SHD {errors})",
)
out = Path(__file__).parent / "_static" / "readme_graph.png"
out.parent.mkdir(exist_ok=True)
ax.figure.savefig(out, dpi=130, facecolor="white")
print(out)
