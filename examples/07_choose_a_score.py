"""
Choose a score
==============

Every estimator takes the score by name. On categorical data there are three:
BDeu (the default), the log marginal likelihood under a Dirichlet prior; BDs
(Scutari, 2016), which spreads the same prior over the parent configurations
seen in the data only; and BIC, the penalised log likelihood. Here GES learns
alarm (37 variables) with each of them from samples of growing size.
"""

import matplotlib.pyplot as plt
import numpy as np

from causalbase import GES
from causalbase.datasets import load_alarm
from causalbase.graph import dag_to_cpdag
from causalbase.metrics import shd

bundle = load_alarm()
frame = bundle.data.to_pandas()
truth = dag_to_cpdag(bundle.truth)

sizes = [300, 1000, 5000]
criteria = {"BDeu": "bdeu", "BDs": "bds", "BIC": "bic"}
errors = {
    label: [shd(truth, GES(criterion).fit(frame.iloc[:n]).cpdag_) for n in sizes]
    for label, criterion in criteria.items()
}
errors

# %%
# BDeu and BDs learn almost the same networks. BIC, whose penalty grows with
# the number of parameters of each family, is much further from the truth with
# few rows; with 5000 rows the three are close.

colors = ["#257de0", "#f47230", "#00b894"]
x = np.arange(len(sizes))
width = 0.26
fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
for k, (label, values) in enumerate(errors.items()):
    ax.bar(x + (k - 1) * width, values, width - 0.03, label=label, color=colors[k])
ax.set_xticks(x, [f"{n} rows" for n in sizes])
ax.set_ylabel("SHD to the true CPDAG")
ax.set_facecolor("#eef1f6")
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
ax.grid(axis="y", color="white", linewidth=1.1)
ax.set_axisbelow(True)
ax.legend(frameon=False)

# %%
# BDs differs from BDeu only where some parent configurations never occur,
# which is common with few rows and many parents. It is not score-equivalent:
# two DAGs of one equivalence class may score differently, which a search over
# classes such as GES does not expect. The searches stop if they come back to
# a graph they have left, so they always end, but the searches over DAGs and
# orders, which score DAGs directly, are a more natural match for it.
