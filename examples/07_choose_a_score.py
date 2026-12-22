"""
Choose a score
==============

Every estimator takes the score by name. On categorical data there are three:
BDeu (the default), the log marginal likelihood under a Dirichlet prior; BDs
(Scutari, 2016), which spreads the same prior over the parent configurations
seen in the data only; and BIC, the penalised log likelihood. Here XGES learns
alarm (37 variables) with each of them from samples of growing size, ten of
each, since one sample says little.
"""

import matplotlib.pyplot as plt
import pandas as pd

from causalbase import XGES
from causalbase.datasets import load_alarm
from causalbase.graph import dag_to_cpdag
from causalbase.io import forward_sample
from causalbase.metrics import shd
from causalbase.plot import set_style

network = load_alarm().network
truth = dag_to_cpdag(network.dag)
held_out = forward_sample(network, n=5000, seed=1000)

rows = []
for n in [250, 500, 1000, 2500, 5000, 10000]:
    for seed in range(10):
        data = forward_sample(network, n=n, seed=seed)
        for label, criterion in {
            "BDeu": "bdeu",
            "BDs": "bds",
            "BIC": "bic",
        }.items():
            model = XGES(criterion).fit(data)
            rows.append(
                (label, n, shd(truth, model.cpdag_), model.score(held_out))
            )
results = pd.DataFrame(rows, columns=["Score", "Rows", "SHD", "Held-out"])

# %%
# How close each gets to the truth: the mean SHD, and the middle half of the ten
# samples. :func:`~causalbase.plot.set_style` gives a figure of one's own the
# look of those of the library.

set_style()
fig, ax = plt.subplots(figsize=(6.6, 3.9))
for label, group in results.groupby("Score", sort=False):
    sizes = group.groupby("Rows")["SHD"]
    mean = sizes.mean()
    line = ax.plot(
        mean.index, mean, marker="o", markeredgecolor="white", label=label
    )[0]
    ax.fill_between(
        mean.index,
        sizes.quantile(0.25),
        sizes.quantile(0.75),
        alpha=0.15,
        lw=0,
    )
ax.set_xscale("log")
ax.set_xticks(mean.index, [f"{n:,}" for n in mean.index])
ax.minorticks_off()
ax.set_ylim(0)
ax.set_xlabel("Rows")
ax.set_ylabel("SHD to the true class")
ax.legend()

# %%
# BDeu and BDs learn almost the same networks. BIC, whose penalty grows with the
# number of parameters of each family, needs several times as many rows to get
# as close.
#
# Without the true network
# ------------------------
#
# That is what one has with data of one's own. ``score(X)`` is the mean log
# likelihood of rows that were not used to learn, and needs no truth. It puts
# the scores in the same order as the SHD does, so rows held out are a way to
# choose, the higher the better.

results.pivot_table(
    index="Rows", columns="Score", values="Held-out", sort=False
).round(3)

# %%
# BDs differs from BDeu only where some parent configurations never occur,
# which is common with few rows and many parents. It is not score-equivalent:
# two DAGs of one equivalence class may score differently, which a search over
# classes such as XGES does not expect. The searches notice when they come back
# to a graph they have left, so they always end, but the searches over DAGs and
# orders, which score DAGs directly, are a more natural match for it.
