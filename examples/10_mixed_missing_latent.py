"""
Amounts and categories, missing values and an unobserved cause
==============================================================

Tables from surveys and clinics mix ages and incomes with sexes and
diagnoses, have gaps, and leave out variables that matter. This example learns
from one of them: ``criterion="mixed_bic"`` and ``test="mixed"`` take both
kinds of column, ``missing="em"`` learns from the values that are there, and
:class:`~causalbase.constraint.FCI` allows for causes that nobody recorded.
"""

import numpy as np
import pandas as pd

from causalbase import FCI, GES, PC
from causalbase.graph import DAG, dag_to_pag
from causalbase.metrics import shd
from causalbase.plot import plot_graphs

# %%
# The data
# --------
#
# In this made-up survey, age and the region where one lives decide how much
# one exercises, exercise lowers weight, and weight raises blood pressure,
# whose effect on being treated is not linear. Genes, which the survey does not
# have, raise both weight and glucose.

names = [
    "Age",
    "Region",
    "Exercise",
    "Weight",
    "Pressure",
    "Treated",
    "Glucose",
    "Diet",
    "Genes",
]
arcs = [(0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (7, 6), (8, 3), (8, 6)]
truth = DAG.from_edges(9, arcs)

rng = np.random.default_rng(0)
n = 5000
age = rng.normal(50, 12, n)
region = rng.choice(["North", "Centre", "South"], n)
slope = (
    pd.Series(region)
    .map({"North": 1.0, "Centre": 0.0, "South": -1.0})
    .to_numpy()
)
exercise = 4 - 0.05 * (age - 50) + slope + rng.normal(size=n)
genes = rng.normal(size=n)
weight = 75 - 3 * (exercise - 4) + 4 * genes + rng.normal(0, 3, n)
pressure = 120 + 1.2 * (weight - 75) + rng.normal(0, 6, n)
treated = rng.random(n) < 1 / (1 + np.exp(-(pressure - 128) / 5))
diet = rng.choice(["Low sugar", "High sugar"], n)
glucose = 95 + 8 * (diet == "High sugar") + 5 * genes + rng.normal(0, 5, n)

survey = pd.DataFrame(
    dict(
        zip(
            names,
            [age, region, exercise, weight, pressure, treated, glucose, diet],
            strict=False,
        )
    )
)
survey.head()

# %%
# A tenth of the answers are missing, so fewer than half of the rows are
# complete.

gaps = survey.mask(rng.random(survey.shape) < 0.1)
print(f"{len(gaps.dropna())} complete rows of {n}")

# %%
# Learn from what is there
# ------------------------
#
# The type of each column decides how it is read. GES and PC take every common
# cause to be in the table, so both explain what weight and glucose share with an
# arc, as if a lower glucose would change one's weight.

ges = GES(criterion="mixed_bic", missing="em").fit(gaps)
pc = PC(test="mixed", alpha=0.001, missing="em").fit(gaps)
plot_graphs([ges, pc], labels=["GES, mixed BIC", "PC, mixed test"])

# %%
# Allow for causes that are not there
# -----------------------------------
#
# FCI reads the same tests with less trust. An arrowhead on both ends says that
# neither variable causes the other, so something that is not in the table
# causes both; a circle, that the data do not tell.

fci = FCI(test="mixed", alpha=0.001, missing="em").fit(gaps)
plot_graphs([fci], labels=["FCI, mixed test"])

# %%
# ``causes`` answers for each pair: True, False, or None when the data do not
# tell.

pag = fci.pag_
column = {name: i for i, name in enumerate(survey.columns)}
for cause, effect in [
    ("Weight", "Glucose"),
    ("Glucose", "Weight"),
    ("Weight", "Pressure"),
]:
    print(
        f"{cause} causes {effect}: {pag.causes(column[cause], column[effect])}"
    )

# %%
# Since the true graph is known here, ``dag_to_pag`` gives what FCI would learn
# from tests that never err, with the genes left out.

print(
    "Edges that differ from the true PAG:",
    shd(dag_to_pag(truth, latent=[8]), pag),
)
