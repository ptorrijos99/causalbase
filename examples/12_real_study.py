"""
A real study from start to finish
=================================

With data of one's own there is no true network to compare with. This example
goes through what there is to do then, on a real table: say what is known,
learn, ask how much of the graph would survive another sample, estimate
effects, and see what may be wrong. The data are those of 442 people with
diabetes (Efron et al., 2004), which scikit-learn includes: age, sex and six
measurements at the start, and how far the disease had progressed a year later.
"""

from sklearn.datasets import load_diabetes

from causalbase import FCI, XGES, Bootstrap, Knowledge
from causalbase.effects import possible_effects
from causalbase.plot import plot_edges, plot_effects, plot_graph

# %%
# Prepare the table
# -----------------
#
# Two columns are left out: total cholesterol, which here is LDL plus HDL plus
# a fifth of the triglycerides, and its ratio to HDL. With them, learning
# would find the arithmetic instead of the biology. Sex comes as a number, and
# has to be marked as a category.

study = load_diabetes(as_frame=True, scaled=False).frame
study = study.drop(columns=["s1", "s4"]).rename(
    columns={
        "age": "Age",
        "sex": "Sex",
        "bmi": "BMI",
        "bp": "Pressure",
        "s2": "LDL",
        "s3": "HDL",
        "s5": "Triglycerides",
        "s6": "Glucose",
        "target": "Progression",
    }
)
study["Sex"] = study["Sex"].astype(int).astype("category")
measured = ["BMI", "Pressure", "LDL", "HDL", "Triglycerides", "Glucose"]
means, deviations = study[measured].mean(), study[measured].std()
study[measured] = (study[measured] - means) / deviations
study.head()

# %%
# Say what is known
# -----------------
#
# Nothing measured at the start changes one's age or sex, and what happened a
# year later changes nothing before it.

known = Knowledge(tiers=[["Age", "Sex"], measured, ["Progression"]])
estimator = XGES(criterion="mixed_bic", degree=1, knowledge=known)

# %%
# Learn
# -----
#
# ``"mixed_bic"`` takes amounts and categories together, and ``degree=1`` keeps
# to straight lines, which is as much as 442 rows can support.

model = estimator.fit(study)
plot_graph(model, title="Learned from 442 people")

# %%
# How much of it to believe
# -------------------------
#
# The drawing looks equally sure of every arc, and it should not. Learning again
# from 200 resamples of the rows tells them apart.

resampled = Bootstrap(estimator, n_resamples=200, random_state=0).fit(study)
plot_edges(resampled, top=18)

# %%
# BMI, triglycerides and blood pressure are next to the progression in nearly
# every graph, and the order in time gives the direction. Between the
# measurements themselves, the edges come back but their directions flip from
# one resample to the next: the data say that BMI and HDL go together, not which
# one moves the other. A graph drawn from this table should say the same: the
# edges of at least 80 % of the graphs, with a direction only if more than 90 %
# of those agree on it.

names = list(resampled.feature_names_in_)
plot_graph(
    resampled.graph(0.8, agreement=0.9), names=names, title="What comes back"
)

# %%
# How much each one matters
# -------------------------
#
# Each measurement was divided by its standard deviation, so the effects can be
# compared: how many points the progression, which goes from 25 to 346, changes
# for one standard deviation more.

effects = {
    cause: possible_effects(model.cpdag_, study, cause, "Progression")
    for cause in measured
}
ax = plot_effects(effects)
ax.set_xlabel(
    "Points of progression per standard deviation, with 95 % intervals"
)

# %%
# The graph leaves open whether triglycerides act on BMI or the other way round,
# and each answer gives its own effect. Both stay well above zero. The intervals
# take the graph as known: with directions as unsure as those above, the true
# doubt is wider.
#
# What may be missing
# -------------------
#
# All of this takes every common cause to be in the table. Diet, treatment and
# genes are not. :class:`~causalbase.constraint.FCI` does without that
# assumption, and an edge with two arrowheads is one that it puts down to
# something unmeasured.

fci = FCI(test="mixed", alpha=0.01, knowledge=known).fit(study)
plot_graph(fci, title="FCI")

# %%
# FCI keeps BMI, triglycerides and pressure next to the progression, but reads
# the three links as common causes that nobody recorded. So the table supports
# that these three foretell how the disease goes, and by how much, and does not
# settle that lowering them would slow it. For that one needs the missing
# variables, or an experiment.

# sphinx_gallery_thumbnail_number = 4
