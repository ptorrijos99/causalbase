"""
How much one variable changes another
=====================================

A graph says what causes what; an effect says how much. This example estimates
effects with a known graph, with one learned from the data, which leaves some
directions open, and when a variable that matters was not measured.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from causalbase import XGES
from causalbase.effects import adjustment_set, possible_effects, total_effect
from causalbase.exceptions import NotIdentifiedError
from causalbase.graph import DAG
from causalbase.plot import plot_graph

# %%
# The data
# --------
#
# In this made-up study, stress makes people sleep less and drink more coffee,
# and exercise and salt act on blood pressure too. Sleep lowers pressure by 2
# units an hour, part of it by way of weight.

names = ["Stress", "Sleep", "Coffee", "Exercise", "Weight", "Salt", "Pressure"]
truth = DAG.from_edges(7, [(0, 1), (0, 2), (0, 6), (1, 4), (1, 6), (3, 4), (4, 6), (5, 6)])

rng = np.random.default_rng(0)
n = 1000
stress = rng.normal(size=n)
sleep = 7 - 0.8 * stress + rng.normal(0, 0.8, n)
coffee = 2 + 0.7 * stress + rng.normal(0, 0.8, n)
exercise = 3 + rng.normal(size=n)
weight = 75 - 1.0 * (sleep - 7) - 1.5 * (exercise - 3) + rng.normal(0, 1.5, n)
salt = 8 + rng.normal(size=n)
pressure = 120 + 2 * stress - 1.2 * (sleep - 7) + 0.8 * (weight - 75) + salt + rng.normal(0, 2, n)
study = pd.DataFrame(
    dict(zip(names, [stress, sleep, coffee, exercise, weight, salt, pressure], strict=True))
)

# %%
# With a known graph
# ------------------
#
# People who sleep less also have more stress, which raises pressure by itself,
# so comparing them as they come makes sleep look better than it is.

slope = np.polyfit(study["Sleep"], study["Pressure"], 1)[0]
print(f"As they come: {slope:.2f} units per hour of sleep")
print(f"Adjusted: {total_effect(truth, study, 'Sleep', 'Pressure')}")

# %%
# ``adjustment_set`` chose what to adjust for. Stress has to be there. Exercise
# and salt do not, but they explain part of the pressure, which makes the
# estimate more precise. Weight must not be, since it is one of the ways by which
# sleep acts.

chosen = adjustment_set(truth, names.index("Sleep"), names.index("Pressure"))
print([names[v] for v in sorted(chosen)])

# %%
# With a graph learned from the data
# ----------------------------------
#
# The data do not tell whether stress keeps people awake or bad nights cause
# stress: those edges have no arrowhead.

model = XGES(criterion="gaussian_bic").fit(study)
plot_graph(model, title="Learned from the data")

# %%
# ``possible_effects`` gives one estimate for each answer that the graph leaves
# open. Here sleep lowers pressure in all of them, and what is in doubt is by how
# much.

for effect in possible_effects(model.cpdag_, study, "Sleep", "Pressure"):
    print(effect)

# %%
# The same for every variable, next to the true effects:

true = {"Stress": 3.6, "Sleep": -2, "Coffee": 0, "Exercise": -1.2, "Weight": 0.8, "Salt": 1}
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for row, cause in enumerate(true):
    for effect in possible_effects(model.cpdag_, study, cause, "Pressure"):
        low, high = effect.interval()
        ax.plot([low, high], [row, row], color="#4C72B0", lw=2)
        ax.plot(effect.value, row, "o", color="#4C72B0", label="Possible effect")
    ax.plot(true[cause], row, "x", color="#C44E52", ms=9, mew=2, label="True effect")
ax.axvline(0, color="grey", lw=1)
ax.set_yticks(range(len(true)), true)
ax.invert_yaxis()
ax.set_xlabel("Effect on pressure, per unit")
handles = dict(zip(*reversed(ax.get_legend_handles_labels()), strict=True))
ax.legend(handles.values(), handles.keys())

# %%
# When something was not measured
# -------------------------------
#
# If nobody recorded stress, no adjustment gives the effect of sleep, and more
# rows would not help. ``total_effect`` says so instead of giving a number.

try:
    total_effect(truth, study, "Sleep", "Pressure", exclude=["Stress"])
except NotIdentifiedError as error:
    print(error)
