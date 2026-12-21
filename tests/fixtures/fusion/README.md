# Fusion similarity fixtures

`pairs.json` holds 54 pairs of DAGs over the variables of 35 benchmark networks (22 to 70 variables), with the exact fusion similarity of each pair. The DAGs were learned by GES from samples of 500, 1000 or 5000 cases of the network, or are the network itself or a consensus of ten learned DAGs; each is a list of arcs `[parent, child]` over variable indices.

The value of every pair was obtained twice outside causalbase, and both agree: by a Java search over the sets of variables with a long budget, and by a CP-SAT model solved to optimality. **Do not regenerate the values with `causalbase.metrics.fsim`**: that would make the test compare the function against itself.

`largest_part` is the size of the largest connected part left once the variables that can close the order are removed. The first 30 pairs have parts of up to 20 variables, which the default search settles; the other 24 have a part of 21 to 28 variables, which goes to the solver.
