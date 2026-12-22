"""The warnings for data of the other kind than the estimator reads."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalbase import GES, PC
from causalbase.data import as_continuous, as_discrete


@pytest.fixture(scope="module")
def real():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    x[:, 2] += x[:, 0]
    return pd.DataFrame(x, columns=["a", "b", "c"])


@pytest.mark.parametrize("model", [GES(), PC(test="chisq")], ids=["GES", "PC"])
def test_real_numbers_read_as_categories_warn(model, real):
    mixed = real.assign(b=(real["b"] > 0).astype(int))
    with pytest.warns(UserWarning, match=r"'a', 'c' .*category.*gaussian_bic.*fisherz"):
        model.fit(mixed)


@pytest.mark.parametrize(
    "model", [GES(criterion="gaussian_bic"), PC(test="fisherz")], ids=["GES", "PC"]
)
def test_codes_read_as_real_numbers_warn(model, real):
    codes = (real > 0).astype(int) + (real > 1).astype(int)
    with pytest.warns(UserWarning, match=r"few whole numbers.*bdeu.*chisq"):
        model.fit(codes)


def test_data_of_the_right_kind_do_not_warn(real):
    codes = (real > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GES().fit(codes)
        GES().fit(codes.astype(float))
        GES().fit(as_discrete(real.iloc[:40]))  # encoded on purpose
        GES(criterion="gaussian_bic").fit(real)
        GES(criterion="gaussian_bic").fit(codes.assign(a=real["a"]))  # one is a real number
        GES(criterion="gaussian_bic").fit(as_continuous(codes))
        PC(test="fisherz").fit(real)
