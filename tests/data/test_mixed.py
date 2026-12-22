"""Tables whose columns are some amounts and some categories."""

import numpy as np
import pandas as pd
import pytest

from causalbase.data import (
    ContinuousDataset,
    MixedDataset,
    as_continuous,
    as_discrete,
    as_mixed,
)


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "age": [30, 41, 25, 60],
            "sex": ["m", "f", "f", "m"],
            "smokes": [True, False, True, True],
            "stage": pd.Categorical([2, 1, 3, 2]),
            "weight": [70.5, 60.2, 55.0, 80.1],
        }
    )


def test_the_type_of_a_column_says_what_it_holds(frame):
    data = as_mixed(frame)
    assert data.names == ("age", "sex", "smokes", "stage", "weight")
    assert data.discrete.tolist() == [False, True, True, True, False]
    assert data.categories == (None, ("f", "m"), ("False", "True"), ("1", "2", "3"), None)
    assert data.values[:, 1].tolist() == [1, 0, 0, 1]
    assert data.values[:, 3].tolist() == [1, 0, 2, 1]
    assert data.values[:, 0].tolist() == [30, 41, 25, 60]
    assert (data.n_rows, data.n_vars) == (4, 5)


def test_a_column_of_numbers_can_be_declared_categorical(frame):
    data = MixedDataset.from_pandas(frame, discrete=["age"])
    assert data.categories[0] == ("25", "30", "41", "60")
    with pytest.raises(ValueError, match="'height'"):
        MixedDataset.from_pandas(frame, discrete=["height"])


def test_arrays_and_the_other_datasets(frame):
    numbers = as_mixed(np.arange(6.0).reshape(3, 2))
    assert numbers.names == ("x0", "x1") and not numbers.discrete.any()
    objects = as_mixed(np.array([[1.5, "u"], [2.5, "v"]], dtype=object))
    assert objects.discrete.tolist() == [False, True]
    assert not as_mixed(as_continuous(np.ones((2, 2)))).discrete.any()
    codes = as_mixed(as_discrete(frame[["sex", "smokes"]]))
    assert codes.categories == (("f", "m"), ("False", "True"))
    assert as_mixed(numbers) is numbers


def test_other_rows_take_the_levels_of_the_first(frame):
    data = as_mixed(frame)
    again = as_mixed(frame.iloc[:2], data.categories)
    assert again.categories == data.categories
    np.testing.assert_array_equal(again.values, data.values[:2])
    np.testing.assert_array_equal(data.subset(np.array([0, 1])).values, data.values[:2])
    with pytest.raises(ValueError, match=r"'sex'.*'x'"):
        as_mixed(frame.assign(sex="x"), data.categories)


@pytest.mark.parametrize(
    "change,message",
    [
        ({"weight": [1.0, np.nan, 2.0, 3.0]}, "'weight'"),
        ({"sex": ["m", None, "f", "f"]}, "'sex'"),
        ({"weight": [1.0, np.inf, 2.0, 3.0]}, "'weight'"),
        ({"age": pd.date_range("2020-01-01", periods=4)}, "'age'.*date"),
    ],
)
def test_what_cannot_be_read_is_named(frame, change, message):
    with pytest.raises(ValueError, match=message):
        as_mixed(frame.assign(**change))


def test_codes_must_have_a_level():
    with pytest.raises(ValueError, match="'u'"):
        MixedDataset(np.array([[2.0], [0.0]]), ["u"], [("a", "b")])
    with pytest.raises(ValueError, match="'u'"):
        MixedDataset(np.array([[0.5], [0.0]]), ["u"], [("a", "b")])
    with pytest.raises(ValueError, match="2 entries"):
        MixedDataset(np.zeros((2, 2)), ["u", "v"], [None])


def test_repr(frame):
    assert repr(as_mixed(frame)) == (
        "MixedDataset(n_rows=4, n_vars=5, discrete=['sex', 'smokes', 'stage'])"
    )
    assert isinstance(as_continuous(np.ones((2, 1))), ContinuousDataset)
