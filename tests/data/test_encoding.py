"""How the columns of a frame become codes, against the plain definition."""

import warnings

import numpy as np
import pandas as pd
import pytest

from causalbase.data import DiscreteDataset

COLUMNS = {
    "int": pd.Series([3, 1, 2, 10, 1]),
    "float": pd.Series([0.5, 2.0, 1e-7, 2.0, 0.1]),
    "bool": pd.Series([True, False, True, True, False]),
    "text": pd.Series(["b", "a", "None", "a", "NA"]),
    "mixed": pd.Series([1, "1", True, 1.0, "x"], dtype=object),
    "category": pd.Series(["lo", "hi", "lo", "mid", "hi"]).astype(
        pd.CategoricalDtype(["lo", "mid", "hi", "unused"], ordered=True)
    ),
    "coded category": pd.Series([2, 1, 2, 2, 1]).astype("category"),
    "date": pd.Series(pd.to_datetime(["2020-01-02", "2020-01-01"] * 2 + ["2021-01-01"])),
    "nullable": pd.Series([1, 2, 1, 2, 3], dtype="Int64"),
}


@pytest.mark.parametrize("name", COLUMNS)
def test_a_column_is_encoded_by_the_text_of_its_values(name) -> None:
    column = COLUMNS[name]
    labels = [str(v) for v in column.astype(str)]
    levels = sorted(set(labels))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = DiscreteDataset.from_pandas(pd.DataFrame({"a": column}))
        given = DiscreteDataset.from_pandas(pd.DataFrame({"a": column}), [["zzz", *levels]])
    assert data.categories == (tuple(levels),)
    assert data.values[:, 0].tolist() == [levels.index(v) for v in labels]
    assert given.values[:, 0].tolist() == [levels.index(v) + 1 for v in labels]


@pytest.mark.parametrize("name", COLUMNS)
def test_missing_and_unknown_values_are_refused(name) -> None:
    column = COLUMNS[name]
    with warnings.catch_warnings(), pytest.raises(ValueError, match="outside its levels"):
        warnings.simplefilter("error")
        DiscreteDataset.from_pandas(pd.DataFrame({"a": column}), [[str(column.iloc[0])]])
    if name != "bool":
        missing = column.where(np.arange(5) > 0)
        with pytest.raises(ValueError, match="missing"):
            DiscreteDataset.from_pandas(pd.DataFrame({"a": missing}))
