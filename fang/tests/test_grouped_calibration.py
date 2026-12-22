import numpy as np
import pytest

from fang.config import load_config
from fang.errors import DataDiversityError
from fang.stacking import fit_base


@pytest.mark.parametrize("stars", [10, 3])
def test_svm_calibration_keeps_whole_stars(stars):
    groups = np.repeat(np.arange(stars), 2)
    y = np.tile([0, 1], stars)
    X = np.random.default_rng(42).normal(size=(len(y), 3))
    fitted = fit_base("svm_rbf", {}, X, y, groups, load_config(name="recipe-v6"))
    splits = fitted.estimator.cv
    assert len(splits) == min(5, stars)
    for train, test in splits:
        assert set(groups[train]).isdisjoint(groups[test])
    assert sorted(np.concatenate([test for _, test in splits])) == list(range(len(y)))


def test_calibration_never_falls_back_to_row_splits():
    with pytest.raises(DataDiversityError, match="calibration"):
        fit_base(
            "svm_rbf", {}, np.arange(12).reshape(6, 2), np.array([1, 1, 0, 0, 0, 0]),
            np.repeat(np.arange(3), 2), load_config(name="recipe-v6"),
        )
