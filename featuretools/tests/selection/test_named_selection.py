"""String feature names and object definitions should produce matching outputs."""
import pandas as pd

from featuretools.selection.selection import remove_low_information_features
from featuretools.selection.variance_selection import (
    select_high_variance_features,
    select_percent_null,
)
from featuretools.variable_types.variable import Discrete, Numeric


class Definition(object):
    def __init__(self, name, variable_type):
        self.name = name
        self.variable_type = variable_type

    def get_name(self):
        return self.name


def test_low_information_supports_the_documented_names():
    matrix = pd.DataFrame({'empty': [None, None], 'constant': [1, 1], 'varied': ['a', 'b']})
    result, features = remove_low_information_features(matrix, ['empty', 'constant', 'varied'])
    assert result.columns.tolist() == features == ['varied']


def test_null_selection_accepts_names_and_preserves_forced_columns():
    matrix = pd.DataFrame({'sparse': [None, None], 'mixed': [None, 1], 'value': [1, 2]})
    result, features = select_percent_null(matrix, ['sparse', 'mixed', 'value'], 0.5, keep=['sparse'])
    assert result.columns.tolist() == features == ['sparse', 'value']


def test_variance_and_category_selection_do_not_duplicate_forced_columns():
    matrix = pd.DataFrame({'kind': ['a', 'b', 'c'], 'measure': [1, 2, 3], 'fixed': [1, 1, 1]})
    objects = [Definition('kind', Discrete), Definition('measure', Numeric), Definition('fixed', Numeric)]
    for features in (['kind', 'measure', 'fixed'], objects, None):
        result = select_high_variance_features(matrix, features, categorical_nunique_ratio=0.5, keep=['kind'])
        if features is not None:
            result, selected = result
            assert len(selected) == 2
            assert selected[0] is features[0] and selected[1] is features[1]
        assert result.columns.tolist() == ['kind', 'measure']


def test_unlisted_columns_are_not_added_by_the_category_pass():
    matrix = pd.DataFrame({'kind': ['a', 'b'], 'hidden': ['x', 'y'], 'zero': [0, 0]})
    result, names = select_high_variance_features(matrix, ['kind', 'zero'], categorical_nunique_ratio=0.1)
    assert result.columns.tolist() == names == ['kind']


def test_null_selection_without_definitions_returns_a_data_frame():
    matrix = pd.DataFrame({'empty': [None, None], 'mixed': [None, 2], 'fixed': [1, 1]})
    result = select_percent_null(matrix)
    assert result.columns.tolist() == ['mixed', 'fixed']
    assert result.index.equals(matrix.index)
