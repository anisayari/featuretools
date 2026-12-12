"""Encoding regressions using small, explicit feature definitions."""
import pandas as pd
import pytest

from featuretools.synthesis.encode_features import encode_features
from featuretools.variable_types.variable import Discrete


class Column(object):
    variable_type = Discrete

    def __init__(self, name, outputs=1):
        self.name = name
        self.number_output_features = outputs

    def get_name(self):
        return self.name

    def get_feature_names(self):
        if self.number_output_features == 1:
            return [self.name]
        return [self.name + "__{}".format(i) for i in range(self.number_output_features)]

    def __eq__(self, label):
        return Column("{} = {}".format(self.name, label))

    def isin(self, labels):
        return self

    def NOT(self):
        return self

    def rename(self, name):
        return Column(name)


@pytest.mark.parametrize('name', ['category', 'index', 'count', 'level_0'])
def test_frequencies_win_before_lexical_ties(name):
    matrix = pd.DataFrame({name: ['a', 'b', 'a', 'b', 'z', None]}, index=[4, 4, 5, 6, 9, 10])
    encoded, definitions = encode_features(matrix, [Column(name)], top_n=2)
    assert list(encoded.columns) == [name + ' = b', name + ' = a', name + ' is unknown']
    assert list(encoded.columns) == [definition.get_name() for definition in definitions]
    assert encoded.iloc[:, 2].tolist() == [0, 0, 0, 0, 1, 1]
    assert (encoded.sum(axis=1) == 1).all()
    assert matrix.columns.tolist() == [name]
    assert encoded.index.equals(matrix.index)


def test_unused_categories_do_not_create_empty_indicators():
    matrix = pd.DataFrame({'kind': pd.Categorical(['x', 'x', None], categories=['x', 'y'])})
    encoded, _ = encode_features(matrix, [Column('kind')])
    assert encoded.columns.tolist() == ['kind = x', 'kind is unknown']
    assert encoded.iloc[2].tolist() == [0, 1]


@pytest.mark.skipif(not hasattr(pd, 'NA'), reason='Requires pandas nullable string arrays')
def test_nullable_values_belong_to_unknown():
    matrix = pd.DataFrame({'code': pd.Series(['a', pd.NA, 'a'], dtype='string')})
    encoded, _ = encode_features(matrix, [Column('code')])
    assert encoded['code = a'].tolist() == [1, 0, 1]
    assert encoded['code is unknown'].tolist() == [0, 1, 0]


def test_multiple_outputs_and_pass_through_columns_appear_once():
    matrix = pd.DataFrame({'top__0': ['a', 'b'], 'top__1': ['b', 'a'], 'label': ['01', '02']})
    feature = Column('top', outputs=2)
    encoded, definitions = encode_features(matrix, [feature])
    assert encoded.columns.tolist() == ['top__0', 'top__1', 'label']
    assert definitions[0] is feature
    assert encoded['label'].tolist() == ['01', '02']


def test_unselected_string_ids_are_not_coerced_to_numbers():
    matrix = pd.DataFrame({'id': ['01', '02']})
    encoded, _ = encode_features(matrix, [Column('id')], to_encode=[])
    assert encoded.equals(matrix)


def test_collisions_do_not_overwrite_data_even_in_place():
    matrix = pd.DataFrame({'kind': ['a', 'a'], 'code': ['x', 'y'], 'code is unknown': [1, 2]})
    before = matrix.copy()
    with pytest.raises(ValueError, match='already exists'):
        encode_features(matrix, [Column('kind'), Column('code')], inplace=True)
    assert matrix.equals(before)


def test_inplace_updates_the_input_and_unknown_can_be_omitted():
    matrix = pd.DataFrame({'kind': ['a', 'b', 'a']})
    encoded, _ = encode_features(matrix, [Column('kind')], top_n=1, include_unknown=False, inplace=True)
    assert matrix.equals(encoded)
    assert encoded['kind = a'].tolist() == [1, 0, 1]


@pytest.mark.parametrize('top_n', [True, -1, 0.5])
def test_bad_limit_is_rejected(top_n):
    with pytest.raises(ValueError, match='top_n'):
        encode_features(pd.DataFrame({'code': ['x']}), [Column('code')], top_n=top_n)


def test_zero_limit_allows_unknown_only_output_and_nullable_all_missing():
    matrix = pd.DataFrame({'kind': [None, None]})
    encoded, definitions = encode_features(matrix, [Column('kind')], top_n=0)
    assert list(encoded.columns) == ['kind is unknown']
    assert len(definitions) == 1
    assert encoded.iloc[:, 0].tolist() == [1, 1]


def test_missing_feature_is_detected_before_mutating_input():
    matrix = pd.DataFrame({'kind': ['one', 'two']})
    original = matrix.copy()
    with pytest.raises(AssertionError, match='not found'):
        encode_features(matrix, [Column('kind'), Column('absent')], inplace=True)
    assert matrix.equals(original)
