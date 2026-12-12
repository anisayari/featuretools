from itertools import chain

import pandas as pd
import pytest

from featuretools.utils import make_temporal_cutoffs


def test_make_temporal_cutoffs():
    instance_ids = pd.Series(range(10))
    cutoffs = pd.date_range(start='1/2/2015', periods=10, freq='1d')
    temporal_cutoffs_by_nwindows = make_temporal_cutoffs(instance_ids,
                                                         cutoffs,
                                                         window_size='1h',
                                                         num_windows=2)

    assert temporal_cutoffs_by_nwindows.shape[0] == 20
    actual_instances = chain.from_iterable([[i, i] for i in range(10)])
    actual_times = [
        '1/1/2015 23:00:00',
        '1/2/2015 00:00:00',
        '1/2/2015 23:00:00',
        '1/3/2015 00:00:00',
        '1/3/2015 23:00:00',
        '1/4/2015 00:00:00',
        '1/4/2015 23:00:00',
        '1/5/2015 00:00:00',
        '1/5/2015 23:00:00',
        '1/6/2015 00:00:00',
        '1/6/2015 23:00:00',
        '1/7/2015 00:00:00',
        '1/7/2015 23:00:00',
        '1/8/2015 00:00:00',
        '1/8/2015 23:00:00',
        '1/9/2015 00:00:00',
        '1/9/2015 23:00:00',
        '1/10/2015 00:00:00',
        '1/10/2015 23:00:00',
        '1/11/2015 00:00:00',
        '1/11/2015 23:00:00'
    ]
    actual_times = [pd.Timestamp(c) for c in actual_times]

    for computed, actual in zip(temporal_cutoffs_by_nwindows['instance_id'], actual_instances):
        assert computed == actual
    for computed, actual in zip(temporal_cutoffs_by_nwindows['time'], actual_times):
        assert computed == actual

    cutoffs = [pd.Timestamp('1/2/2015')] * 9 + [pd.Timestamp('1/3/2015')]
    starts = [pd.Timestamp('1/1/2015')] * 9 + [pd.Timestamp('1/2/2015')]
    actual_times = ['1/1/2015 00:00:00', '1/2/2015 00:00:00'] * 9
    actual_times += ['1/2/2015 00:00:00', '1/3/2015 00:00:00']
    actual_times = [pd.Timestamp(c) for c in actual_times]
    temporal_cutoffs_by_wsz_start = make_temporal_cutoffs(instance_ids,
                                                          cutoffs,
                                                          window_size='1d',
                                                          start=starts)

    for computed, actual in zip(temporal_cutoffs_by_wsz_start['instance_id'], actual_instances):
        assert computed == actual
    for computed, actual in zip(temporal_cutoffs_by_wsz_start['time'], actual_times):
        assert computed == actual

    cutoffs = [pd.Timestamp('1/2/2015')] * 9 + [pd.Timestamp('1/3/2015')]
    starts = [pd.Timestamp('1/1/2015')] * 10
    actual_times = ['1/1/2015 00:00:00', '1/2/2015 00:00:00'] * 9
    actual_times += ['1/1/2015 00:00:00', '1/3/2015 00:00:00']
    actual_times = [pd.Timestamp(c) for c in actual_times]
    temporal_cutoffs_by_nw_start = make_temporal_cutoffs(instance_ids,
                                                         cutoffs,
                                                         num_windows=2,
                                                         start=starts)

    for computed, actual in zip(temporal_cutoffs_by_nw_start['instance_id'], actual_instances):
        assert computed == actual
    for computed, actual in zip(temporal_cutoffs_by_nw_start['time'], actual_times):
        assert computed == actual


def test_cutoffs_pair_by_position_and_preserve_endpoints():
    first = pd.Timestamp('2018-01-01', tz='UTC')
    last = first + pd.Timedelta(10, unit='ns')
    result = make_temporal_cutoffs(pd.Series([7], index=[12]), [last],
                                   num_windows=4, start=pd.Series([first], index=[9]))
    assert list(result.instance_id) == [7] * 4
    assert result.time.iloc[0] == first
    assert result.time.iloc[-1] == last
    assert result.time.is_monotonic_increasing


def test_single_and_identical_cutoffs():
    first, last = pd.date_range('2018-01-01', periods=2)
    single = make_temporal_cutoffs([2], [last], start=[first], num_windows=1)
    assert list(single.time) == [last]
    repeated = make_temporal_cutoffs([2], [last], start=[last], num_windows=3)
    assert list(repeated.time) == [last] * 3


def test_empty_cutoffs_have_expected_columns():
    result = make_temporal_cutoffs([], [], num_windows=3, window_size='1d')
    assert result.empty
    assert list(result.columns) == ['time', 'instance_id']


@pytest.mark.parametrize('arguments', [
    {}, {'num_windows': 1}, {'num_windows': 2, 'window_size': '1d', 'start': ['2018-01-01']},
    {'num_windows': 0, 'window_size': '1d'}, {'num_windows': 1.5, 'window_size': '1d'},
    {'num_windows': True, 'window_size': '1d'}, {'num_windows': 3, 'window_size': '-1d'},
    {'num_windows': 2, 'start': []}, {'num_windows': 2, 'start': ['2019-01-01']},
])
def test_invalid_cutoff_parameters(arguments):
    with pytest.raises(ValueError):
        make_temporal_cutoffs([2], [pd.Timestamp('2018-01-02')], **arguments)


def test_cutoffs_do_not_silently_truncate_ids():
    with pytest.raises(ValueError):
        make_temporal_cutoffs([1, 2], [pd.Timestamp('2018-01-02')],
                              num_windows=3, window_size='1d')


def test_missing_cutoff_never_defaults_to_today():
    with pytest.raises(ValueError):
        make_temporal_cutoffs([1], [pd.NaT], num_windows=1, window_size='1d')
