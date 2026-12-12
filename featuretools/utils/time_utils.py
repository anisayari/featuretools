from numbers import Integral

import pandas as pd


def make_temporal_cutoffs(instance_ids,
                          cutoffs,
                          window_size=None,
                          num_windows=None,
                          start=None):
    '''Makes a set of equally spaced cutoff times prior to a set of input cutoffs and instance ids.

    If window_size and num_windows are provided, then num_windows of size window_size will be created
    prior to each cutoff time

    If window_size and a start list is provided, then a variable number of windows will be created prior
    to each cutoff time, with the corresponding start time as the first cutoff.

    If num_windows and a start list are provided, both endpoints are included.
    A single requested window returns just the cutoff. The inputs are paired by
    position, including when a Series has a non-default index.

    Args:
        instance_ids (list, np.ndarray, or pd.Series): list of instance ids. This function will make a
            new datetime series of multiple cutoff times for each value in this array.
        cutoffs (list, np.ndarray, or pd.Series): list of datetime objects associated with each instance id.
            Each one of these will be the last time in the new datetime series for each instance id
        window_size (pd.Timedelta, optional): amount of time between each datetime in each new cutoff series
        num_windows (int, optional): number of windows in each new cutoff series
        start (list, optional): list of start times for each instance id
    '''
    if sum(value is not None for value in (window_size, num_windows, start)) != 2:
        raise ValueError("Supply exactly 2 of window_size, num_windows and start")
    if len(instance_ids) != len(cutoffs) or (start is not None and len(start) != len(cutoffs)):
        raise ValueError("instance_ids, cutoffs and start must have the same length")
    if num_windows is not None:
        if isinstance(num_windows, bool) or not isinstance(num_windows, Integral) or num_windows < 1:
            raise ValueError("num_windows must be a positive integer")
    if window_size is not None:
        window_size = pd.tseries.frequencies.to_offset(window_size)
        if window_size is None or window_size.n <= 0:
            raise ValueError("window_size must be positive")

    if len(cutoffs) == 0:
        return pd.DataFrame({'time': pd.to_datetime(cutoffs), 'instance_id': instance_ids},
                            columns=['time', 'instance_id'])

    starts = iter(start) if start is not None else None
    out = []
    for instance_id, cutoff in zip(instance_ids, cutoffs):
        if pd.isnull(cutoff):
            raise ValueError("Each cutoff must be a valid time")
        first = next(starts) if starts is not None else None
        if starts is not None and (pd.isnull(first) or pd.Timestamp(first) > pd.Timestamp(cutoff)):
            raise ValueError("Each start must be a valid time at or before its cutoff")
        if num_windows == 1:
            times = pd.DatetimeIndex([pd.Timestamp(cutoff)])
        else:
            # Let pandas interpolate both endpoints. Rounding a single period
            # first can lose the requested start, especially at nanosecond scale.
            times = pd.date_range(start=first, end=cutoff,
                                  periods=num_windows, freq=window_size)
        out.append(pd.DataFrame({'time': times, 'instance_id': [instance_id] * len(times)},
                                columns=['time', 'instance_id']))
    return pd.concat(out, ignore_index=True)
