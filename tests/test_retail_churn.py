import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import create_averages  # noqa: E402
import create_metrics_categorical  # noqa: E402
import create_metrics_numerical  # noqa: E402
import create_tag  # noqa: E402
from RetailChurnTemplateUtility import RetailChurnTemplateUtility  # noqa: E402


def epoch(day):
    """Epoch seconds for local midnight of 2020-01-<day>."""
    return dt.datetime(2020, 1, day).timestamp()


@pytest.fixture
def activity():
    # Data spans 2020-01-01 .. 2020-01-30; churn period 10 days -> churn window
    # is 2020-01-21 .. 2020-01-30.
    rows = [
        # user 1: active in the churn window -> Nonchurner
        (1, 101, 1, 'A', 2, 10.0),
        (1, 102, 5, 'B', 1, 20.0),
        (1, 103, 25, 'A', 1, 5.0),
        # user 2: silent in the churn window -> Churner
        (2, 201, 1, 'A', 1, 7.0),
        (2, 202, 3, 'A', 3, 9.0),
        # user 3: one purchase only, on the last day
        (3, 301, 30, 'C', 1, 1.0),
    ]
    return pd.DataFrame({
        'UserId': [r[0] for r in rows],
        'TransactionId': [r[1] for r in rows],
        'Timestamp': [epoch(r[2]) for r in rows],
        'ItemId': [r[3] for r in rows],
        'Quantity': [r[4] for r in rows],
        'Value': [r[5] for r in rows],
    })


def labelled(activity, churn_period=10):
    labels = create_tag.azureml_main(activity, pd.DataFrame({'churn_period': [churn_period]}))[0]
    return labels.set_index('UserId')


def test_assigns_churn_labels(activity):
    labels = labelled(activity)
    assert labels['Label'].to_dict() == {1: 'Nonchurner', 2: 'Churner', 3: 'Nonchurner'}
    assert (labels['churn_period'] == 10).all()


def test_create_tag_defaults_to_21_day_churn_period():
    activity = pd.DataFrame({
        'UserId': [1, 1],
        'TransactionId': [1, 2],
        'Timestamp': [epoch(1), dt.datetime(2020, 3, 1).timestamp()],
    })
    labels = create_tag.azureml_main(activity)[0]
    assert (labels['churn_period'] == create_tag.DEFAULT_CHURN_PERIOD).all()


def test_rejects_data_shorter_than_two_churn_periods(activity):
    with pytest.raises(ValueError):
        labelled(activity, churn_period=20)


def test_accepts_date_strings(activity):
    activity['Timestamp'] = pd.to_datetime(
        activity['Timestamp'].map(dt.datetime.fromtimestamp)).dt.strftime('%Y-%m-%d')
    assert labelled(activity)['Label'].to_dict()[2] == 'Churner'


def joined(activity):
    return activity.merge(labelled(activity).reset_index(), on='UserId')


def test_numerical_features_skip_text_columns(activity):
    numeric = create_metrics_numerical.azureml_main(joined(activity))[0]
    assert 'Total_ItemId' not in numeric.columns


def test_numerical_features_hold_out_churn_window(activity):
    numeric = create_metrics_numerical.azureml_main(joined(activity))[0].set_index('UserId')

    # Only rows before 2020-01-21 count; user 3 has none.
    assert set(numeric.index) == {1, 2}
    assert numeric.loc[1, 'Total_Quantity'] == 3
    assert numeric.loc[2, 'Total_Value'] == 16.0
    # Average gap between purchases: 4 days for user 1, 2 days for user 2.
    assert numeric.loc[1, 'AvgTimeDelta'] == 4.0
    assert numeric.loc[2, 'AvgTimeDelta'] == 2.0
    # Recency is measured from the end of the training window (2020-01-20).
    assert numeric.loc[1, 'Recency'] == 15
    assert numeric.loc[2, 'Recency'] == 17


def test_constant_and_label_columns_are_not_features(activity):
    numeric = create_metrics_numerical.azureml_main(joined(activity))[0]
    distinct = create_metrics_categorical.azureml_main(joined(activity))[0]
    for column in list(numeric.columns) + list(distinct.columns):
        assert 'churn_period' not in column
        assert 'Label' not in column


def test_ratio_features(activity):
    numeric = create_metrics_numerical.azureml_main(joined(activity))[0]
    distinct = create_metrics_categorical.azureml_main(joined(activity))[0]
    ratios = create_averages.azureml_main(numeric, distinct)[0].set_index('UserId')

    assert ratios.loc[1, 'Total_Value_per_Unique_ItemId'] == pytest.approx(30.0 / 3)
    assert not any('StDev' in c or 'Recency' in c or 'AvgTimeDelta' in c
                   for c in ratios.columns)
    assert all('_per_' in c for c in ratios.columns)


def test_does_not_mutate_input(activity):
    data = joined(activity)
    before = data.copy()
    create_metrics_numerical.azureml_main(data)
    create_metrics_categorical.azureml_main(data)
    pd.testing.assert_frame_equal(data, before)


def test_timedelta_of_single_purchase_is_zero():
    assert RetailChurnTemplateUtility().timedelta([pd.Timestamp('2020-01-01')]) == 0.0
