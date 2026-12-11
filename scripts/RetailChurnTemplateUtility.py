# -*- coding: utf-8 -*-
# Based on the "Retail Churn Template Utility" from Microsoft
# (Copyright (c) Microsoft. Licensed for use under the agreement under which
# you purchased Azure services), ported to Python 3 and current pandas.
"""Feature engineering and churn labelling helpers for the retail churn experiment.

The ``azureml_main`` entry points in this folder import this module. Azure ML Studio
loads it from ``dataset_brunocampos01.zip``; rebuild the zip whenever this file changes.
"""

import datetime as dt
from functools import reduce

import numpy as np
import pandas as pd

# Columns that are identifiers, dates or constants and must never become features.
NON_FEATURE_COLUMNS = ('month', 'ChurnPeriod', 'churn_period', 'Timestamp',
                       'Parsed_Date', 'Group', 'Label')


def to_datetime(values):
    """Convert a Timestamp column to normalized (midnight) datetimes.

    Azure ML Studio hands DateTime columns to Python as Unix epoch seconds, while
    a column already converted by ``create_tag.py`` arrives as a 'YYYY-MM-DD'
    string. Both are accepted.
    """
    if pd.api.types.is_numeric_dtype(values):
        parsed = values.map(dt.datetime.fromtimestamp)
    else:
        parsed = pd.to_datetime(values)
    return pd.to_datetime(parsed).dt.normalize()


def _outer_merge(frames, key_column):
    return reduce(
        lambda left, right: pd.merge(left, right, on=key_column, how='outer'),
        frames)


def _period_prefix(feature):
    """Return 'X' for a feature named like 'Total-X_Value', else None."""
    head = feature.split('_')[0]
    return head.split('-')[1] if '-' in head else None


class RetailChurnTemplateUtility:

    def __init__(self, churn_period=10, churn_threshold=0):
        self.churn_period = int(churn_period)
        self.churn_threshold = churn_threshold

    def _excluded(self, key_column):
        return {key_column, *NON_FEATURE_COLUMNS}

    @staticmethod
    def calculateDateDiff(date, max_date):
        """Return the number of whole days from ``date`` to ``max_date``."""
        return (max_date - date).days

    @staticmethod
    def calculateDistinct_X(df1, key_column, X_column):
        """Return the number of distinct values of ``X_column`` per ``key_column``."""
        return df1.groupby(key_column)[X_column].nunique().reset_index()

    @staticmethod
    def calculateSum_X(df1, key_column, X_column):
        """Return the sum of ``X_column`` per ``key_column``."""
        return df1.groupby(key_column)[X_column].sum().reset_index()

    @staticmethod
    def calculateStDev_X(df1, key_column, X_column):
        """Return the standard deviation of ``X_column`` per ``key_column``."""
        return df1.groupby(key_column)[X_column].std().reset_index()

    def _training_window(self, df1, IsDevelopment):
        """Return the rows used to build features.

        In development the last ``churn_period`` days are held out, because they
        are the days used to assign the churn label.
        """
        start_date = df1['Parsed_Date'].min()
        end_date = df1['Parsed_Date'].max()
        if IsDevelopment:
            end_date = end_date - np.timedelta64(self.churn_period, 'D')
        print('Training period start date: {}, end date: {}'.format(start_date, end_date))
        return df1.loc[df1['Parsed_Date'].between(start_date, end_date)], end_date

    def calculateNumericalDataFeaturesForGroup(self, df1, key_column,
                                               summable_columns, max_date,
                                               rename_label=None):
        """Return Total_*, StDev_*, AvgTimeDelta and Recency features per user.

        Parameters
        ----------
        df1: pandas.DataFrame
            Activity data with a ``Timestamp`` column.
        key_column: str
            The column holding the user id.
        summable_columns: list[str]
            Numeric columns to sum and take the standard deviation of.
        max_date: datetime
            End of the period, used for Recency.
        rename_label: str
            Unused, kept for compatibility with the original template.
        """
        excluded = self._excluded(key_column)
        features = [col for col in summable_columns
                    if col not in excluded
                    and pd.api.types.is_numeric_dtype(df1[col])]
        feat_dfs = []

        for feat in features:
            df_temp = self.calculateSum_X(df1, key_column, feat)
            df_temp.columns = [key_column, 'Total_' + feat]
            feat_dfs.append(df_temp)

        for feat in features:
            df_temp = self.calculateStDev_X(df1, key_column, feat)
            df_temp.columns = [key_column, 'StDev_' + feat]
            feat_dfs.append(df_temp)

        feat_dfs.append(self.calculateTimeDelta(df1, key_column))
        feat_dfs.append(self.calculateRecency(df1, key_column, max_date))
        df_final = _outer_merge(feat_dfs, key_column)
        print('calculateNumericalDataFeaturesForGroup returned shape', df_final.shape)
        return df_final

    def calculateNumericalDataFeatures(self, df1, key_column, summable_columns,
                                       rename_label=None, IsDevelopment=True):
        """Return the numeric features for every user (see ``...ForGroup``)."""
        df1 = df1.copy()
        df1['Timestamp'] = to_datetime(df1['Timestamp'])
        df1['Parsed_Date'] = df1['Timestamp']

        df_current, end_date = self._training_window(df1, IsDevelopment)
        df_num = self.calculateNumericalDataFeaturesForGroup(
            df_current, key_column, summable_columns, end_date)
        return df_num.fillna(0)

    def calculateStringDataFeaturesForGroup(self, df1, key_column,
                                            uniquable_columns, rename_label=None):
        """Return Unique_* (distinct count) features per user."""
        excluded = self._excluded(key_column)
        feat_dfs = []

        for feat in uniquable_columns:
            if feat not in excluded:
                df_temp = self.calculateDistinct_X(df1, key_column, feat)
                df_temp.columns = [key_column, 'Unique_' + feat]
                feat_dfs.append(df_temp)

        if not feat_dfs:
            return df1[[key_column]].drop_duplicates().reset_index(drop=True)
        return _outer_merge(feat_dfs, key_column)

    def calculateStringDataFeatures(self, df1, key_column, uniquable_columns,
                                    rename_label=None, IsDevelopment=True):
        """Return the distinct-count features for every user (see ``...ForGroup``)."""
        df1 = df1.copy()
        df1['Timestamp'] = to_datetime(df1['Timestamp'])
        df1['Parsed_Date'] = df1['Timestamp']

        df_current, _ = self._training_window(df1, IsDevelopment)
        df_str = self.calculateStringDataFeaturesForGroup(
            df_current, key_column, uniquable_columns)
        return df_str.fillna(0)

    def calculateRecency(self, df1, key_column, max_date):
        """Return the days between each user's last transaction and ``max_date``."""
        if 'Timestamp' not in df1.columns:
            raise KeyError('Timestamp not in the input data frame')

        last_seen = pd.to_datetime(df1['Timestamp']).groupby(df1[key_column]).max()
        df_recency = last_seen.apply(
            lambda x: self.calculateDateDiff(x, max_date)).reset_index()
        df_recency.columns = [key_column, 'Recency']
        return df_recency

    def timedelta(self, x):
        """Return the average number of days between consecutive transactions.

        A user with fewer than two transactions has no gap, so the result is 0.
        """
        x = sorted(x)
        if len(x) < 2:
            return 0.0
        return (x[-1] - x[0]).days / float(len(x) - 1)

    def calculateTimeDelta(self, df, key_column='UserId'):
        """Return the average days between transactions (AvgTimeDelta) per user."""
        timestamps = pd.to_datetime(df['Timestamp'])
        df2 = timestamps.groupby(df[key_column]).apply(list).apply(
            self.timedelta).reset_index()
        df2.columns = [key_column, 'AvgTimeDelta']
        return df2

    def calculateAverages(self, df1, df2, key_column, uniquable_columns,
                          summable_columns):
        """Return ratio features ``<numeric>_per_<distinct>`` per user.

        Parameters
        ----------
        df1: pandas.DataFrame
            Numeric features (output of calculateNumericalDataFeatures).
        df2: pandas.DataFrame
            Distinct-count features (output of calculateStringDataFeatures).
        uniquable_columns: list[str]
            Columns of ``df2`` used as denominators.
        summable_columns: list[str]
            Columns of ``df1`` used as numerators.
        """
        excluded = self._excluded(key_column)
        skip_markers = ('StDev', 'Recency', 'AvgTimeDelta')
        df_final = pd.merge(df1, df2, on=key_column, how='outer')
        ratio_columns = []

        for num_feat in summable_columns:
            if num_feat in excluded:
                continue
            for denom_feat in uniquable_columns:
                if denom_feat in excluded:
                    continue
                if any(m in num_feat or m in denom_feat for m in skip_markers):
                    continue
                # Per-period features ('<stat>-<period>_<col>') are only divided
                # by features of the same period.
                if 'Period' in num_feat or 'Period' in denom_feat:
                    if _period_prefix(num_feat) is None \
                            or _period_prefix(num_feat) != _period_prefix(denom_feat):
                        continue
                name = num_feat + '_per_' + denom_feat
                df_final[name] = df_final[num_feat] / (df_final[denom_feat] + 1.0)
                ratio_columns.append(name)

        return df_final[[key_column] + ratio_columns].fillna(0)

    def assign_churn_status_to_group(self, df, min_date, max_date, key_column,
                                     activity_column):
        """Label each user as 'Churner' or 'Nonchurner'.

        A user is a churner when their number of transactions in the last
        ``churn_period`` days is at most ``churn_threshold``.

        Parameters
        ----------
        df: pandas.DataFrame
            Activity data with a ``Parsed_Date`` column.
        min_date, max_date: datetime
            First and last date of the data.
        key_column: str
            The column holding the user id.
        activity_column: str
            The column identifying each transaction, e.g. TransactionId.
        """
        prechurn_end = max_date - np.timedelta64(self.churn_period, 'D')

        overall = df.groupby(key_column)[activity_column].count()
        prechurn = df[df['Parsed_Date'].between(min_date, prechurn_end)] \
            .groupby(key_column)[activity_column].count()
        prechurn = prechurn.reindex(overall.index, fill_value=0)
        in_churn_period = overall - prechurn

        labels = pd.DataFrame({
            key_column: overall.index,
            'Label': np.where(in_churn_period <= self.churn_threshold,
                              'Churner', 'Nonchurner'),
        })
        print('Pre-churn end date: {}, users: {}, churners: {}'.format(
            prechurn_end, len(labels), int((labels['Label'] == 'Churner').sum())))
        return labels

    def assign_churn_status(self, df, key_column, activity_column):
        """Label every user in ``df``; see ``assign_churn_status_to_group``.

        Raises ValueError when the data spans less than two churn periods.
        """
        min_date = df['Parsed_Date'].min()
        max_date = df['Parsed_Date'].max()

        if max_date - np.timedelta64(2 * self.churn_period, 'D') < min_date:
            raise ValueError('The training period should be at least two times '
                             'longer than the churn period.')
        return self.assign_churn_status_to_group(df, min_date, max_date,
                                                 key_column, activity_column)
