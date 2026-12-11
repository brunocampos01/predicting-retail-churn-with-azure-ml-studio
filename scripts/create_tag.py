import pandas as pd

from RetailChurnTemplateUtility import RetailChurnTemplateUtility, to_datetime

DEFAULT_CHURN_PERIOD = 21
CHURN_THRESHOLD = 0


def azureml_main(dataframe1=None, dataframe2=None):
    """Label each user as Churner or Nonchurner.

    Param:
      dataframe1: activity joined with user info (needs UserId, TransactionId, Timestamp)
      dataframe2: optional; a 'churn_period' column overrides DEFAULT_CHURN_PERIOD
    """
    key_column = 'UserId'
    activity_column = 'TransactionId'

    churn_period = DEFAULT_CHURN_PERIOD
    if dataframe2 is not None and 'churn_period' in dataframe2.columns:
        churn_period = int(dataframe2.iloc[0]['churn_period'])

    activity = dataframe1.copy()
    activity['Parsed_Date'] = to_datetime(activity['Timestamp'])

    churn_util = RetailChurnTemplateUtility(churn_period, CHURN_THRESHOLD)
    labels = churn_util.assign_churn_status(activity,
                                            key_column=key_column,
                                            activity_column=activity_column)
    labels['churn_period'] = churn_period

    # Return value must be a sequence of pandas.DataFrame
    return labels,
