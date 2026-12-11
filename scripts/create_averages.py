from RetailChurnTemplateUtility import RetailChurnTemplateUtility


def azureml_main(dataframe1=None, dataframe2=None):
    """Build <numeric>_per_<distinct> ratio features per user.

    Param:
      dataframe1: output of create_metrics_numerical.py
      dataframe2: output of create_metrics_categorical.py
    """
    churn_util = RetailChurnTemplateUtility()

    features = churn_util.calculateAverages(dataframe1,
                                            dataframe2,
                                            'UserId',
                                            uniquable_columns=dataframe2.columns,
                                            summable_columns=dataframe1.columns)
    # Return value must be a sequence of pandas.DataFrame
    return features,
