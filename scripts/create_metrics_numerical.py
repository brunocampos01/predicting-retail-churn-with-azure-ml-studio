from RetailChurnTemplateUtility import RetailChurnTemplateUtility


def azureml_main(dataframe1=None, dataframe2=None):
    """Build Total_*, StDev_*, AvgTimeDelta and Recency features per user."""
    churn_period = dataframe1.iloc[0]['churn_period']
    churn_util = RetailChurnTemplateUtility(churn_period=churn_period)

    features = churn_util.calculateNumericalDataFeatures(dataframe1,
                                                         'UserId',
                                                         summable_columns=dataframe1.columns,
                                                         IsDevelopment=True)
    # Return value must be a sequence of pandas.DataFrame
    return features,
