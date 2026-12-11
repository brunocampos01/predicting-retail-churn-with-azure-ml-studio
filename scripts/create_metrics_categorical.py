from RetailChurnTemplateUtility import RetailChurnTemplateUtility


def azureml_main(dataframe1=None, dataframe2=None):
    """Build Unique_* (distinct count) features per user."""
    churn_period = dataframe1.iloc[0]['churn_period']
    churn_util = RetailChurnTemplateUtility(churn_period=churn_period)

    features = churn_util.calculateStringDataFeatures(dataframe1,
                                                      'UserId',
                                                      uniquable_columns=dataframe1.columns,
                                                      IsDevelopment=True)
    # Return value must be a sequence of pandas.DataFrame
    return features,
