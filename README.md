# Challenge: Data Scientist
![License](https://img.shields.io/badge/Code%20License-MIT-blue.svg)
[![Python 3](https://img.shields.io/badge/Python-3-blue.svg)](https://www.python.org/downloads/)

## Describe Project
Predict retail churn

## Objectives
- Use Microsoft Azure Machine Learning Studio
- Import an external library in Azure Machine Learning Studio

## Data Source
In this repository: [data/raw](data/raw)

## Algorithms
Boosted Decision Tree

#### Sample Tree Generated
<img src="images/sample_tree.JPG" align="center" height=auto width=30%/>

## Quickstart
- Step 01 - data cleansing and feature engineering (Azure ML Studio experiment)
- Step 02 - train and evaluate (Azure ML Studio experiment)
- [Step 03 - dashboard](data_visualization/)

> Azure ML Studio (classic) and the Azure AI Gallery that hosted the published
> experiments were retired by Microsoft, so the original experiment links no longer work.
> The snapshots below show the experiments.

## Feature engineering scripts
The `Execute Python Script` modules of the experiment live in [scripts](scripts/):

| Script | Output |
|--------|--------|
| `create_tag.py` | `Label` (Churner / Nonchurner) per user: no purchase in the last `churn_period` (21) days |
| `create_metrics_numerical.py` | `Total_*`, `StDev_*`, `AvgTimeDelta`, `Recency` |
| `create_metrics_categorical.py` | `Unique_*` (distinct counts) |
| `create_averages.py` | `<Total_*>_per_<Unique_*>` ratios |

All of them import `RetailChurnTemplateUtility.py`. Azure ML Studio loads it from
`scripts/dataset_brunocampos01.zip` (connected to the script bundle port), so rebuild the
zip after changing the utility:

```bash
cd scripts && python -c "import zipfile; zipfile.ZipFile('dataset_brunocampos01.zip', 'w', zipfile.ZIP_DEFLATED).write('RetailChurnTemplateUtility.py')"
```

Run the tests locally:

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

## Requirements
This project is tested with:

| Requisite                                         |
|---------------------------------------------------|
| Account in [azure](https://studio.azureml.net/)   |
| Windows 10                                        |
| PowerBI                                           |
| VS code                                           |
| Python 3                                          |
| Lib Numpy                                         |
| Lib Pandas                                        |

## Snapshots

<img src="images/01.1-data_cleansing.JPG" align="center" height=auto width=80%/>

<img src="images/01.2-data_cleansing.JPG" align="center" height=auto width=80%/>

<img src="images/challenge_retail_churn_3.png" align="center" height=auto width=80%/>

---

<img src="images/challenge_retail_churn_4.png" align="center" height=auto width=80%/>

---

<img src="images/challenge_retail_churn_5.png" align="center" height=auto width=80%/>


---

<p  align="center">
  <br/>
	<a href="mailto:brunocampos01@gmail.com" target="_blank"><img src="https://github.com/brunocampos01/brunocampos01/blob/main/images/email.png" width="30">
	</a>
	<a href="https://stackoverflow.com/users/8329698/bruno-campos" target="_blank"><img src="https://github.com/brunocampos01/brunocampos01/blob/main/images/stackoverflow.png" width="30">
	</a>
	<a href="https://www.linkedin.com/in/brunocampos01" target="_blank"><img src="https://github.com/brunocampos01/brunocampos01/blob/main/images/linkedin.png" width="30">
	</a>
	<a href="https://github.com/brunocampos01" target="_blank"><img src="https://github.com/brunocampos01/brunocampos01/blob/main/images/github.png" width="30"></a>
	<a href="https://medium.com/@brunocampos01" target="_blank"><img src="https://github.com/brunocampos01/brunocampos01/blob/main/images/medium.png" width="30">
	</a>
</p>
