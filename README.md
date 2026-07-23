# Credit Card Fraud Detection

Predicting fraudulent credit card transactions using PySpark. The project covers exploratory data analysis, feature engineering (transaction velocity, rolling spend averages, geolocation distance, time-based features), and training/evaluating three classifiers — Logistic Regression, Random Forest, and Gradient Boosted Trees — with hyperparameter tuning and threshold optimization.

## Dataset

Simulated credit card transaction data (Kaggle "Credit Card Transactions Fraud Detection Dataset"), covering ~1,000 unique credit card holders and their merchant transactions.

| File | Rows | Description |
|---|---|---|
| `fraudTrain.csv` | ~1.3M | Training transactions |
| `fraudTest.csv` | ~0.56M | Held-out test transactions |

Each row is a transaction with fields including `trans_date_trans_time`, `cc_num`, `merchant`, `category`, `amt`, cardholder demographics (`first`, `last`, `gender`, `dob`, `job`), location (`street`, `city`, `state`, `zip`, `lat`, `long`), merchant location (`merch_lat`, `merch_long`), `city_pop`, `unix_time`, `trans_num`, and the target label `is_fraud`.

> These CSVs are large (~150MB and ~350MB) and are not ideal for committing to git — consider Git LFS or excluding them from version control if you turn this into a repo.

## Approach

All work is in [`Fraud_Detection_Project_final_code.ipynb`](Fraud_Detection_Project_final_code.ipynb), run on a local Spark session (`pyspark.sql.SparkSession`).

1. **EDA** — transaction volume by category and day of week, spending distribution by age group, time-series trends in transaction amount.
2. **Feature engineering**
   - `age` and binned age categories derived from `dob`
   - `day_of_week`, `hour_of_transaction` from `trans_date_trans_time`
   - `distance` — haversine distance between cardholder and merchant location
   - Rolling spend features: `rolling_24h_avg_amt`, `rolling_1_week_avg_amt`, `rolling_1month_avg_amt`, `weekly_avg_amt_over_3_months`
   - Transaction-frequency features: `number_trans_24h`, `number_trans_specific_day`, `number_trans_month`
   - Categorical encoding via `StringIndexer` + `OneHotEncoder` for `category`, `gender`, age bucket, and `day_of_week`
   - All features assembled into a single vector with `VectorAssembler`
3. **Modeling** (PySpark MLlib)
   - Logistic Regression (baseline, L1/L2 regularization, cross-validated hyperparameter search over `regParam`/`elasticNetParam`)
   - Random Forest (`numTrees`, `impurity`, `maxDepth` tuned via `CrossValidator`)
   - Gradient Boosted Trees
4. **Evaluation** — confusion matrix, precision/recall/F1, ROC and Precision-Recall curves (`BinaryClassificationEvaluator`, `handyspark`), and precision-recall-based threshold optimization to maximize F1 on the fraud class.

## Results

| Model | Precision | Recall | F1 Score | AUROC | AUPRC |
|---|---|---|---|---|---|
| Logistic Regression | 0.76 | 0.37 | 0.50 | 0.960 | 0.599 |
| Random Forest | 0.98 | 0.39 | 0.78 | 0.990 | 0.820 |
| Gradient Boosted Trees | 0.91 | 0.82 | 0.86 | 0.996 | 0.919 |

Gradient Boosted Trees gives the best overall balance of precision and recall for identifying fraudulent transactions.

## Requirements

- Python 3
- PySpark
- pandas, numpy, matplotlib, seaborn, plotnine
- scikit-learn
- [handyspark](https://github.com/dvgodoy/handyspark) (for ROC/PR curve plotting on Spark models)
- Jupyter

```bash
pip install pyspark pandas numpy matplotlib seaborn plotnine scikit-learn handyspark jupyter
```

## Usage

1. Place `fraudTrain.csv` and `fraudTest.csv` in the project root (already present here).
2. Launch Jupyter and run the notebook top to bottom:

```bash
jupyter notebook "Fraud_Detection_Project_final_code.ipynb"
```

Note: loading and processing the full dataset in Spark is memory-intensive; the notebook configures the driver with 4GB (`spark.driver.memory`), which can be adjusted based on your machine.

Dataset: https://www.kaggle.com/datasets/kartik2112/fraud-detection/data?select=fraudTrain.csv