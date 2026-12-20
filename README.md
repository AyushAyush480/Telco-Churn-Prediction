# Telecom Customer Churn Prediction

A binary classifier that predicts whether a telecom customer will **churn** (leave the company). Several models are built with scikit-learn and XGBoost, compared on a fixed train/test split, and the best one is chosen using cross-validation. Each model is evaluated with a confusion matrix, precision, recall, F1-score and ROC-AUC.

Everything is in one notebook: `CHURN_PREDICTION.ipynb`.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data).

- 7,043 customers and 20 input features, plus the `Churn` label (Yes/No)
- Features include demographics (gender, senior citizen, partner, dependents), account information (tenure, contract type, payment method, paperless billing, monthly and total charges), and subscribed services (phone, internet, security, backup, tech support, streaming)
- About **26.5% of customers churned**, so the classes are imbalanced
- `customerID` is dropped because it is only an identifier

## Preprocessing

All preprocessing is inside a scikit-learn `Pipeline`, so it is fit on training data only and cannot leak information from the test set.

| Feature type | Steps |
|--------------|-------|
| Categorical (15 columns) | Fill missing values with the most frequent value, then one-hot encode |
| Numerical (4 columns) | Fill missing values with the mean, then standardize |

`TotalCharges` is stored as text in the raw file, and a few new customers (tenure 0) have a blank value. It is converted to a number with `pd.to_numeric(..., errors="coerce")`, and the blanks are filled by the imputer.

## Models Compared

1. Logistic Regression
2. HistGradientBoosting
3. GradientBoosting (default settings)
4. GradientBoosting (tuned with `RandomizedSearchCV`)
5. GradientBoosting (tuned) with degree-2 polynomial features
6. XGBoost

## How the Best Model Is Chosen

1. One fixed, stratified 80/20 train/test split (`random_state=42`), so every model sees the same data and the churn rate is the same in both parts.
2. Each model is scored with 5-fold stratified cross-validation (ROC-AUC) on the **training data only**.
3. The model with the highest mean CV ROC-AUC is the best model. The test set is not used to pick it.
4. Every model is then fit on the training data and evaluated on the held-out test set.

Accuracy alone is not used to judge the models. A model that predicts "nobody churns" would already score about 73.5%, so precision, recall, F1 and ROC-AUC are reported, with **Churn = 1 as the positive class**.

## Results (test set, threshold 0.5)

| Model | Precision | Recall | F1-score | ROC-AUC |
|-------|----------:|-------:|---------:|--------:|
| Logistic Regression | 0.657 | 0.559 | 0.604 | 0.842 |
| HistGradientBoosting | 0.608 | 0.513 | 0.557 | 0.831 |
| GradientBoosting (default) | 0.670 | 0.521 | 0.587 | 0.843 |
| **GradientBoosting (tuned)** | 0.654 | 0.535 | 0.588 | 0.846 |
| GradientBoosting (tuned) + Poly features | 0.684 | 0.516 | 0.588 | 0.846 |
| XGBoost | 0.661 | 0.543 | 0.596 | 0.844 |

**Best model: tuned GradientBoosting** (cross-validated ROC-AUC 0.8505). Its confusion matrix on the 1,409 test customers:

|  | Predicted: stays | Predicted: churns |
|--|-----------------:|------------------:|
| **Actually stays** | 929 (TN) | 106 (FP) |
| **Actually churns** | 174 (FN) | 200 (TP) |

The confusion matrices of all six models, and their ROC curves, are in the notebook.

**The models are very close.** The differences between them are smaller than the spread of the cross-validation scores (about 0.012), so the tuned GradientBoosting is the best by the stated rule but does not clearly beat the others. Even plain Logistic Regression is about as good here, and it has the highest test recall and F1 of the six.

## Recall or Precision: Which Matters More for a Telecom Company?

**Recall matters more, as long as precision does not fall too low.**

- **Recall** answers: *of all the customers who actually leave, how many did we catch?*
- **Precision** answers: *of all the customers we flagged as leaving, how many really were?*

The two mistakes cost very different amounts:

- A **missed churner** (false negative) is a customer we lose with no chance to act. Winning a new customer usually costs several times more than keeping an existing one, and a lost customer also takes their future revenue with them.
- A **false alarm** (false positive) usually costs only a retention offer, such as a discount, a call or a plan upgrade, given to someone who would have stayed anyway.

Because a missed churner is the more expensive error, the company should favour recall. At the default 0.5 threshold our best model has a recall of only 0.535, so it misses 174 of the 374 customers who actually churn.

Precision still matters because retention offers cost money and agents' time are limited. If precision collapses, most of the budget goes to customers who were never leaving. The practical answer is to tune the decision threshold to a balance that fits the retention budget. The table below shows this trade-off for the best model:

| Threshold | Precision | Recall | F1 | Customers flagged | Churners missed |
|----------:|----------:|-------:|---:|------------------:|----------------:|
| 0.5 | 0.654 | 0.535 | 0.588 | 306 | 174 |
| 0.4 | 0.596 | 0.674 | 0.632 | 423 | 122 |
| 0.3 | 0.524 | 0.767 | 0.623 | 548 | 87 |
| 0.2 | 0.470 | 0.853 | 0.606 | 679 | 55 |

Lowering the threshold from 0.5 to 0.3 catches 87 more churners, at the price of flagging about 240 more customers. Whether that trade is worth it depends on how much a retention offer costs compared with the value of a retained customer. F1-score peaks near a threshold of 0.4, which is a sensible default if no cost figures are available. (These threshold values are illustrative, since the threshold was looked at on the test set. For a real deployment it should be chosen on validation data.)

## Running the Notebook

Requirements: Python 3, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `seaborn`, `matplotlib`, `jupyter`.

```bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib jupyter
jupyter notebook CHURN_PREDICTION.ipynb
```

Before running, change the `pd.read_csv(...)` path in the notebook so it points to your copy of `WA_Fn-UseC_-Telco-Customer-Churn.csv`, then run all cells in order. The final section ("Model Evaluation and Best Model Selection") produces the metrics, confusion matrices and ROC curves.

## Notebook Contents

1. Data loading and preprocessing
2. Exploratory visualisation
3. Baseline models
4. Hyperparameter tuning (`RandomizedSearchCV`) and polynomial features
5. XGBoost
6. Model evaluation and best model selection (confusion matrix, precision, recall, F1, ROC-AUC)
