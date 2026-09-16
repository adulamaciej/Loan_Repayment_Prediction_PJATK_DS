# Loan Repayment Prediction

Binary classification project developed for the **PJATK Data Science Club**, focused on predicting the probability that a borrower will repay a loan.

The project was built for the Kaggle **Forecasting Loan Repayment** competition and evaluated using **ROC-AUC**.

## Results

| Model               | Local OOF AUC |
| ------------------- | ------------: |
| LightGBM            |        0.9273 |
| CatBoost            |        0.9273 |
| LightGBM + CatBoost |    **0.9274** |

**Public Leaderboard AUC: `0.92759`**

Final submission:

* **50% LightGBM**
* **50% CatBoost**
* 10-seed model averaging
* 5-fold stratified cross-validation

A standalone LightGBM model was also kept as a backup submission.

---

## Approach

The final pipeline combines extensive exploratory analysis, feature engineering, out-of-fold target encoding and gradient boosting ensembles.

### 1. Exploratory Data Analysis

The EDA covers:

* missing values and duplicates
* feature distributions
* class imbalance
* categorical consistency
* domain validation
* train/test distribution shift
* comparison with the original dataset
* feature-target relationships

The training dataset contains approximately **594k observations**, while the test set contains approximately **255k observations**.

The target is moderately imbalanced:

* **79.9%** repaid
* **20.1%** not repaid

Train and test distributions were found to be highly consistent, while the provided original dataset showed noticeable distribution shift.

---

### 2. Feature Engineering

Several feature engineering strategies were tested.

#### Ordinal encoding

`grade_subgrade` is converted into an ordinal scale:

```text
A1 → 1
A2 → 2
...
F5 → 30
```

#### Digit extraction

Individual digits are extracted from selected numerical features such as:

* `annual_income`
* `loan_amount`
* `interest_rate`
* `grade_subgrade`

This captures patterns introduced by the synthetic data generation process.

#### Rounded target encoding

Numerical features are rounded to different levels of precision and encoded using their average repayment probability.

All training encodings are calculated **out-of-fold** to prevent target leakage.

#### Interaction target encoding

Target encodings are also created for:

* numerical × categorical interactions
* numerical × numerical interactions

This allows the model to capture relationships that are difficult to represent using raw features alone.

#### Original dataset encodings

The provided `original.csv` dataset is not added directly to the training set due to distribution shift.

Instead, it is used as an external source for:

* target encodings
* count encodings

This allows the model to incorporate useful real-world relationships without directly mixing datasets with different feature distributions.

---

## Models

### LightGBM

LightGBM is trained using:

* 5-fold `StratifiedKFold`
* early stopping
* Optuna hyperparameter optimization
* 10 random seeds
* prediction averaging

### CatBoost

CatBoost uses the same cross-validation and multi-seed strategy while handling categorical features natively.

Its hyperparameters are also tuned with Optuna.

### Ensemble

Final predictions are produced by blending LightGBM and CatBoost probabilities.

Both standard probability blending and rank-based blending were evaluated using out-of-fold predictions.

The best leaderboard solution was a simple:

```text
0.50 × LightGBM + 0.50 × CatBoost
```

---

## Validation Strategy

The project uses **5-fold stratified cross-validation**.

Out-of-fold predictions are used for:

* ROC-AUC evaluation
* leakage-safe target encoding
* ensemble weight selection

The local validation score closely matched the Kaggle public leaderboard score:

```text
Local OOF AUC:        0.9274
Public Leaderboard:   0.92759
```

This indicates that the validation setup generalized well to the competition test set.

---

## Repository Structure

```text
Loan-Repayment-Prediction/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── original.csv
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_model.ipynb
│
├── submissions/
│   ├── submission_lgb.csv
│   ├── submission_cb.csv
│   └── submission_best.csv
│
├── requirements.txt
└── README.md
```

## Notebooks

### `01_eda.ipynb`

Exploratory Data Analysis covering:

* dataset structure
* data quality
* class distribution
* train/test consistency
* distribution shift
* numerical and categorical feature analysis
* relationships with the target

### `02_model.ipynb`

Complete modeling pipeline covering:

* preprocessing
* feature engineering
* target encoding
* LightGBM
* CatBoost
* Optuna optimization
* multi-seed cross-validation
* model blending
* Kaggle submission generation

---

## Data

Download the datasets from the [Kaggle competition](https://www.kaggle.com/competitions/forecasting-loan-repayment) and place them inside:

```text
data/
```

Required files:

```text
train.csv
test.csv
original.csv
```

The datasets are not included in this repository.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/adulamaciej/Loan-Repayment-Prediction.git
cd Loan-Repayment-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Then run the notebooks in order:

```text
01_eda.ipynb
02_model.ipynb
```

---

## Reproducibility

The best Optuna parameters are stored directly inside the modeling notebook, so the expensive tuning stage can be skipped.

For full reproduction:

* GPU execution is strongly recommended
* uncomment the GPU parameters in LightGBM and CatBoost
* run the feature engineering pipeline
* train the multi-seed models
* generate ensemble predictions

The complete GPU pipeline was designed to run on Kaggle.

---

## Tech Stack

* Python
* pandas
* NumPy
* scikit-learn
* LightGBM
* CatBoost
* Optuna
* SciPy
* Matplotlib
* Seaborn

---

**Final Public Leaderboard ROC-AUC: `0.92759`**
