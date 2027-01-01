# Credit Risk Prediction

[Open the notebook](File.ipynb) · [View the dataset](german_credit_data.csv) · [Compare model errors](#results)

**How much does a classifier improve on always predicting the most common label?** On the 105 held-out records, Random Forest and XGBoost each got 70 predictions right. A constant prediction of `good` got 59 right.


## Project brief

- **Objective** — Compare four tree-based models on the German Credit Data sample.
- **Why it matters** — Two models can tie on accuracy and still differ in which risky cases they catch.
- **Approach** — Check the class balance before and after dropping incomplete rows, then compare recall against a majority baseline.
- **End goal** — Explain how data cleaning and the choice of metric affect conclusions on this sample.

## Dataset

- **Source:** German Credit Data (1,000 records, 11 columns)
- **Target variable:** `Risk` (`good` / `bad`)
- **Features used:**
  - `Age`, `Job` (numeric)
  - `Sex`, `Housing`, `Saving accounts`, `Checking account`, `Purpose` (categorical)
  - `Credit amount`, `Duration` (numeric)
- Rows with missing values (mostly in `Saving accounts` and `Checking account`) are dropped, leaving **522 records** for modeling.

### What changed during cleaning?

| Records | Good | Bad | Share labelled bad |
| --- | ---: | ---: | ---: |
| Original | 700 | 300 | 30.0% |
| Complete rows | 291 | 231 | 44.3% |
| Training set | 232 | 185 | 44.4% |
| Test set | 59 | 46 | 43.8% |

Dropping incomplete rows changed the class balance. The reported scores describe the remaining sample. Comparing this approach with imputation fitted on the training set would help quantify the effect of the missing data.

## Methodology

1. **Exploratory Data Analysis**
   - Distribution and outlier checks for `Age`, `Credit amount`, `Duration`
   - Correlation analysis between numeric features
   - Categorical feature distributions, broken down by `Risk`
   - Cross-tabs of `Credit amount` by `Job`, `Sex`, `Housing`, and `Purpose`

2. **Preprocessing**
   - Dropped rows with missing values
   - Label-encoded all categorical features, saving each encoder individually (so the exact same transformation can be reapplied to new data at inference time)
   - Label-encoded the target (`Risk`) separately
   - 80/20 stratified train/test split

3. **Modeling**
   Four classifiers were trained and tuned via `GridSearchCV` (5-fold cross-validation, accuracy scoring):
   - Decision Tree
   - Random Forest
   - Extra Trees
   - XGBoost

   Each model's best estimator is evaluated on the held-out test set, and accuracy/classification reports are compared to select the best-performing model.

## Results

The [saved notebook output](File.ipynb) reports these scores for a single stratified split with random seed 42. The baseline uses the most common training label.

| Classifier | Correct out of 105 | Accuracy | Recall for `bad` |
| --- | ---: | ---: | ---: |
| Majority baseline | 59 | 56.2% | 0% |
| Decision Tree | 63 | 60.0% | 63% |
| Extra Trees | 64 | 61.0% | 57% |
| Random Forest | 70 | 66.7% | 59% |
| XGBoost | 70 | 66.7% | 61% |

**The tie hides a difference.** XGBoost identified 28 of the 46 cases labelled `bad`. Random Forest identified 27. The decision tree caught 29 but made more errors overall. The notebook saves Random Forest. A one-case difference on this split is too small to establish a consistent advantage.

This is an educational comparison. The test set also informed model selection, so a fresh evaluation would be needed to estimate performance after selection.

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn
- XGBoost
- matplotlib, seaborn
- joblib (model/encoder serialization)

## Getting Started

### Prerequisites

```bash
python -m pip install jupyterlab pandas numpy scikit-learn xgboost matplotlib seaborn joblib
```

### Running the project

1. Clone the repo and make sure `german_credit_data.csv` is in the same directory as the notebook.
2. Open `File.ipynb` in Jupyter and run all cells top to bottom.
3. The notebook will:
   - Perform EDA and display plots
   - Clean the data and encode categorical features (saving each encoder as a `.pkl`)
   - Train and compare all four models
   - Save the best-performing model as `best_model.pkl`

### Generated files

Running the notebook writes the fitted classifier to `best_model.pkl`, the target encoder to `target_label_encoder.pkl` and a separate encoder for each categorical input. Reuse the same encoders and column order when scoring new examples.

## License

See the [Apache License 2.0](LICENSE). The classifier is an educational experiment. Its test results cover only complete records and do not establish suitability for lending decisions.
