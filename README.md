# Bank Term Deposit Subscription Classification

## Problem statement
Build and compare five supervised classification models that predict whether a bank client will subscribe to a term deposit (`y = yes/no`) from direct-marketing campaign and client attributes.

## Dataset description
- **Dataset:** Bank Marketing (`bank-full.csv`)
- **Source:** UCI Machine Learning Repository - https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Size:** 45,211 instances, 16 predictor features, and one binary target.
- **Target:** `y` (`yes` = subscribed; `no` = did not subscribe).
- **Feature types:** 7 numeric and 9 categorical features.
- **Class distribution:** 39,922 `no` (88.30%) and 5,289 `yes` (11.70%); therefore class imbalance is present.

## GitHub repository link
**Replace before submission:** `ADD_YOUR_GITHUB_REPOSITORY_URL`

## Preprocessing
1. Read the semicolon-delimited CSV.
2. Check and remove exact duplicates (found: 0).
3. Treat categorical `unknown` values as unavailable data and convert them to missing values.
4. Split data 80:20 using stratification and `random_state=42`.
5. Fit all preprocessing only on training data through scikit-learn pipelines.
6. Numeric features: median imputation and standard scaling.
7. Categorical features: most-frequent imputation and one-hot encoding with unknown-category handling.
8. Examine class imbalance; use class weighting for Logistic Regression, Decision Tree, and Random Forest.

> UCI identifies this dataset as having no formal missing values. For this assignment, the explicit `unknown` category is treated as unavailable information so that missing-value handling is demonstrated transparently.

## Models and configurations
- Logistic Regression: `max_iter=2000`, `class_weight='balanced'`
- Decision Tree: `max_depth=10`, `min_samples_leaf=10`, `class_weight='balanced'`
- kNN: `n_neighbors=11`, distance weighting
- Gaussian Naive Bayes: default Gaussian likelihood settings
- Random Forest: 250 trees, `min_samples_leaf=2`, `class_weight='balanced_subsample'`

## Results

| ML Model Name            |   Accuracy |    AUC |   Precision |   Recall |     F1 |    MCC |
|:-------------------------|-----------:|-------:|------------:|---------:|-------:|-------:|
| Random Forest (Ensemble) |     0.8987 | 0.9238 |      0.5621 |   0.6078 | 0.5840 | 0.5270 |
| Logistic Regression      |     0.8387 | 0.9020 |      0.4031 |   0.7883 | 0.5334 | 0.4848 |
| Decision Tree            |     0.8112 | 0.8727 |      0.3641 |   0.8214 | 0.5045 | 0.4603 |
| kNN                      |     0.8985 | 0.8599 |      0.6383 |   0.3053 | 0.4130 | 0.3949 |
| Naive Bayes              |     0.8519 | 0.8021 |      0.3946 |   0.4972 | 0.4400 | 0.3591 |

## Observations
- **Logistic Regression:** Strong AUC and the second-highest recall. Class weighting increases identification of subscribers, with a precision trade-off.
- **Decision Tree:** Highest recall, but lower accuracy and AUC than the linear and ensemble models, indicating more false positives and weaker ranking performance.
- **kNN:** High accuracy but low recall on the minority class; the accuracy is influenced by the dominant `no` class.
- **Naive Bayes:** Moderate recall and lower AUC/MCC, consistent with its simplifying conditional-independence assumption.
- **Random Forest:** Best overall model by AUC, F1, and MCC, with the strongest balance between minority-class detection and overall discrimination.
- **Overall winner:** Random Forest (Ensemble).

## Repository structure
```
assignment_project/
|-- README.md
|-- requirements.txt
|-- bank-full.csv
|-- test_data.csv
|-- model_comparison.csv
|-- model_comparison_visualization.png
|-- figures/
|   |-- class_distribution.png
|   `-- model_metrics.png
|-- model/
|   |-- Bank_Marketing_Classification_Assignment.ipynb
|   `-- *.joblib
`-- metrics/
    |-- model_metrics.csv
    |-- confusion_logistic_regression.csv
    |-- confusion_random_forest_ensemble.csv
    |-- confusion_knn.csv
    |-- confusion_decision_tree.csv
    |-- confusion_naive_bayes.csv
    `-- data_summary.json
```

## Execution instructions
1. Place `bank-full.csv` in the parent directory of `assignment_project`, or update `DATA` in `model/train_models.py`.
2. Create and activate a Python virtual environment.
3. Install dependencies: `pip install -r requirements.txt`.
4. Run: `python model/train_models.py`.
5. Review `model_metrics.csv` and the files in `figures/`.

## Reproducibility
The train-test split and model random states use seed 42. The exported `test_data.csv` contains the held-out 20% test partition used for evaluation.

## Submission reminders
- Add your GitHub repository URL to this README and the PDF.
- Run the project on BITS Virtual Lab and insert the execution screenshot into the report.
- Review and rewrite explanatory observations in your own words to comply with academic-integrity requirements.
