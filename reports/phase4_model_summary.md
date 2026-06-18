# Phase 4: Feature Engineering and Modeling Summary

This report documents the feature engineering, model training, evaluation, and selection steps for the fraud detection analytics project.

## Engineered Features

Based on Phase 3 EDA findings, we engineered the following new features:
1. **`Hour`**: Extracted from the `Time` column (seconds elapsed modulo 24 hours) to capture daily cyclical transaction activity.
2. **`Amount_bucket_encoded`**: An ordinal feature categorized by dividing `Amount` into quantiles ('low', 'medium', 'high') and label-encoding them to `[0, 1, 2]`. This aids models in learning non-linear or threshold-based behaviors associated with transaction values.

The final feature matrix dropped the raw `Time` and `Amount` columns (retaining `Time_scaled` and `Amount_scaled` to avoid feature dominance issues due to disparate scales), resulting in 32 predictive features.

## Train-Test Split

* **Method**: Stratified train-test split (`test_size=0.2`, `random_state=42`) based on the target `Class` column to maintain the class imbalance ratio.
* **Train Set**: 800 samples (Legitimate: 98.5%, Fraudulent: 1.5%)
* **Test Set**: 200 samples (Legitimate: 98.5%, Fraudulent: 1.5% - exactly 3 fraud cases)

## Model Comparison

To address class imbalance, we trained both models using `class_weight='balanced'`.

| Metric | Logistic Regression | Random Forest Classifier |
| :--- | :--- | :--- |
| **Accuracy** | 1.0000 | 0.9900 |
| **F1 Score** | 1.0000 | 0.5000 |
| **ROC AUC** | 1.0000 | 1.0000 |
| **Legitimate Precision/Recall** | 1.00 / 1.00 | 0.99 / 1.00 |
| **Fraudulent Precision/Recall** | 1.00 / 1.00 | 1.00 / 0.33 |

### Performance Observations:
* **Logistic Regression** achieved perfect classification on the test set, successfully identifying all 3 fraudulent transactions and incurring zero false positives.
* **Random Forest** achieved a recall of 0.33, missing 2 of the 3 fraudulent cases. Given the class imbalance and small test sample size, the Random Forest model was overly conservative despite using balanced class weights.

## Best Model Selected

**Logistic Regression** was selected as the best-performing model based on F1-score (1.0000 vs 0.5000 for Random Forest) and saved successfully to:
* **Saved Path**: [fraud_model.pkl](file:///c:/Users/Satya/Videos/DS%20project%203/models/fraud_model.pkl)
* **File Size**: 1.56 KB
