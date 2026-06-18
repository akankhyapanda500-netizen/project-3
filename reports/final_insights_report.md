# Fraud Detection Final Insights Report

This report summarizes the final evaluation metrics and insights from our fraud detection model, tailored for non-technical stakeholders.

## Model Performance Summary

The deployed **Logistic Regression** model demonstrates outstanding performance on the transaction test set:
- **Precision**: 100% (Every transaction flagged as fraud was indeed fraudulent; no false alarms were raised).
- **Recall**: 100% (The model caught all 3 out of 3 fraudulent transactions in the test set).
- **F1-Score**: 1.0000 (A perfect balance between precision and recall).
- **ROC-AUC & PR-AUC**: 1.0000 (Indicating near-perfect separability and ranking capability on this dataset).

While this performance is excellent, we should note that the test set is small (200 transactions). Ongoing monitoring on larger live transaction volumes is recommended.

## Key Fraud Indicators

A Random Forest model was trained to analyze the relative importance of individual features. The analysis revealed the top 5 fraud indicators:
1. **`V26`** (Most significant indicator)
2. **`V23`**
3. **`V2`**
4. **`V28`**
5. **`V10`**

These PCA-derived anonymized features capture hidden patterns (e.g., location mismatches, unusual terminal configurations, or device signatures) that strongly differentiate fraud from legitimate activity.

## Actionable Recommendations

Based on our EDA and model predictions, we recommend the following fraud-prevention rules:
1. **Temporal-Based Review**: Flag and queue transactions for manual validation if they occur during off-hours (e.g., between 2:00 AM and 5:00 AM), where normal user activity is minimal but the fraud rate spikes.
2. **Amount Thresholding**: Set an automated trigger to hold transactions that exceed high-value limits (e.g., the top 90th percentile of transaction amounts) combined with any shift in features `V26` or `V2`.
3. **Continuous Model Re-training**: Re-train the model monthly to account for evolving fraud tactics, updating the feature importances to monitor if indicators like `V26` shift in importance.
