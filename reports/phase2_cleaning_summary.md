# Phase 2: Data Cleaning Summary

This report documents the preprocessing steps taken to clean the transaction dataset.

## Processing Steps Taken

1. **Duplicate Row Removal**:
   - Identified 5 duplicate rows in the raw dataset.
   - Removed all duplicates, resulting in a dataset size reduction from 1005 to 1000 rows.

2. **Missing Value Imputation**:
   - Identified 5 missing values across numeric columns.
   - Missing values were successfully imputed using the column **median** values. Median imputation was chosen over dropping rows to preserve critical fraudulent records.

3. **Feature Scaling**:
   - Applied `StandardScaler` to `Amount` and `Time` features to yield `Amount_scaled` and `Time_scaled`.
   - Scaling is essential for distance-based models (like SVM or KNN) and neural networks.

4. **PCA Scaling Verification**:
   - Verified that the pre-existing PCA features `V1-V28` were already numeric and appropriately scaled with means near 0 and standard deviations near 1.

## Dataset Shape Summary
- **Raw Shape**: 1005 rows, 31 columns
- **Processed Shape**: 1000 rows, 33 columns (retained original `Amount` and `Time`, added scaled variants)
