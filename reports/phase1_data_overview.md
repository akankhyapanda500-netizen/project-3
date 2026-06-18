# Phase 1: Data Ingestion Overview

The raw credit card transactions dataset was successfully ingested and profiled.

## Key Metadata Findings
- **Dataset Shape**: 1005 rows, 31 columns
- **Class Distribution**:
  - Legitimate (Class=0): 995 transactions (99.00%)
  - Fraudulent (Class=1): 10 transactions (1.00%)
- **Data Quality Issues**:
  - **Missing Values**: 5 missing values detected in the raw dataset.
  - **Duplicate Rows**: 5 duplicate rows detected.

The extreme class imbalance (1.00% fraud vs. 99.00% legitimate) is typical of credit card fraud detection problems and indicates that specialized evaluation metrics (like Precision, Recall, and F1-score) and modeling techniques will be required.
