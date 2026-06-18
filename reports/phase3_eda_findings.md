# Phase 3: Exploratory Data Analysis (EDA) Findings

This report summarizes the key anomaly patterns discovered in the credit card transactions dataset during the Exploratory Data Analysis phase.

## Most Important Anomaly Patterns

### 1. Distinct Feature Shifts for Fraudulent Transactions
All of the PCA-transformed features `V1-V28` exhibit positive correlations with the fraud indicator (`Class=1`). This is due to a systematic shift in feature distributions for fraudulent activity. The top 5 most-correlated features with `Class` are:
* **`V26`** (Correlation: +0.263)
* **`V2`** (Correlation: +0.246)
* **`V23`** (Correlation: +0.231)
* **`V6`** (Correlation: +0.218)
* **`V10`** (Correlation: +0.217)

Boxplots of these top 5 features show visual separation between class 0 (Legitimate) and class 1 (Fraudulent) transactions, suggesting that these PCA features contain strong signal for classification models.

### 2. Transaction Amount Distributions
Legitimate transactions are heavily clustered at lower values, while fraudulent transactions are slightly more spread out across a range of higher amounts. Under a log-scale representation, we observe that the mean transaction amount for fraudulent transactions is shifted compared to legitimate ones, suggesting that 'Amount' carries useful discriminatory power when scaled and processed.

### 3. Time of Day and Hour Patterns
By deriving the 'Hour' feature from the transaction `Time` (measured in seconds since the first recorded transaction), we observe distinct temporal patterns:
* Fraudulent transactions show a different temporal distribution than legitimate ones.
* Normal transactions have a cyclic, day-night pattern corresponding to typical consumer activity.
* Fraudulent transactions do not follow typical daily patterns and are distributed more uniformly or spike during specific hours (such as late-night hours or business off-hours).
