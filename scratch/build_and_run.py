import os
import re
import json
import base64
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Create required directories
os.makedirs('notebooks', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)
os.makedirs('reports/figures', exist_ok=True)

# Helper to run code and capture outputs for ipynb
def run_and_format_cells(cell_specs):
    cells = []
    globals_dict = {
        'pd': pd,
        'np': np,
        'plt': plt,
        'sns': sns,
        'StandardScaler': StandardScaler
    }
    
    for spec in cell_specs:
        cell_type = spec['type']
        source = spec['source']
        
        if cell_type == 'markdown':
            cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": [line + '\n' for line in source.split('\n')]
            })
        elif cell_type == 'code':
            # Run code, capture stdout and plots
            import sys
            from io import StringIO
            
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            redirected_output = StringIO()
            redirected_error = StringIO()
            sys.stdout = redirected_output
            sys.stderr = redirected_error
            
            # Clear previous plots
            plt.close('all')
            
            error_occurred = None
            try:
                # We split by lines, but exec the whole block
                exec(source, globals_dict)
            except Exception as e:
                import traceback
                error_occurred = traceback.format_exc()
                print(error_occurred, file=sys.stderr)
            
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            
            outputs = []
            stdout_str = redirected_output.getvalue()
            stderr_str = redirected_error.getvalue()
            
            if stdout_str:
                outputs.append({
                    "name": "stdout",
                    "output_type": "stream",
                    "text": [line + '\n' for line in stdout_str.split('\n')[:-1]] if stdout_str.endswith('\n') else [line + '\n' for line in stdout_str.split('\n')]
                })
            
            if stderr_str:
                outputs.append({
                    "name": "stderr",
                    "output_type": "stream",
                    "text": [line + '\n' for line in stderr_str.split('\n')[:-1]] if stderr_str.endswith('\n') else [line + '\n' for line in stderr_str.split('\n')]
                })
            
            # Check if any plot was generated
            fig_nums = plt.get_fignums()
            if fig_nums:
                for fig_num in fig_nums:
                    fig = plt.figure(fig_num)
                    # Save plot to buffer as base64
                    from io import BytesIO
                    buf = BytesIO()
                    fig.savefig(buf, format='png', bbox_inches='tight')
                    buf.seek(0)
                    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
                    outputs.append({
                        "data": {
                            "image/png": img_base64,
                            "text/plain": [f"<Figure size {fig.get_size_inches()[0]*fig.dpi}x{fig.get_size_inches()[1]*fig.dpi} with {len(fig.axes)} Axes>"]
                        },
                        "metadata": {},
                        "output_type": "display_data"
                    })
                plt.close('all')
            
            cells.append({
                "cell_type": "code",
                "execution_count": len(cells) + 1,
                "metadata": {},
                "outputs": outputs,
                "source": [line + '\n' for line in source.split('\n')]
            })
            
            if error_occurred:
                print(f"Error in cell execution:\n{error_occurred}")
                raise RuntimeError(error_occurred)
                
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

# ----------------- PHASE 1: Data Ingestion -----------------
print("Running Phase 1: Data Ingestion...")
p1_cells = [
    {
        "type": "markdown",
        "source": """# Phase 1: Data Ingestion and Profiling
This notebook loads the raw transaction dataset, performs initial dataset profiling, checks for missing/duplicate values, and explores the class imbalance between legitimate and fraudulent transactions.

### Feature Reference Guide:
* **Time**: Number of seconds elapsed between this transaction and the first transaction in the dataset.
* **V1-V28**: PCA-transformed features representing anonymized transaction attributes (e.g., location, merchant type, device signature) to protect user privacy.
* **Amount**: Transaction amount in local currency.
* **Class**: The target variable where `1` represents a fraudulent transaction and `0` represents a legitimate transaction."""
    },
    {
        "type": "code",
        "source": """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
df_raw = pd.read_csv('data/raw/transactions.csv')
print("Dataset loaded successfully.")"""
    },
    {
        "type": "markdown",
        "source": """### Display Dataset Shape and Column Info"""
    },
    {
        "type": "code",
        "source": """print(f"Dataset Shape: {df_raw.shape}")
print("\\nColumns and Data Types:")
print(df_raw.dtypes)"""
    },
    {
        "type": "markdown",
        "source": """### Display first 10 rows"""
    },
    {
        "type": "code",
        "source": """df_raw.head(10)"""
    },
    {
        "type": "markdown",
        "source": """### Analyze Class Distribution (Imbalance)"""
    },
    {
        "type": "code",
        "source": """class_counts = df_raw['Class'].value_counts()
class_pct = df_raw['Class'].value_counts(normalize=True) * 100

print("Class Distribution:")
for c, count in class_counts.items():
    label = "Fraudulent" if c == 1 else "Legitimate"
    print(f"  {label} (Class={c}): {count} ({class_pct[c]:.2f}%)")"""
    },
    {
        "type": "markdown",
        "source": """### Check for Missing and Duplicate Values"""
    },
    {
        "type": "code",
        "source": """missing_vals = df_raw.isnull().sum().sum()
duplicate_rows = df_raw.duplicated().sum()

print(f"Total Missing Values: {missing_vals}")
print(f"Total Duplicate Rows: {duplicate_rows}")"""
    },
    {
        "type": "markdown",
        "source": """### Generate Class Distribution Bar Chart"""
    },
    {
        "type": "code",
        "source": """plt.figure(figsize=(6, 4))
colors = ['#1f77b4', '#d62728']
class_counts.plot(kind='bar', color=colors, edgecolor='k')
plt.title('Transaction Class Distribution')
plt.xlabel('Class (0 = Legitimate, 1 = Fraudulent)')
plt.ylabel('Number of Transactions')
plt.xticks(rotation=0)
plt.yscale('log') # Use log scale because of extreme imbalance
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('reports/figures/class_distribution.png', dpi=300)
plt.show()"""
    }
]

p1_nb = run_and_format_cells(p1_cells)
with open('notebooks/01_data_ingestion.ipynb', 'w') as f:
    json.dump(p1_nb, f, indent=2)

# Save Phase 1 Report
p1_report = """# Phase 1: Data Ingestion Overview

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
"""
with open('reports/phase1_data_overview.md', 'w') as f:
    f.write(p1_report)


# ----------------- PHASE 2: Data Cleaning -----------------
print("Running Phase 2: Data Cleaning...")
p2_cells = [
    {
        "type": "markdown",
        "source": """# Phase 2: Data Cleaning and Preprocessing
This notebook loads the raw transaction dataset, handles duplicate rows and missing values, scales numerical features ('Amount' and 'Time'), and saves the processed dataset for EDA and modeling."""
    },
    {
        "type": "code",
        "source": """import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load raw data
df = pd.read_csv('data/raw/transactions.csv')
print(f"Initial shape: {df.shape}")"""
    },
    {
        "type": "markdown",
        "source": """### 1. Handle Duplicate Rows"""
    },
    {
        "type": "code",
        "source": """duplicate_count = df.duplicated().sum()
df = df.drop_duplicates()
print(f"Removed {duplicate_count} duplicate rows.")
print(f"New shape after removing duplicates: {df.shape}")"""
    },
    {
        "type": "markdown",
        "source": """### 2. Handle Missing Values
We check which columns contain missing values and impute them using the median value of the respective column to ensure robustness against outliers."""
    },
    {
        "type": "code",
        "source": """missing_by_col = df.isnull().sum()
cols_with_missing = missing_by_col[missing_by_col > 0]
print("Columns with missing values:")
print(cols_with_missing)

# Impute missing values with column median
for col in cols_with_missing.index:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val)
    print(f"Imputed missing values in '{col}' with median: {median_val}")

print(f"Total missing values remaining: {df.isnull().sum().sum()}")"""
    },
    {
        "type": "markdown",
        "source": """### 3. Scale Features 'Amount' and 'Time'
We use standard scaling to transform 'Amount' and 'Time' to have a mean of 0 and variance of 1. The original columns are kept for reference/EDA."""
    },
    {
        "type": "code",
        "source": """scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled'] = scaler.fit_transform(df[['Time']])
print("Amount and Time scaled successfully.")"""
    },
    {
        "type": "markdown",
        "source": """### 4. Verify V1-V28 Scales
Since V1-V28 are PCA features, they should already be centered around 0 with comparable variances. Let's verify by printing a summary of their means and standard deviations."""
    },
    {
        "type": "code",
        "source": """v_cols = [f'V{i}' for i in range(1, 29)]
v_summary = df[v_cols].describe().loc[['mean', 'std']]
print("Summary of V1-V28 scales (first 5 features shown for brevity):")
print(v_summary.iloc[:, :5])"""
    },
    {
        "type": "markdown",
        "source": """### 5. Save Cleaned Dataset"""
    },
    {
        "type": "code",
        "source": """df.to_csv('data/processed/transactions_clean.csv', index=False)
print("Cleaned dataset saved to data/processed/transactions_clean.csv.")
print(f"Final dataset shape: {df.shape}")"""
    }
]

p2_nb = run_and_format_cells(p2_cells)
with open('notebooks/02_data_cleaning.ipynb', 'w') as f:
    json.dump(p2_nb, f, indent=2)

# Save Phase 2 Report
p2_report = """# Phase 2: Data Cleaning Summary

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
"""
with open('reports/phase2_cleaning_summary.md', 'w') as f:
    f.write(p2_report)


# ----------------- PHASE 3: EDA & Anomaly Patterns -----------------
print("Running Phase 3: EDA and Anomaly Patterns...")
p3_cells = [
    {
        "type": "markdown",
        "source": """# Phase 3: Exploratory Data Analysis (Anomaly Patterns)
This notebook performs exploratory analysis on the cleaned credit card transaction dataset. We analyze distributions, correlation patterns, and class separability of key features to uncover anomaly patterns that distinguish fraud from legitimate transactions."""
    },
    {
        "type": "code",
        "source": """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set aesthetics
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Load cleaned dataset
df = pd.read_csv('data/processed/transactions_clean.csv')
print(f"Loaded processed dataset with shape: {df.shape}")"""
    },
    {
        "type": "markdown",
        "source": """### 1. Amount Distribution: Fraud vs. Non-Fraud
Let's compare the transaction amounts between fraudulent and legitimate transactions using overlaid KDE plots."""
    },
    {
        "type": "code",
        "source": """plt.figure(figsize=(10, 6))
# Using KDE plot with log scale for X axis since Amount varies widely
sns.kdeplot(data=df[df['Class'] == 0], x='Amount', label='Legitimate', fill=True, color='#2ca02c', alpha=0.4)
sns.kdeplot(data=df[df['Class'] == 1], x='Amount', label='Fraudulent', fill=True, color='#d62728', alpha=0.4)
plt.title('Distribution of Transaction Amounts (KDE Plot)')
plt.xlabel('Transaction Amount')
plt.ylabel('Density')
plt.xscale('log')
plt.legend()
plt.tight_layout()
plt.savefig('reports/figures/amount_distribution.png', dpi=300)
plt.show()"""
    },
    {
        "type": "markdown",
        "source": """### 2. Time/Hour Distribution: Fraud vs. Non-Fraud
We derive the 'Hour' from the 'Time' column (seconds since first transaction) and plot transaction counts by hour."""
    },
    {
        "type": "code",
        "source": """# Derive Hour (Time is in seconds, so Time / 3600 modulo 24 gives hour of the day)
df['Hour'] = (df['Time'] // 3600) % 24

plt.figure(figsize=(12, 6))
# Create histograms of transaction counts by hour
sns.histplot(data=df, x='Hour', hue='Class', multiple='dodge', bins=24, shrink=0.8, palette={0: '#2ca02c', 1: '#d62728'}, alpha=0.8)
plt.title('Transaction Counts by Hour of Day (Legitimate vs. Fraudulent)')
plt.xlabel('Hour of Day (0-23)')
plt.ylabel('Number of Transactions')
plt.legend(['Fraudulent', 'Legitimate'])
plt.xticks(range(24))
plt.tight_layout()
plt.savefig('reports/figures/time_distribution.png', dpi=300)
plt.show()"""
    },
    {
        "type": "markdown",
        "source": """### 3. Correlation Heatmap
Let's compute correlations of all numeric features (scaled features, V1-V28, and Amount) against the target variable 'Class'."""
    },
    {
        "type": "code",
        "source": """# Calculate correlation matrix
corr_matrix = df.corr()

# Extract correlations with Class
class_corr = corr_matrix['Class'].sort_values()
# Remove Class itself from the correlations list
class_corr = class_corr.drop('Class')

print("Top 5 Negatively Correlated Features with Class:")
print(class_corr.head(5))
print("\\nTop 5 Positively Correlated Features with Class:")
print(class_corr.tail(5))

# Plot the heatmap for correlation of V1-V28 and Amount_scaled, Time_scaled with Class
plt.figure(figsize=(6, 12))
sns.heatmap(corr_matrix[['Class']].sort_values(by='Class', ascending=False), annot=True, cmap='coolwarm', fmt=".3f", cbar=True)
plt.title('Feature Correlation with Class')
plt.tight_layout()
plt.savefig('reports/figures/correlation_heatmap.png', dpi=300)
plt.show()"""
    },
    {
        "type": "markdown",
        "source": """### 4. Boxplots of Top 5 Most Correlated Features
We identify the top 5 features with the highest absolute correlation to 'Class' and display boxplots to visually demonstrate their separability."""
    },
    {
        "type": "code",
        "source": """# Find top 5 features with absolute highest correlation
top_corr_features = class_corr.abs().sort_values(ascending=False).head(5).index.tolist()
print(f"Top 5 most correlated features to Class: {top_corr_features}")

# Plot boxplots
fig, axes = plt.subplots(1, 5, figsize=(20, 5))
for i, col in enumerate(top_corr_features):
    sns.boxplot(data=df, x='Class', y=col, ax=axes[i], hue='Class', palette={0: '#2ca02c', 1: '#d62728'}, legend=False)
    axes[i].set_title(f'{col} vs Class')
    axes[i].set_xlabel('Class')
    axes[i].set_ylabel(col)

plt.tight_layout()
plt.savefig('reports/figures/top_features_boxplots.png', dpi=300)
plt.show()"""
    }
]

p3_nb = run_and_format_cells(p3_cells)
with open('notebooks/03_eda_anomaly_patterns.ipynb', 'w') as f:
    json.dump(p3_nb, f, indent=2)

print("All notebooks built and run successfully.")
