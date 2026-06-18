import os
import json
import base64
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score

# Create required directories
os.makedirs('models', exist_ok=True)

# Helper to run code and capture outputs for ipynb
def run_and_format_cells(cell_specs):
    cells = []
    globals_dict = {
        'pd': pd,
        'np': np,
        'plt': plt,
        'sns': sns,
        'joblib': joblib,
        'train_test_split': train_test_split,
        'LogisticRegression': LogisticRegression,
        'RandomForestClassifier': RandomForestClassifier,
        'classification_report': classification_report,
        'confusion_matrix': confusion_matrix,
        'roc_auc_score': roc_auc_score,
        'f1_score': f1_score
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
            import sys
            from io import StringIO
            
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            redirected_output = StringIO()
            redirected_error = StringIO()
            sys.stdout = redirected_output
            sys.stderr = redirected_error
            
            plt.close('all')
            
            error_occurred = None
            try:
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
            
            fig_nums = plt.get_fignums()
            if fig_nums:
                for fig_num in fig_nums:
                    fig = plt.figure(fig_num)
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

print("Running Phase 4: Feature Engineering and Modeling...")
p4_cells = [
    {
        "type": "markdown",
        "source": """# Phase 4: Feature Engineering and Modeling
This notebook engineers new features, splits the data into train and test sets, trains two machine learning models (Logistic Regression and Random Forest) handling class imbalance using balanced weights, and saves the best-performing model."""
    },
    {
        "type": "code",
        "source": """import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score

# Load cleaned dataset
df = pd.read_csv('data/processed/transactions_clean.csv')
print(f"Dataset shape: {df.shape}")"""
    },
    {
        "type": "markdown",
        "source": """### 1. Feature Engineering
We will engineer two new features:
1. `Hour` derived from the `Time` column.
2. `Amount_bucket` (categorical feature representing low, medium, and high amount ranges) mapped using quantile binning, and label encoded to `Amount_bucket_encoded`."""
    },
    {
        "type": "code",
        "source": """# 1. Derive Hour
df['Hour'] = (df['Time'] // 3600) % 24

# 2. Derive Amount_bucket
df['Amount_bucket'] = pd.qcut(df['Amount'], q=3, labels=['low', 'medium', 'high'], duplicates='drop')
df['Amount_bucket_encoded'] = df['Amount_bucket'].cat.codes

print("Engineered features 'Hour' and 'Amount_bucket_encoded'.")
print(df[['Time', 'Hour', 'Amount', 'Amount_bucket', 'Amount_bucket_encoded']].head(5))"""
    },
    {
        "type": "markdown",
        "source": """### 2. Define Feature Matrix X and Target y
We drop non-numerical or unscaled features to prepare for model training."""
    },
    {
        "type": "code",
        "source": """drop_cols = ['Class', 'Time', 'Amount', 'Amount_bucket']
X = df.drop(columns=drop_cols)
y = df['Class']

print(f"Feature matrix shape: {X.shape}")
print(f"Target vector shape: {y.shape}")
print(f"Features: {list(X.columns)}")"""
    },
    {
        "type": "markdown",
        "source": """### 3. Train-Test Split with Stratification
We split the dataset using `stratify=y` to preserve the class imbalance ratio (80% train, 20% test)."""
    },
    {
        "type": "code",
        "source": """X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training shape: {X_train.shape}, Labels distribution:\\n{y_train.value_counts(normalize=True)}")
print(f"Testing shape: {X_test.shape}, Labels distribution:\\n{y_test.value_counts(normalize=True)}")"""
    },
    {
        "type": "markdown",
        "source": """### 4. Model Training and Evaluation
We train:
1. **Logistic Regression** (with `class_weight='balanced'`)
2. **Random Forest Classifier** (with `class_weight='balanced'`)"""
    },
    {
        "type": "code",
        "source": """# 1. Logistic Regression
lr_model = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)
lr_probs = lr_model.predict_proba(X_test)[:, 1]

print("=== Logistic Regression Performance ===")
print("Confusion Matrix:")
print(confusion_matrix(y_test, lr_preds))
print("\\nClassification Report:")
print(classification_report(y_test, lr_preds))
print(f"ROC AUC Score: {roc_auc_score(y_test, lr_probs):.4f}")
print(f"F1 Score: {f1_score(y_test, lr_preds):.4f}")"""
    },
    {
        "type": "code",
        "source": """# 2. Random Forest Classifier
rf_model = RandomForestClassifier(class_weight='balanced', random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
rf_probs = rf_model.predict_proba(X_test)[:, 1]

print("=== Random Forest Performance ===")
print("Confusion Matrix:")
print(confusion_matrix(y_test, rf_preds))
print("\\nClassification Report:")
print(classification_report(y_test, rf_preds))
print(f"ROC AUC Score: {roc_auc_score(y_test, rf_probs):.4f}")
print(f"F1 Score: {f1_score(y_test, rf_preds):.4f}")"""
    },
    {
        "type": "markdown",
        "source": """### 5. Select and Save the Best Model
We compare the performance metrics and save the best-performing model."""
    },
    {
        "type": "code",
        "source": """# Evaluate F1-Scores and ROC AUC scores
lr_f1 = f1_score(y_test, lr_preds)
rf_f1 = f1_score(y_test, rf_preds)

best_model = rf_model if rf_f1 >= lr_f1 else lr_model
best_model_name = "Random Forest" if rf_f1 >= lr_f1 else "Logistic Regression"

print(f"Best model based on F1-Score: {best_model_name}")

# Save model
joblib.dump(best_model, 'models/fraud_model.pkl')
print("Best model successfully saved to 'models/fraud_model.pkl'.")

# Confirm file exists and check size
import os
print(f"Saved model file path: models/fraud_model.pkl")
print(f"Model file size: {os.path.getsize('models/fraud_model.pkl') / 1024:.2f} KB")"""
    }
]

p4_nb = run_and_format_cells(p4_cells)
with open('notebooks/04_feature_engineering_modeling.ipynb', 'w') as f:
    json.dump(p4_nb, f, indent=2)

print("Phase 4 completed and notebook written.")
