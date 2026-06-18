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
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, f1_score,
    roc_curve, precision_recall_curve, auc, PrecisionRecallDisplay, RocCurveDisplay
)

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
        'f1_score': f1_score,
        'roc_curve': roc_curve,
        'precision_recall_curve': precision_recall_curve,
        'auc': auc,
        'PrecisionRecallDisplay': PrecisionRecallDisplay,
        'RocCurveDisplay': RocCurveDisplay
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

print("Running Phase 5: Evaluation and Insights...")
p5_cells = [
    {
        "type": "markdown",
        "source": """# Phase 5: Evaluation and Insights
This notebook loads the saved best-performing model, evaluates its classification performance on the test set, plots key metrics (Confusion Matrix, ROC Curve, and Precision-Recall Curve), analyzes feature importances, and visualizes fraud trends to deliver actionable insights."""
    },
    {
        "type": "code",
        "source": """import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, f1_score,
    roc_curve, precision_recall_curve, auc
)

# Set style
sns.set_theme(style="whitegrid")

# Load dataset
df = pd.read_csv('data/processed/transactions_clean.csv')

# Feature Engineering (must match Phase 4 exactly)
df['Hour'] = (df['Time'] // 3600) % 24
df['Amount_bucket'] = pd.qcut(df['Amount'], q=3, labels=['low', 'medium', 'high'], duplicates='drop')
df['Amount_bucket_encoded'] = df['Amount_bucket'].cat.codes

drop_cols = ['Class', 'Time', 'Amount', 'Amount_bucket']
X = df.drop(columns=drop_cols)
y = df['Class']

# Re-create split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Load saved model
model = joblib.load('models/fraud_model.pkl')
print("Model loaded successfully.")"""
    },
    {
        "type": "markdown",
        "source": """### 1. Classification Performance Metrics"""
    },
    {
        "type": "code",
        "source": """preds = model.predict(X_test)
probs = model.predict_proba(X_test)[:, 1]

print("=== Confusion Matrix ===")
cm = confusion_matrix(y_test, preds)
print(cm)

print("\\n=== Classification Report ===")
print(classification_report(y_test, preds))

print(f"ROC AUC Score: {roc_auc_score(y_test, probs):.4f}")
print(f"F1 Score: {f1_score(y_test, preds):.4f}")"""
    },
    {
        "type": "markdown",
        "source": """### 2. Plot Confusion Matrix and ROC Curve"""
    },
    {
        "type": "code",
        "source": """# Confusion Matrix Heatmap
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Legitimate', 'Fraudulent'],
            yticklabels=['Legitimate', 'Fraudulent'])
plt.title('Confusion Matrix Heatmap')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('reports/figures/confusion_matrix_heatmap.png', dpi=300)
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, probs)
roc_auc = roc_auc_score(y_test, probs)

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('reports/figures/roc_curve.png', dpi=300)
plt.show()"""
    },
    {
        "type": "markdown",
        "source": """### 3. Plot Precision-Recall Curve"""
    },
    {
        "type": "code",
        "source": """precision, recall, _ = precision_recall_curve(y_test, probs)
pr_auc = auc(recall, precision)

plt.figure(figsize=(7, 6))
plt.plot(recall, precision, color='blue', lw=2, label=f'Precision-Recall curve (area = {pr_auc:.4f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig('reports/figures/precision_recall_curve.png', dpi=300)
plt.show()"""
    },
    {
        "type": "markdown",
        "source": """### 4. Plot Feature Importances (Random Forest Model)
To understand top fraud indicators, we train a Random Forest model on the training set and display the top 10 feature importances."""
    },
    {
        "type": "code",
        "source": """rf = RandomForestClassifier(class_weight='balanced', random_state=42)
rf.fit(X_train, y_train)

importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]
features_sorted = [X.columns[i] for i in indices]

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices[:10]], y=features_sorted[:10], palette='viridis', hue=features_sorted[:10], legend=False)
plt.title('Top 10 Feature Importances (Random Forest)')
plt.xlabel('Relative Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('reports/figures/feature_importances.png', dpi=300)
plt.show()"""
    },
    {
        "type": "markdown",
        "source": """### 5. Final Fraud Trends Visualization
We plot the predicted fraud rate (average predicted probability) by hour of day to identify high-risk hours."""
    },
    {
        "type": "code",
        "source": """# Calculate predictions on the entire cleaned dataset for analysis
df['predicted_prob'] = model.predict_proba(X)[:, 1]

# Average probability by hour
hourly_fraud = df.groupby('Hour')['predicted_prob'].mean().reset_index()

plt.figure(figsize=(12, 6))
sns.lineplot(data=hourly_fraud, x='Hour', y='predicted_prob', marker='o', color='#d62728', lw=2)
plt.title('Average Predicted Fraud Probability by Hour of Day')
plt.xlabel('Hour of Day (0-23)')
plt.ylabel('Average Fraud Probability')
plt.xticks(range(24))
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('reports/figures/predicted_fraud_rate_by_hour.png', dpi=300)
plt.show()"""
    }
]

p5_nb = run_and_format_cells(p5_cells)
with open('notebooks/05_evaluation_and_insights.ipynb', 'w') as f:
    json.dump(p5_nb, f, indent=2)

print("Phase 5 completed and notebook written.")
