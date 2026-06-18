import os
import numpy as np
import pandas as pd

def generate_synthetic_data():
    np.random.seed(42)
    n_samples = 1000
    
    # 1. Generate features
    time = np.sort(np.random.uniform(0, 86400, n_samples))
    v_features = np.random.normal(loc=0.0, scale=1.0, size=(n_samples, 28))
    # Make fraud features have different distribution to look realistic
    fraud_indices = np.random.choice(n_samples, size=15, replace=False)
    for idx in fraud_indices:
        v_features[idx] = np.random.normal(loc=1.5, scale=1.5, size=28)
        
    amount = np.random.exponential(scale=88.0, size=n_samples)
    
    # Class labels
    cls = np.zeros(n_samples, dtype=int)
    cls[fraud_indices] = 1
    
    # Build dataframe
    columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
    data = np.hstack([time.reshape(-1, 1), v_features, amount.reshape(-1, 1), cls.reshape(-1, 1)])
    df = pd.DataFrame(data, columns=columns)
    df['Class'] = df['Class'].astype(int)
    
    # 2. Introduce duplicates
    # Duplicate 5 rows
    dup_indices = [10, 50, 100, 200, 500]
    df_dups = df.iloc[dup_indices].copy()
    df = pd.concat([df, df_dups], ignore_index=True)
    
    # 3. Introduce missing values (safe columns to drop or impute)
    # V1: 3 missing values
    df.loc[12, 'V1'] = np.nan
    df.loc[75, 'V1'] = np.nan
    df.loc[250, 'V1'] = np.nan
    # Amount: 2 missing values
    df.loc[300, 'Amount'] = np.nan
    df.loc[600, 'Amount'] = np.nan
    
    # Create output directories
    os.makedirs('data/raw', exist_ok=True)
    
    # Save raw transactions
    df.to_csv('data/raw/transactions.csv', index=False)
    print(f"Generated synthetic transactions dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    print(f"Contains {len(dup_indices)} duplicate rows and 5 missing values.")

if __name__ == '__main__':
    generate_synthetic_data()
