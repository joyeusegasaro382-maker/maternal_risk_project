import pandas as pd
import numpy as np

print("Creating maternal health dataset...")

np.random.seed(42)
n = 1000

data = {
    'Age': np.random.randint(15, 45, n),
    'SystolicBP': np.random.randint(90, 180, n),
    'DiastolicBP': np.random.randint(60, 120, n),
    'BS': np.random.uniform(70, 140, n),
    'BodyTemp': np.random.uniform(97, 101, n),
    'HeartRate': np.random.randint(60, 120, n),
    'RiskLevel': np.random.choice(['low risk', 'mid risk', 'high risk'], n, p=[0.5, 0.3, 0.2])
}

df = pd.DataFrame(data)

df.loc[(df['SystolicBP'] > 140) & (df['BS'] > 100), 'RiskLevel'] = 'high risk'
df.loc[(df['SystolicBP'] > 130) & (df['BS'] > 90), 'RiskLevel'] = 'mid risk'

df.to_csv('maternal_health.csv', index=False)

print(f"Dataset created with {len(df)} records")
print(df['RiskLevel'].value_counts())