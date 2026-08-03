"""Create a sample dataset from the full cleaned_data.csv"""
import pandas as pd

# Load the full dataset
df = pd.read_csv('data/processed/cleaned_data.csv')

# Create a 10% sample (should be ~10MB instead of 100MB)
sample = df.sample(frac=0.1, random_state=42)

# Save the sample
sample.to_csv('data/processed/cleaned_data_sample.csv', index=False)

print(f'Sample created: {len(sample)} rows (original: {len(df)} rows)')
print(f'Sample size: {sample.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB')
