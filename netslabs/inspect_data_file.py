import argparse
from pathlib import Path

import pandas as pd

parser = argparse.ArgumentParser(description="Inspect a CSV dataset.")
parser.add_argument("--file", required=True, help="Path to the CSV file")
args = parser.parse_args()

file_path = Path(args.file)
df = pd.read_csv(file_path, low_memory=False)
df.columns = [c.strip() for c in df.columns]
print(f"Loaded {file_path.name}, shape={df.shape}")

print("\nColumns & dtypes:\n", df.dtypes.to_string())
print("\nFile:", file_path.name)
for c in df.columns:
    if df[c].dtype == object and df[c].nunique() < 30:
        print(f"\nCandidate label '{c}':\n", df[c].value_counts().to_string())