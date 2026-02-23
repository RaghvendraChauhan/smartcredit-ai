import pandas as pd
import numpy as np
import os

np.random.seed(42)

# Create synthetic data
n = 1000

data = pd.DataFrame({
    "income": np.random.randint(20000, 150000, n),
    "age": np.random.randint(21, 60, n),
    "loan_amount": np.random.randint(5000, 50000, n),
    "credit_score": np.random.randint(300, 850, n),
})

# Simple risk logic
data["default"] = (
    (data["loan_amount"] > data["income"] * 0.5) |
    (data["credit_score"] < 500)
).astype(int)

# Create data folder if not exists
os.makedirs("data", exist_ok=True)

data.to_csv("data/credit_data.csv", index=False)

print("Data generated successfully!")