import pandas as pd
import numpy as np

def generate_sample_data(filename="test_data.csv"):
    df = pd.DataFrame({
        'Age': [25, 30, np.nan, 35, 40, np.nan, 50, 22, 28, np.nan],
        'Salary': [50000, np.nan, 60000, 65000, np.nan, 80000, 90000, 45000, np.nan, 70000],
        'Department': ['IT', 'HR', 'IT', np.nan, 'Sales', 'HR', 'IT', 'Sales', 'IT', 'HR'],
        'Purchased': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    })
    df.to_csv(filename, index=False)
    print(f"✅ {filename} created successfully!")

if __name__ == "__main__":
    generate_sample_data()
