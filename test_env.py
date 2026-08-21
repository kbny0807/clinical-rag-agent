import pandas as pd
import numpy as np

# Create a small dictionary of mock data
mock_data = {
    'Timestamp': pd.date_range(start='2026-08-21', periods=3, freq='D'),
    'Concentration_A': [10.5, 9.2, 8.8],
    'Status': ['Stable', 'Warning', 'Critical']
}

# Convert the dictionary into a Pandas DataFrame
df = pd.DataFrame(mock_data)

# Print the results to the terminal
print("✅ Python environment is active!")
print("✅ Pandas is successfully formatting data:\n")
print(df)