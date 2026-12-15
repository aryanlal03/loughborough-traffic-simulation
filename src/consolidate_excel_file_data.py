""" NOTE:
This script is only for viewing/evidencing purposes and won't function without the csv
data files from the dft.gov.uk website which have not been included in the base directory folder.
Since the combined_traffic_data.csv in already included in the folder - this script does not need
to be run.

NOTE: Code references at end of file
"""

"""
Merge CSVs into one file called ‘combined_traffic_data.csv’.
Handy for batching all the separate DfT count CSV files. 
"""

import pandas as pd
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
directory = PROJECT_ROOT / "data" / "raw"

# Get all CSV files in the directory
all_files = [
    os.path.join(directory, f)
    for f in os.listdir(directory)
    if f.endswith('.csv')
]

if not all_files:
    print("No CSV files found in the directory.")
    exit()

# List to hold dataframes
dfs = []
columns = None

for file in all_files:
    if columns is None:
        # first file: read with header
        df = pd.read_csv(file)   # code from [1]
        columns = df.columns
        dfs.append(df)
    else:
        # subsequent files: skip header and use columns from first file
        df = pd.read_csv(file, header=None, skiprows=1)
        df.columns = columns
        dfs.append(df)

# Combine all separate csv files and save into one centralised csv file
combined_df = pd.concat(dfs, ignore_index=True)
output_path = PROJECT_ROOT / "data" / "combined_traffic_data.csv"
combined_df.to_csv(output_path, index=False)

print(f"Successfully merged {len(all_files)} files.")
print(f"Combined data saved to: {output_path}")


# Code References
# -------------------------------------------------
# [1] pandas read_csv – https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
# [2] pandas concat  – https://pandas.pydata.org/docs/reference/api/pandas.concat.html