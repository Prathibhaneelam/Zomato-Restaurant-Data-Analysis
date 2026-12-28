
import pandas as pd
import os

# Original dataset
file_path = r"C:\Users\YourName\Downloads\zomato.csv"

# Folder to save smaller files
output_folder = r"C:\Users\YourName\Downloads\zomato_parts"
os.makedirs(output_folder, exist_ok=True)

# Split into 5,000-row files
chunksize = 5000

for i, chunk in enumerate(
    pd.read_csv(file_path, chunksize=chunksize, encoding="latin1")
):
    output_file = os.path.join(
        output_folder, f"zomato_part_{i+1}.csv"
    )
    chunk.to_csv(output_file, index=False)

print("Dataset splitting completed!")
