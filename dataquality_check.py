
import pandas as pd
import numpy as np

# Load datasets
blinkit = pd.read_csv("BlinkIT-Grocery-Data.csv")
swiggy = pd.read_csv("swiggy.csv")
zomato = pd.read_csv("zomato.csv")

datasets = {
    "BLINKIT": blinkit,
    "SWIGGY": swiggy,
    "ZOMATO": zomato
}

for name, df in datasets.items():

    print("\n" + "=" * 50)
    print(f"{name} DATA QUALITY REPORT")
    print("=" * 50)
    #Identifies column data types
    print("\nDATA TYPES:")
    print(df.dtypes)
    #Finds duplicate rows
    print("\nDUPLICATE ROWS:")
    print(df.duplicated().sum())
    #Detects missing values
    print("\nMISSING VALUE PERCENTAGE:")
    #Counts distinct values
    missing = (df.isnull().mean() * 100).round(2)
    print(missing[missing > 0])
    print("\nUNIQUE VALUES:")
    print(df.nunique())
    #Calculates statistical summaries
    print("\nSTATISTICAL SUMMARY:")
    print(df.describe(include="all").T)
