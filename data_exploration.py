import pandas as pd
blinkit=pd.read_csv("BlinkIT-Grocery-Data.csv")
swiggy=pd.read_csv("swiggy.csv")
zomato=pd.read_csv("zomato.csv")
datasets= {
     "Blinkit": blinkit,
    "Swiggy": swiggy,
    "Zomato": zomato
}
for name, df in datasets.items():
    print(f"\n========== {name} DATASET ==========")
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nMissing Values:")
    print(df.isnull().sum())