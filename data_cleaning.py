
import pandas as pd
import numpy as np
from pathlib import Path

# Create output folder
Path("cleaned_data").mkdir(exist_ok=True)

# Load original datasets
blinkit = pd.read_csv("BlinkIT-Grocery-Data.csv")
swiggy = pd.read_csv("swiggy.csv")
zomato = pd.read_csv("zomato.csv")


# ==========================================
# 1. BLINKIT DATA CLEANING
# ==========================================

print("\nBLINKIT CLEANING")

blinkit_clean = blinkit.copy()

# Standardize text categories
blinkit_clean["Item Fat Content"] = (
    blinkit_clean["Item Fat Content"]
    .str.strip()
    .str.lower()
    .replace({
        "lf": "Low Fat",
        "low fat": "Low Fat",
        "reg": "Regular",
        "regular": "Regular"
    })
)

# Fill missing weights using item identifier median
blinkit_clean["Item Weight"] = (
    blinkit_clean["Item Weight"]
    .fillna(
        blinkit_clean.groupby("Item Identifier")["Item Weight"]
        .transform("median")
    )
)

# Remaining missing weights: item type median
blinkit_clean["Item Weight"] = (
    blinkit_clean["Item Weight"]
    .fillna(
        blinkit_clean.groupby("Item Type")["Item Weight"]
        .transform("median")
    )
)

print("Missing weights:", blinkit_clean["Item Weight"].isnull().sum())


# ==========================================
# 2. SWIGGY DATA CLEANING
# ==========================================

print("\nSWIGGY CLEANING")

swiggy_clean = swiggy.copy()

# Clean text columns
text_columns = ["Area", "City", "Restaurant", "Food type", "Address"]

for col in text_columns:
    swiggy_clean[col] = swiggy_clean[col].str.strip()

# Check invalid prices
swiggy_clean.loc[swiggy_clean["Price"] <= 0, "Price"] = np.nan

# Check invalid delivery times
swiggy_clean.loc[
    swiggy_clean["Delivery time"] <= 0,
    "Delivery time"
] = np.nan

print("Invalid prices:", swiggy_clean["Price"].isnull().sum())
print("Invalid delivery times:",
      swiggy_clean["Delivery time"].isnull().sum())


# ==========================================
# 3. ZOMATO DATA CLEANING
# ==========================================

print("\nZOMATO CLEANING")

zomato_clean = zomato.copy()

# Remove unnecessary spaces
for col in zomato_clean.select_dtypes(include="str").columns:
    zomato_clean[col] = zomato_clean[col].str.strip()

# Convert ratings into numeric values
zomato_clean["rate"] = (
    zomato_clean["rate"]
    .str.replace("/5", "", regex=False)
    .replace({"NEW": np.nan, "-": np.nan, "": np.nan})
)

zomato_clean["rate"] = pd.to_numeric(
    zomato_clean["rate"],
    errors="coerce"
)

# Convert approximate cost into numeric values
cost_col = "approx_cost(for two people)"

zomato_clean[cost_col] = (
    zomato_clean[cost_col]
    .str.replace(",", "", regex=False)
)

zomato_clean[cost_col] = pd.to_numeric(
    zomato_clean[cost_col],
    errors="coerce"
)

# Standardize yes/no values
for col in ["online_order", "book_table"]:
    zomato_clean[col] = (
        zomato_clean[col].str.lower()
    )

# Show missing values after conversion
print("\nZomato missing values:")
print(zomato_clean.isnull().sum())


# ==========================================
# 4. SAVE CLEANED DATASETS
# ==========================================

blinkit_clean.to_csv(
    "cleaned_data/blinkit_clean.csv", index=False
)

swiggy_clean.to_csv(
    "cleaned_data/swiggy_clean.csv", index=False
)

zomato_clean.to_csv(
    "cleaned_data/zomato_clean.csv", index=False
)

print("\n================================")
print("DATA CLEANING COMPLETED!")
print("================================")

print("Blinkit:", blinkit_clean.shape)
print("Swiggy:", swiggy_clean.shape)
print("Zomato:", zomato_clean.shape)
