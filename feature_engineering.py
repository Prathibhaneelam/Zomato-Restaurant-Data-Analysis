
import pandas as pd
import numpy as np

# Load cleaned datasets
blinkit = pd.read_csv("cleaned_data/blinkit_clean.csv")
swiggy = pd.read_csv("cleaned_data/swiggy_clean.csv")
zomato = pd.read_csv("cleaned_data/zomato_clean.csv")


# ===================================
# 1. BLINKIT FEATURE ENGINEERING
# ===================================

# Outlet age relative to 2022
blinkit["Outlet Age"] = (
    2022 - blinkit["Outlet Establishment Year"]
)

# Sales category based on median
blinkit["Sales Category"] = pd.cut(
    blinkit["Sales"],
    bins=[-np.inf, blinkit["Sales"].median(), np.inf],
    labels=["Low Sales", "High Sales"],
    include_lowest=True
)

# ===================================
# 2. SWIGGY FEATURE ENGINEERING
# ===================================

# Delivery performance
swiggy["Delivery Category"] = pd.cut(
    swiggy["Delivery time"],
    bins=[0, 30, 60, np.inf],
    labels=["Fast", "Moderate", "Slow"],
    include_lowest=True
)

# Restaurant rating category
swiggy["Rating Category"] = pd.cut(
    swiggy["Avg ratings"],
    bins=[0, 3, 4, 5],
    labels=["Low", "Average", "Excellent"],
    include_lowest=True
)

# ===================================
# 3. ZOMATO FEATURE ENGINEERING
# ===================================

# Rating category
zomato["Rating Category"] = pd.cut(
    zomato["rate"],
    bins=[0, 2.5, 3.5, 4.5, 5],
    labels=["Poor", "Average", "Good", "Excellent"],
    include_lowest=True
)

# Approximate cost category
cost = "approx_cost(for two people)"

zomato["Cost Category"] = pd.cut(
    zomato[cost],
    bins=[-np.inf, 300, 600, 1000, np.inf],
    labels=["Budget", "Moderate", "Expensive", "Premium"]
)

# ===================================
# 4. SAVE FEATURE-ENGINEERED DATA
# ===================================

blinkit.to_csv(
    "cleaned_data/blinkit_features.csv", index=False
)

swiggy.to_csv(
    "cleaned_data/swiggy_features.csv", index=False
)

zomato.to_csv(
    "cleaned_data/zomato_features.csv", index=False
)

print("FEATURE ENGINEERING COMPLETED!")

print("Blinkit:", blinkit.shape)
print("Swiggy:", swiggy.shape)
print("Zomato:", zomato.shape)
