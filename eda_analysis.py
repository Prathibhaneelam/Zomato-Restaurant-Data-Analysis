
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load feature-engineered Blinkit data
blinkit = pd.read_csv("cleaned_data/blinkit_features.csv")

# Display basic information
print("Dataset Shape:", blinkit.shape)

print("\nFirst 5 Records:")
print(blinkit.head())

print("\nDataset Information:")
blinkit.info()

print("\nStatistical Summary:")
print(blinkit.describe())

plt.figure(figsize=(10, 5))

sns.histplot(
    data=blinkit,
    x="Sales",
    bins=30,
    kde=True
)

plt.title("Distribution of Blinkit Sales")
plt.xlabel("Sales")
plt.ylabel("Number of Records")

plt.show()

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=blinkit,
    x="Outlet Type",
    y="Sales"
)

plt.title("Sales Distribution by Outlet Type")
plt.xlabel("Outlet Type")
plt.ylabel("Sales")
plt.xticks(rotation=20)

plt.tight_layout()
plt.show()


# SALES BY OUTLET LOCATION TYPE

location_sales = blinkit.groupby(
    "Outlet Location Type"
)["Sales"].mean().reset_index()

print("\nAverage Sales by Location Type:")
print(location_sales)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=location_sales,
    x="Outlet Location Type",
    y="Sales"
)

plt.title("Average Sales by Outlet Location Type")
plt.xlabel("Outlet Location Type")
plt.ylabel("Average Sales")

plt.tight_layout()
plt.show()



# AVERAGE SALES BY ITEM TYPE

item_sales = blinkit.groupby(
    "Item Type"
)["Sales"].mean().reset_index()

item_sales = item_sales.sort_values(
    by="Sales",
    ascending=False
)

print("\nAverage Sales by Item Type:")
print(item_sales)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=item_sales,
    x="Sales",
    y="Item Type"
)

plt.title("Average Sales by Item Type")
plt.xlabel("Average Sales")
plt.ylabel("Item Type")

plt.tight_layout()
plt.show()


# ITEM VISIBILITY VS SALES

plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=blinkit,
    x="Item Visibility",
    y="Sales",
    alpha=0.5
)

plt.title("Item Visibility vs Sales")
plt.xlabel("Item Visibility")
plt.ylabel("Sales")

plt.tight_layout()
plt.show()



# STEP 6: CORRELATION ANALYSIS

# Select numerical columns
numeric_data = blinkit.select_dtypes(
    include=["int64", "float64"]
)

# Calculate correlation
correlation = numeric_data.corr()

print("\nCorrelation with Sales:")
print(correlation["Sales"].sort_values(ascending=False))

# Create heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Blinkit Numerical Features Correlation")

plt.tight_layout()
plt.show()

