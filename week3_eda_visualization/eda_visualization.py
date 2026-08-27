"""
eda_visualization.py — Week 3: Advanced Data Analysis and Visualization

Loads the cleaned dataset (data/shipments_clean.csv) and produces:
  - Summary statistics and groupby diagnostics printed to console
  - Five saved PNG charts in week3_eda_visualization/figures/:
      1. delivery_time_distribution.png
      2. correlation_heatmap.png
      3. cost_by_mode_boxplot.png
      4. otd_by_hub.png
      5. distance_vs_delivery_time.png

Run from the repo root:
    python week3_eda_visualization/eda_visualization.py
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data/shipments_clean.csv"
FIG_DIR = "week3_eda_visualization/figures"
os.makedirs(FIG_DIR, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def print_summary_stats(df: pd.DataFrame):
    print("=== Central tendency & distribution ===")
    print(df[["delivery_time_days", "distance_km", "cost"]].describe())

    print("\n=== Shipping mode share ===")
    print(df["shipping_mode"].value_counts(normalize=True).round(3))

    print("\n=== Delay rate by hub ===")
    print(df.groupby("origin_hub")["delayed_flag"].mean().sort_values(ascending=False).round(3))


def plot_delivery_time_distribution(df):
    plt.figure(figsize=(7, 5))
    sns.histplot(df["delivery_time_days"], bins=20, kde=True, color="steelblue")
    plt.title("Distribution of Delivery Times (Days)")
    plt.xlabel("Delivery Time (days)")
    plt.ylabel("Shipment Count")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/delivery_time_distribution.png", dpi=120)
    plt.close()


def plot_correlation_heatmap(df):
    plt.figure(figsize=(6, 5))
    corr = df[["delivery_time_days", "distance_km", "weight_kg", "cost"]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Matrix — Logistics Variables")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/correlation_heatmap.png", dpi=120)
    plt.close()
    print("\n=== Correlation matrix ===")
    print(corr.round(2))


def plot_cost_by_mode(df):
    plt.figure(figsize=(7, 5))
    sns.boxplot(x="shipping_mode", y="cost", data=df, hue="shipping_mode", legend=False)
    plt.title("Shipment Cost by Shipping Mode")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/cost_by_mode_boxplot.png", dpi=120)
    plt.close()


def plot_otd_by_hub(df):
    otd_by_hub = df.groupby("origin_hub")["delayed_flag"].apply(lambda x: 100 * (1 - x.mean()))
    plt.figure(figsize=(7, 5))
    otd_by_hub.sort_values().plot(kind="barh", color="teal")
    plt.title("On-Time Delivery Rate by Hub (%)")
    plt.xlabel("OTD Rate (%)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/otd_by_hub.png", dpi=120)
    plt.close()


def plot_distance_vs_delivery_time(df):
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        x="distance_km", y="delivery_time_days", hue="shipping_mode", data=df, alpha=0.4
    )
    plt.title("Distance vs. Delivery Time by Shipping Mode")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/distance_vs_delivery_time.png", dpi=120)
    plt.close()


def main():
    df = load_data(DATA_PATH)
    print_summary_stats(df)
    plot_delivery_time_distribution(df)
    plot_correlation_heatmap(df)
    plot_cost_by_mode(df)
    plot_otd_by_hub(df)
    plot_distance_vs_delivery_time(df)
    print(f"\nSaved 5 charts to {FIG_DIR}/")


if __name__ == "__main__":
    main()
