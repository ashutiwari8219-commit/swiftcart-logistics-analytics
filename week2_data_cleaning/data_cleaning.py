"""
data_cleaning.py — Week 2: Data Collection, Cleaning, and Preprocessing

Reads the raw simulated shipment dataset (data/shipments_raw.csv) and produces
a clean, analysis-ready dataset (data/shipments_clean.csv) by:
  1. Removing duplicate shipment_id rows
  2. Standardizing inconsistent shipping_mode text labels
  3. Imputing missing numeric values (group-wise median)
  4. Removing logically invalid rows (delivery before ship date)
  5. Capping outliers in distance_km and cost using the IQR method
  6. Engineering the delivery_time_days target field
  7. Adding scaled numeric columns for modelling

Run from the repo root:
    python week2_data_cleaning/data_cleaning.py
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler

RAW_PATH = "data/shipments_raw.csv"
CLEAN_PATH = "data/shipments_clean.csv"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["order_date", "ship_date", "delivery_date"])
    print(f"Loaded {len(df)} raw rows.")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset="shipment_id", keep="first")
    print(f"Removed {before - len(df)} duplicate shipment_id rows.")
    return df


def standardize_categories(df: pd.DataFrame) -> pd.DataFrame:
    df["shipping_mode"] = df["shipping_mode"].str.strip().str.lower()
    mode_map = {"std": "standard", "exp": "express", "sd": "same-day", "sameday": "same-day"}
    df["shipping_mode"] = df["shipping_mode"].replace(mode_map)
    print("Standardized shipping_mode values:", df["shipping_mode"].unique().tolist())
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["weight_kg", "cost"]:
        n_missing = df[col].isna().sum()
        df[col] = df.groupby("shipping_mode")[col].transform(lambda x: x.fillna(x.median()))
        print(f"Imputed {n_missing} missing values in '{col}' using group median.")
    return df


def remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df[df["delivery_date"] >= df["ship_date"]]
    print(f"Removed {before - len(df)} logically invalid rows (delivery before ship date).")
    return df


def cap_outliers(df: pd.DataFrame, cols) -> pd.DataFrame:
    for col in cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_capped = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower, upper)
        print(f"Capped {n_capped} outlier values in '{col}' to [{lower:.1f}, {upper:.1f}].")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df["delivery_time_days"] = (df["delivery_date"] - df["ship_date"]).dt.total_seconds() / 86400
    df["delivery_time_days"] = df["delivery_time_days"].round(2)
    scaler = StandardScaler()
    df[["distance_km_scaled", "weight_kg_scaled", "cost_scaled"]] = scaler.fit_transform(
        df[["distance_km", "weight_kg", "cost"]]
    )
    return df


def main():
    df = load_data(RAW_PATH)
    df = remove_duplicates(df)
    df = standardize_categories(df)
    df = impute_missing(df)
    df = remove_invalid_rows(df)
    df = cap_outliers(df, ["distance_km", "cost"])
    df = engineer_features(df)

    df.to_csv(CLEAN_PATH, index=False)
    print(f"\nSaved cleaned dataset with {len(df)} rows to {CLEAN_PATH}")
    print(df[["distance_km", "weight_kg", "cost", "delivery_time_days"]].describe())


if __name__ == "__main__":
    main()
