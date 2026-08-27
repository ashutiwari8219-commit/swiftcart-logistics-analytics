"""
generate_sample_data.py

Creates a simulated SwiftCart Logistics shipment dataset (shipments_raw.csv)
that intentionally contains realistic data-quality issues: missing values,
duplicate rows, outliers, inconsistent category labels, and a few logically
invalid rows. This raw file is the single input used by the Week 2, 3, and 4
scripts, so the whole pipeline is reproducible end-to-end.

Run:
    python data/generate_sample_data.py
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 12000
hubs = ["North", "South", "East", "West", "Central"]
hub_delay_bias = {"North": 0.0, "South": 0.9, "East": 0.6, "West": 0.1, "Central": 0.2}
regions = ["Metro", "Urban", "Semi-Urban", "Rural"]
modes_clean = ["standard", "express", "same-day"]
mode_variants = {
    "standard": ["standard", "Standard", "STANDARD", "std"],
    "express": ["express", "Express", "EXP"],
    "same-day": ["same-day", "Same-Day", "sd", "SAMEDAY"],
}

rows = []
start_date = pd.Timestamp("2026-04-01")

for i in range(N):
    hub = np.random.choice(hubs)
    region = np.random.choice(regions, p=[0.35, 0.30, 0.20, 0.15])
    mode_key = np.random.choice(modes_clean, p=[0.6, 0.3, 0.1])
    mode_label = np.random.choice(mode_variants[mode_key])

    distance_km = np.random.gamma(shape=4, scale=60) + (30 if region == "Rural" else 0)
    weight_kg = max(0.2, np.random.normal(8, 4))
    base_days = {"standard": 4, "express": 2, "same-day": 0.5}[mode_key]
    delay_noise = np.random.exponential(0.7) + hub_delay_bias[hub]
    delivery_time_days = max(0, round(base_days + distance_km / 250 + delay_noise, 1))

    cost = round(30 + distance_km * 4.5 + weight_kg * 12 + np.random.normal(0, 25), 2)
    promised_days = {"standard": 5, "express": 2, "same-day": 1}[mode_key]

    order_date = start_date + pd.Timedelta(days=np.random.randint(0, 90))
    ship_date = order_date + pd.Timedelta(hours=np.random.randint(2, 30))
    delivery_date = ship_date + pd.Timedelta(days=delivery_time_days)

    rows.append(
        {
            "shipment_id": f"SC{100000+i}",
            "order_date": order_date,
            "ship_date": ship_date,
            "delivery_date": delivery_date,
            "origin_hub": hub,
            "destination_region": region,
            "distance_km": round(distance_km, 1),
            "weight_kg": round(weight_kg, 2),
            "shipping_mode": mode_label,
            "cost": cost,
            "promised_days": promised_days,
        }
    )

df = pd.DataFrame(rows)

# --- Inject realistic data-quality issues -----------------------------------

# 1. Missing values in weight_kg (~4%) and cost (~2%)
miss_idx = np.random.choice(df.index, size=int(0.04 * N), replace=False)
df.loc[miss_idx, "weight_kg"] = np.nan
miss_idx2 = np.random.choice(df.index, size=int(0.02 * N), replace=False)
df.loc[miss_idx2, "cost"] = np.nan

# 2. Duplicate shipment_id rows (re-submissions)
dupe_rows = df.sample(int(0.015 * N), random_state=1)
df = pd.concat([df, dupe_rows], ignore_index=True)

# 3. Outliers: a few zero/extreme distances and cost spikes
outlier_idx = np.random.choice(df.index, size=15, replace=False)
df.loc[outlier_idx, "distance_km"] = 0
outlier_idx2 = np.random.choice(df.index, size=15, replace=False)
df.loc[outlier_idx2, "cost"] = df["cost"].max() * 8

# 4. A few logically invalid rows: delivery before ship date
bad_idx = np.random.choice(df.index, size=10, replace=False)
df.loc[bad_idx, "delivery_date"] = df.loc[bad_idx, "ship_date"] - pd.Timedelta(days=1)

df = df.sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle
df["delayed_flag"] = (
    (df["delivery_date"] - df["ship_date"]).dt.days > df["promised_days"]
).astype(int)

df.to_csv("data/shipments_raw.csv", index=False)
print(f"Wrote data/shipments_raw.csv with {len(df)} rows (issues injected).")
