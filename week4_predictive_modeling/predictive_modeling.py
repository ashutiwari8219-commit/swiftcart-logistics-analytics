"""
predictive_modeling.py — Week 4: Predictive Modeling and Optimization

1. Trains and compares three regression models (Linear Regression, Random
   Forest, Gradient Boosting) to predict delivery_time_days from shipment
   features, using the cleaned dataset from Week 2.
2. Reports RMSE / MAE / R2 for each model on a held-out test set.
3. Runs a small GridSearchCV tuning pass on the best-performing model family.
4. Solves a lightweight linear-programming fleet-allocation problem
   (scipy.optimize.linprog) that allocates extra vehicles across hubs to
   minimize residual predicted delay risk within a daily budget.

Run from the repo root:
    python week4_predictive_modeling/predictive_modeling.py
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.optimize import linprog

DATA_PATH = "data/shipments_clean.csv"


def load_features(path: str):
    df = pd.read_csv(path, parse_dates=["order_date"])
    df["order_dow"] = df["order_date"].dt.dayofweek

    num_features = ["distance_km", "weight_kg"]
    cat_features = ["shipping_mode", "origin_hub", "destination_region", "order_dow"]
    X = df[num_features + cat_features].copy()
    X["order_dow"] = X["order_dow"].astype(str)
    y = df["delivery_time_days"]
    return X, y, num_features, cat_features, df


def build_preprocessor(num_features, cat_features):
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ]
    )


def evaluate_models(X_train, X_test, y_train, y_test, preprocessor):
    models = {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=42),
        "gradient_boosting": GradientBoostingRegressor(random_state=42),
    }

    results = {}
    fitted = {}
    for name, estimator in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        results[name] = {
            "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
            "MAE": mean_absolute_error(y_test, preds),
            "R2": r2_score(y_test, preds),
        }
        fitted[name] = pipe

    results_df = pd.DataFrame(results).T.sort_values("RMSE")
    print("=== Model comparison (test set) ===")
    print(results_df.round(3))
    return results_df, fitted


def tune_best_model(X_train, y_train, preprocessor):
    pipe = Pipeline([("prep", preprocessor), ("model", RandomForestRegressor(random_state=42))])
    param_grid = {
        "model__n_estimators": [150, 300],
        "model__max_depth": [None, 10],
        "model__min_samples_leaf": [1, 3],
    }
    grid = GridSearchCV(
        pipe, param_grid, cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1
    )
    grid.fit(X_train, y_train)
    print("\n=== GridSearchCV results ===")
    print("Best params:", grid.best_params_)
    print("Best CV RMSE:", round(-grid.best_score_, 3))
    return grid.best_estimator_


def optimize_fleet_allocation(df: pd.DataFrame):
    """
    Minimize total predicted delay risk (proxy: hub delay rate) by allocating
    extra vehicles across hubs, subject to a daily fleet budget.
    Formulated as a linear program and solved with scipy.optimize.linprog.
    """
    hubs = df["origin_hub"].unique().tolist()
    delay_rate = df.groupby("origin_hub")["delayed_flag"].mean().reindex(hubs).values
    cost_per_vehicle = 2500
    daily_budget = 50000
    max_vehicles_per_hub = 15

    # Objective: minimize sum(delay_rate * 100 - 5 * extra_vehicles[h])
    #   -> linprog minimizes c @ x, so c = -5 for each hub (maximize reduction)
    c = np.full(len(hubs), -5.0)

    # Budget constraint: sum(cost_per_vehicle * extra_vehicles[h]) <= daily_budget
    A_ub = [[cost_per_vehicle] * len(hubs)]
    b_ub = [daily_budget]

    bounds = [(0, max_vehicles_per_hub) for _ in hubs]

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    print("\n=== Fleet allocation optimization (LP) ===")
    if result.success:
        for hub, vehicles, rate in zip(hubs, result.x, delay_rate):
            print(f"{hub:10s} | current delay rate: {rate*100:5.1f}% | extra vehicles allocated: {vehicles:.1f}")
        print(f"Total budget used: Rs.{result.x.sum()*cost_per_vehicle:,.0f} of Rs.{daily_budget:,}")
    else:
        print("Optimization failed:", result.message)


def main():
    X, y, num_features, cat_features, df = load_features(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor(num_features, cat_features)
    results_df, fitted = evaluate_models(X_train, X_test, y_train, y_test, preprocessor)

    best_name = results_df.index[0]
    print(f"\nBest model on test RMSE: {best_name}")

    if best_name == "random_forest":
        tune_best_model(X_train, y_train, preprocessor)

    optimize_fleet_allocation(df)


if __name__ == "__main__":
    main()
