import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

CONFIG = {
    "kaggle_data_path": "uber-raw-data-apr14.csv",
    "sample_data_path": "sample_uber_data.csv",
    "model_path": "model.joblib",
    "processed_data_path": "aggregated_pickups.csv",
    "train_split_ratio": 0.80,
    "random_seed": 42,
    "surge_threshold": int(os.environ.get("SURGE_THRESHOLD", 25))
}

ZONE_LABELS = {
    "40.75_-73.98": "Midtown Manhattan (40.75, -73.98)",
    "40.71_-74.01": "Financial District (40.71, -74.01)",
    "40.64_-73.78": "JFK Airport (40.64, -73.78)",
    "40.72_-73.95": "Williamsburg, Brooklyn (40.72, -73.95)",
    "40.77_-73.96": "Upper East Side (40.77, -73.96)"
}

def load_raw_data():
    if os.path.exists(CONFIG["kaggle_data_path"]):
        print(f"Loading Kaggle dataset: {CONFIG['kaggle_data_path']}")
        return pd.read_csv(CONFIG["kaggle_data_path"])
    elif os.path.exists(CONFIG["sample_data_path"]):
        print(f"Loading sample dataset: {CONFIG['sample_data_path']}")
        return pd.read_csv(CONFIG["sample_data_path"])
    raise FileNotFoundError("Dataset not found. Run generate_sample_data.py first.")

def preprocess_and_aggregate(df):
    df["Date/Time"] = pd.to_datetime(df["Date/Time"])
    df["zone"] = df["Lat"].round(2).astype(str) + "_" + df["Lon"].round(2).astype(str)
    df["date"] = df["Date/Time"].dt.floor("D")
    df["hour"] = df["Date/Time"].dt.hour

    agg = df.groupby(["zone", "date", "hour"]).size().reset_index(name="pickups")

    top_zones = agg.groupby("zone")["pickups"].sum().nlargest(10).index
    agg = agg[agg["zone"].isin(top_zones)].copy()

    all_zones = sorted(agg["zone"].unique())
    all_dates = pd.date_range(agg["date"].min(), agg["date"].max(), freq="D")
    all_hours = range(24)

    full_grid = pd.MultiIndex.from_product(
        [all_zones, all_dates, all_hours], names=["zone", "date", "hour"]
    ).to_frame(index=False)

    merged = pd.merge(full_grid, agg, on=["zone", "date", "hour"], how="left")
    merged["pickups"] = merged["pickups"].fillna(0).astype(int)
    merged = merged.sort_values(["zone", "date", "hour"]).reset_index(drop=True)

    merged["day_of_week"] = merged["date"].dt.dayofweek
    merged["is_weekend"] = (merged["day_of_week"] >= 5).astype(int)
    merged["is_rush_hour"] = merged["hour"].isin([7, 8, 9, 10, 17, 18, 19, 20]).astype(int)

    # Baseline: pickups in the exact same zone and hour 7 days (168 hours) ago
    merged["last_week_pickups"] = merged.groupby("zone")["pickups"].shift(168)
    merged["last_week_pickups"] = merged["last_week_pickups"].fillna(merged["pickups"].mean())

    zone_mapping = {z: idx for idx, z in enumerate(all_zones)}
    merged["zone_id"] = merged["zone"].map(zone_mapping)

    return merged, zone_mapping

def train_and_evaluate():
    raw_df = load_raw_data()
    data, zone_mapping = preprocess_and_aggregate(raw_df)
    data.to_csv(CONFIG["processed_data_path"], index=False)

    unique_dates = sorted(data["date"].unique())
    split_idx = int(len(unique_dates) * CONFIG["train_split_ratio"])
    cutoff_date = unique_dates[split_idx]

    train_df = data[data["date"] < cutoff_date]
    test_df = data[data["date"] >= cutoff_date]

    features = ["zone_id", "hour", "day_of_week", "is_weekend", "is_rush_hour", "last_week_pickups"]
    target = "pickups"

    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]

    # 1. Baseline evaluation
    baseline_preds = test_df["last_week_pickups"]
    base_mae = round(float(mean_absolute_error(y_test, baseline_preds)), 2)
    base_rmse = round(float(root_mean_squared_error(y_test, baseline_preds)), 2)

    # 2. Gradient Boosting Regressor
    model = GradientBoostingRegressor(
        n_estimators=120,
        learning_rate=0.1,
        max_depth=4,
        random_state=CONFIG["random_seed"]
    )
    model.fit(X_train, y_train)

    model_preds = np.maximum(0, model.predict(X_test))
    model_mae = round(float(mean_absolute_error(y_test, model_preds)), 2)
    model_rmse = round(float(root_mean_squared_error(y_test, model_preds)), 2)

    rush_mask = test_df["is_rush_hour"] == 1
    rush_mae = round(float(mean_absolute_error(y_test[rush_mask], model_preds[rush_mask])), 2)

    hourly_profile = data.groupby("hour")["pickups"].mean().round(1).to_dict()

    print("\n--- MODEL EVALUATION RESULTS ---")
    print(f"Baseline (Last Week) -> MAE: {base_mae} | RMSE: {base_rmse}")
    print(f"Gradient Boosting    -> MAE: {model_mae} | RMSE: {model_rmse}")
    print(f"Rush Hour MAE        -> {rush_mae}")

    artifact = {
        "model": model,
        "zone_mapping": zone_mapping,
        "zone_labels": {z: ZONE_LABELS.get(z, f"NYC Zone ({z})") for z in zone_mapping},
        "features": features,
        "config": CONFIG,
        "hourly_profile": hourly_profile,
        "metrics": {
            "baseline_mae": base_mae,
            "baseline_rmse": base_rmse,
            "model_mae": model_mae,
            "model_rmse": model_rmse,
            "rush_mae": rush_mae
        }
    }
    joblib.dump(artifact, CONFIG["model_path"])
    print(f"\nSaved trained model to '{CONFIG['model_path']}'.")

if __name__ == "__main__":
    train_and_evaluate()
