import datetime
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from train import train_and_evaluate

app = Flask(__name__)

# Auto-train if model.joblib has not been created yet on this machine
if not os.path.exists("model.joblib") or not os.path.exists("aggregated_pickups.csv"):
    print("Model artifact not found. Training model now...")
    train_and_evaluate()

# Load trained model and historical lookup data once at startup (LLD Caching)
ARTIFACT = joblib.load("model.joblib")
MODEL = ARTIFACT["model"]
ZONE_MAPPING = ARTIFACT["zone_mapping"]
ZONE_LABELS = ARTIFACT["zone_labels"]
CONFIG = ARTIFACT["config"]
HISTORY_DF = pd.read_csv(CONFIG["processed_data_path"])

VALID_HORIZONS = {1, 2, 3}

def validate_inputs(zone, date_str, hour, horizon=1):
    if not zone or zone not in ZONE_MAPPING:
        raise ValueError("Invalid or missing zone.")
    try:
        parsed_date = datetime.date.fromisoformat(str(date_str))
    except ValueError:
        raise ValueError("Date must be in YYYY-MM-DD format.")
    try:
        hour_int = int(hour)
    except (TypeError, ValueError):
        raise ValueError("Hour must be an integer between 0 and 23.")
    if not (0 <= hour_int <= 23):
        raise ValueError("Hour must be between 0 and 23.")
    try:
        horizon_int = int(horizon)
    except (TypeError, ValueError):
        raise ValueError("Forecast horizon must be 1, 2, or 3 hours.")
    if horizon_int not in VALID_HORIZONS:
        raise ValueError("Forecast horizon must be 1, 2, or 3 hours.")
    return parsed_date, hour_int, horizon_int

def classify_demand_and_surge(predicted_pickups):
    threshold = CONFIG["surge_threshold"]
    if predicted_pickups >= threshold * 1.4:
        return "HIGH", "1.8x Surge Active", "high"
    elif predicted_pickups >= threshold:
        return "MEDIUM", "1.3x Moderate Surge", "medium"
    return "LOW", "1.0x Standard Fare", "low"

def predict_horizon(zone, date_str, hour, horizon=1):
    base_date, base_hour, horizon_int = validate_inputs(zone, date_str, hour, horizon)
    zone_id = ZONE_MAPPING[zone]

    forecasts = []
    for step in range(horizon_int):
        target_dt = datetime.datetime.combine(base_date, datetime.time(base_hour)) + datetime.timedelta(hours=step)
        t_date = target_dt.date()
        t_hour = target_dt.hour
        day_of_week = t_date.weekday()
        is_weekend = 1 if day_of_week >= 5 else 0
        is_rush_hour = 1 if t_hour in [7, 8, 9, 10, 17, 18, 19, 20] else 0

        subset = HISTORY_DF[
            (HISTORY_DF["zone"] == zone) &
            (HISTORY_DF["day_of_week"] == day_of_week) &
            (HISTORY_DF["hour"] == t_hour)
        ]
        last_week_proxy = float(subset["pickups"].mean()) if not subset.empty else float(HISTORY_DF["pickups"].mean())

        features_df = pd.DataFrame([{
            "zone_id": zone_id,
            "hour": t_hour,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "is_rush_hour": is_rush_hour,
            "last_week_pickups": last_week_proxy
        }])

        raw_pred = float(MODEL.predict(features_df)[0])
        predicted_pickups = max(0, int(round(raw_pred)))
        demand_level, surge_rule, badge_class = classify_demand_and_surge(predicted_pickups)

        forecasts.append({
            "step": f"+{step + 1} hr" if horizon_int > 1 else "Target Hour",
            "date": t_date.isoformat(),
            "hour": f"{t_hour:02d}:00",
            "predicted_pickups": predicted_pickups,
            "demand_level": demand_level,
            "surge_rule": surge_rule,
            "badge_class": badge_class
        })

    return forecasts

@app.route("/", methods=["GET", "POST"])
def index():
    forecasts = None
    error_msg = None
    form_state = {
        "zone": sorted(ZONE_MAPPING.keys())[0],
        "date": "2014-04-22",
        "hour": 18,
        "horizon": 1
    }

    if request.method == "POST":
        form_state = {
            "zone": request.form.get("zone", ""),
            "date": request.form.get("date", ""),
            "hour": request.form.get("hour", 18),
            "horizon": request.form.get("horizon", 1)
        }
        try:
            forecasts = predict_horizon(
                form_state["zone"],
                form_state["date"],
                form_state["hour"],
                form_state["horizon"]
            )
        except ValueError as e:
            error_msg = str(e)

    return render_template(
        "index.html",
        zones=ZONE_LABELS,
        metrics=ARTIFACT["metrics"],
        hourly_profile=ARTIFACT["hourly_profile"],
        forecasts=forecasts,
        form_state=form_state,
        error=error_msg
    )

@app.route("/predict", methods=["POST"])
def predict_api():
    payload = request.get_json(silent=True) or {}
    try:
        forecasts = predict_horizon(
            payload.get("zone"),
            payload.get("date"),
            payload.get("hour"),
            payload.get("horizon", 1)
        )
        return jsonify({"status": "success", "zone": payload.get("zone"), "forecasts": forecasts})
    except ValueError as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, port=port)
