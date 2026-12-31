import datetime
import math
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

# In-memory store for active UberPool shared cabs (zero-SQL overhead)
ACTIVE_POOLS = []
NEXT_CAB_ID = 101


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


def surge_multiplier_from_level(demand_level):
    if demand_level == "HIGH":
        return 1.8
    if demand_level == "MEDIUM":
        return 1.3
    return 1.0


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


# ==============================================================================
# UberPool Same-Path Ride-Sharing Helpers
# ==============================================================================

def parse_zone_coords(zone_key):
    lat_str, lon_str = zone_key.split("_")
    return float(lat_str), float(lon_str)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def point_to_segment_distance_km(plat, plon, alat, alon, blat, blon):
    """Project point P onto route segment A->B in local km coordinates.
    Returns (detour_km, progress_t) where progress_t is in [0.0, 1.0].
    """
    cos_lat = math.cos(math.radians((alat + blat) / 2.0))
    ax, ay = 0.0, 0.0
    bx, by = (blon - alon) * 111.32 * cos_lat, (blat - alat) * 110.57
    px, py = (plon - alon) * 111.32 * cos_lat, (plat - alat) * 110.57

    abx, aby = bx - ax, by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq == 0:
        return math.hypot(px - ax, py - ay), 0.0

    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    t_clamped = max(0.0, min(1.0, t))
    proj_x = ax + t_clamped * abx
    proj_y = ay + t_clamped * aby
    dist_km = math.hypot(px - proj_x, py - proj_y)
    return dist_km, t_clamped


def check_same_path_match(cab, pickup_zone, dropoff_zone, date_str, hour_int, max_detour_km=1.8):
    """Check if a passenger's pickup -> dropoff lies along an active cab's path."""
    if cab["date"] != date_str or cab["hour"] != hour_int:
        return False, None
    if len(cab["passengers"]) >= cab["max_seats"]:
        return False, None

    alat, alon = parse_zone_coords(cab["origin"])
    blat, blon = parse_zone_coords(cab["destination"])
    plat, plon = parse_zone_coords(pickup_zone)
    dlat, dlon = parse_zone_coords(dropoff_zone)

    p_dist, p_t = point_to_segment_distance_km(plat, plon, alat, alon, blat, blon)
    d_dist, d_t = point_to_segment_distance_km(dlat, dlon, alat, alon, blat, blon)

    if p_dist <= max_detour_km and d_dist <= max_detour_km and p_t < d_t:
        avg_detour = round((p_dist + d_dist) / 2.0, 2)
        return True, avg_detour
    return False, None


def rebuild_cab_route_stops(cab):
    """Order all unique pickup/dropoff stops along the cab's origin -> destination path."""
    alat, alon = parse_zone_coords(cab["origin"])
    blat, blon = parse_zone_coords(cab["destination"])

    unique_zones = {cab["origin"], cab["destination"]}
    for p in cab["passengers"]:
        unique_zones.add(p["pickup"])
        unique_zones.add(p["dropoff"])

    scored = []
    for z in unique_zones:
        zlat, zlon = parse_zone_coords(z)
        _, t = point_to_segment_distance_km(zlat, zlon, alat, alon, blat, blon)
        scored.append((t, z, zlat, zlon))

    scored.sort(key=lambda item: item[0])
    cab["route_stops"] = [
        {"zone": z, "label": ZONE_LABELS.get(z, z), "lat": zlat, "lon": zlon}
        for _, z, zlat, zlon in scored
    ]


def reset_active_pools():
    global ACTIVE_POOLS, NEXT_CAB_ID
    ACTIVE_POOLS = []
    NEXT_CAB_ID = 101


def book_shared_ride(passenger_name, pickup_zone, dropoff_zone, date_str, hour):
    global NEXT_CAB_ID

    name = (passenger_name or "").strip() or "Passenger"
    if not pickup_zone or pickup_zone not in ZONE_MAPPING:
        raise ValueError("Invalid or missing pickup zone.")
    if not dropoff_zone or dropoff_zone not in ZONE_MAPPING:
        raise ValueError("Invalid or missing drop-off zone.")
    if pickup_zone == dropoff_zone:
        raise ValueError("Pickup and drop-off zones must be different.")

    parsed_date, hour_int, _ = validate_inputs(pickup_zone, date_str, hour, 1)
    date_iso = parsed_date.isoformat()

    forecast = predict_horizon(pickup_zone, date_iso, hour_int, 1)[0]
    surge_mult = surge_multiplier_from_level(forecast["demand_level"])

    plat, plon = parse_zone_coords(pickup_zone)
    dlat, dlon = parse_zone_coords(dropoff_zone)
    trip_km = max(1.0, round(haversine_km(plat, plon, dlat, dlon), 2))
    solo_fare = round((6.0 + 2.5 * trip_km) * surge_mult, 2)

    best_cab = None
    best_detour = None
    for cab in ACTIVE_POOLS:
        is_match, detour_km = check_same_path_match(cab, pickup_zone, dropoff_zone, date_iso, hour_int)
        if is_match and (best_detour is None or detour_km < best_detour):
            best_cab = cab
            best_detour = detour_km

    if best_cab is not None:
        pooled_fare = round(solo_fare * 0.65, 2)
        savings = round(solo_fare - pooled_fare, 2)
        best_cab["passengers"].append({
            "name": name,
            "pickup": pickup_zone,
            "pickup_label": ZONE_LABELS.get(pickup_zone, pickup_zone),
            "dropoff": dropoff_zone,
            "dropoff_label": ZONE_LABELS.get(dropoff_zone, dropoff_zone),
            "solo_fare": solo_fare,
            "pooled_fare": pooled_fare,
            "savings": savings,
            "detour_km": best_detour
        })
        for p in best_cab["passengers"]:
            p["pooled_fare"] = round(p["solo_fare"] * 0.65, 2)
            p["savings"] = round(p["solo_fare"] - p["pooled_fare"], 2)

        rebuild_cab_route_stops(best_cab)
        return {
            "status": "matched",
            "message": f"Matched {name} into {best_cab['cab_id']}! Same-path detour: {best_detour} km (Saved ${savings:.2f} / 35% off {surge_mult}x fare).",
            "cab": best_cab,
            "detour_km": best_detour,
            "forecast": forecast
        }

    cab_id = f"CAB-{NEXT_CAB_ID}"
    NEXT_CAB_ID += 1
    new_cab = {
        "cab_id": cab_id,
        "origin": pickup_zone,
        "origin_label": ZONE_LABELS.get(pickup_zone, pickup_zone),
        "destination": dropoff_zone,
        "destination_label": ZONE_LABELS.get(dropoff_zone, dropoff_zone),
        "date": date_iso,
        "hour": hour_int,
        "max_seats": 3,
        "demand_level": forecast["demand_level"],
        "surge_rule": forecast["surge_rule"],
        "surge_multiplier": surge_mult,
        "passengers": [{
            "name": name,
            "pickup": pickup_zone,
            "pickup_label": ZONE_LABELS.get(pickup_zone, pickup_zone),
            "dropoff": dropoff_zone,
            "dropoff_label": ZONE_LABELS.get(dropoff_zone, dropoff_zone),
            "solo_fare": solo_fare,
            "pooled_fare": solo_fare,
            "savings": 0.0,
            "detour_km": 0.0
        }],
        "route_stops": []
    }
    rebuild_cab_route_stops(new_cab)
    ACTIVE_POOLS.append(new_cab)
    return {
        "status": "created",
        "message": f"Assigned new shared cab {cab_id} for {name} ({ZONE_LABELS.get(pickup_zone, pickup_zone)} -> {ZONE_LABELS.get(dropoff_zone, dropoff_zone)}). Waiting for same-path co-riders.",
        "cab": new_cab,
        "detour_km": 0.0,
        "forecast": forecast
    }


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


@app.route("/api/zones", methods=["GET"])
def api_zones():
    date_str = request.args.get("date", "2014-04-22")
    hour = request.args.get("hour", 18)
    zones_data = []
    for z_key in sorted(ZONE_MAPPING.keys()):
        lat, lon = parse_zone_coords(z_key)
        try:
            fc = predict_horizon(z_key, date_str, hour, 1)[0]
        except ValueError:
            fc = {"predicted_pickups": 0, "demand_level": "LOW", "surge_rule": "1.0x Standard Fare", "badge_class": "low"}
        zones_data.append({
            "zone": z_key,
            "label": ZONE_LABELS.get(z_key, z_key),
            "lat": lat,
            "lon": lon,
            "predicted_pickups": fc["predicted_pickups"],
            "demand_level": fc["demand_level"],
            "surge_rule": fc["surge_rule"],
            "badge_class": fc["badge_class"]
        })
    return jsonify({"zones": zones_data})


@app.route("/api/pools", methods=["GET"])
def api_get_pools():
    return jsonify({"pools": ACTIVE_POOLS})


@app.route("/api/pools/book", methods=["POST"])
def api_book_pool():
    payload = request.get_json(silent=True) or {}
    try:
        result = book_shared_ride(
            payload.get("passenger_name"),
            payload.get("pickup_zone"),
            payload.get("dropoff_zone"),
            payload.get("date", "2014-04-22"),
            payload.get("hour", 18)
        )
        return jsonify(result)
    except ValueError as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/api/pools/reset", methods=["POST"])
def api_reset_pools():
    reset_active_pools()
    return jsonify({"status": "reset", "pools": []})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, port=port)
