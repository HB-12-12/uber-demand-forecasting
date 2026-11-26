import numpy as np
import pandas as pd

def create_sample_dataset(filename="sample_uber_data.csv", days=21):
    np.random.seed(42)

    zones = [
        (40.75, -73.98),  # Midtown Manhattan
        (40.71, -74.01),  # Financial District
        (40.64, -73.78),  # JFK Airport
        (40.72, -73.95),  # Williamsburg, Brooklyn
        (40.77, -73.96),  # Upper East Side
    ]
    bases = ["B02512", "B02598", "B02617", "B02682", "B02764"]

    records = []
    start_date = pd.Timestamp("2014-04-01 00:00:00")

    for day_offset in range(days):
        current_day = start_date + pd.Timedelta(days=day_offset)
        is_weekend = current_day.dayofweek >= 5

        for hour in range(24):
            if 7 <= hour <= 10 or 17 <= hour <= 20:
                base_demand = 28 if not is_weekend else 16
            elif 0 <= hour <= 5:
                base_demand = 6 if not is_weekend else 20
            else:
                base_demand = 14

            for lat, lon in zones:
                zone_multiplier = 1.6 if (lat == 40.75 and lon == -73.98) else 1.0
                count = max(1, int(np.random.poisson(base_demand * zone_multiplier)))

                for _ in range(count):
                    minute = np.random.randint(0, 60)
                    second = np.random.randint(0, 60)
                    ts = current_day + pd.Timedelta(hours=hour, minutes=minute, seconds=second)
                    records.append({
                        "Date/Time": ts.strftime("%m/%d/%Y %H:%M:%S"),
                        "Lat": round(lat + np.random.uniform(-0.004, 0.004), 4),
                        "Lon": round(lon + np.random.uniform(-0.004, 0.004), 4),
                        "Base": np.random.choice(bases)
                    })

    df = pd.DataFrame(records)
    df.to_csv(filename, index=False)
    print(f"Generated {len(df)} sample trips in '{filename}'.")

if __name__ == "__main__":
    create_sample_dataset()
