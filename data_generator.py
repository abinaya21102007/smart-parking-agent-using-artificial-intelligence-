"""
Synthetic Parking Dataset & Live Lot Generator
----------------------------------------------
Generates realistic historical parking occupancy & pricing data for training ML models,
as well as a live simulated parking facility layout with 40 slots across 4 zones
(EV Charging, VIP/Covered, Standard North, Economy South).
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_historical_data(output_path: str = "data/parking_history.csv", num_days: int = 60, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic historical parking demand, occupancy, and weather data."""
    rng = np.random.default_rng(seed)
    start_time = datetime(2026, 1, 1, 0, 0)
    records = []

    zones = [
        {"zone": "Zone A - EV Charging", "capacity": 8, "base_rate": 5.0},
        {"zone": "Zone B - VIP Covered", "capacity": 10, "base_rate": 4.5},
        {"zone": "Zone C - Standard North", "capacity": 12, "base_rate": 3.0},
        {"zone": "Zone D - Economy South", "capacity": 10, "base_rate": 2.0},
    ]
    weather_options = ["Clear", "Cloudy", "Rain", "Heavy Rain"]
    weather_weights = [0.55, 0.25, 0.15, 0.05]

    for hour_offset in range(num_days * 24):
        ts = start_time + timedelta(hours=hour_offset)
        hour = ts.hour
        day_of_week = ts.weekday()  # 0=Mon, 6=Sun
        is_weekend = 1 if day_of_week >= 5 else 0
        is_event_day = 1 if (day_of_week in [4, 5] and rng.random() < 0.35) else 0
        weather = rng.choice(weather_options, p=weather_weights)

        # Diurnal demand curve (peaks around 10 AM - 3 PM on weekdays, 1 PM - 7 PM on weekends)
        if is_weekend:
            time_factor = np.exp(-0.5 * ((hour - 15) / 4.2) ** 2)
        else:
            morning_peak = np.exp(-0.5 * ((hour - 11) / 3.2) ** 2)
            evening_peak = 0.75 * np.exp(-0.5 * ((hour - 18) / 2.5) ** 2)
            time_factor = max(morning_peak, evening_peak)

        weather_boost = {"Clear": 0.0, "Cloudy": 0.04, "Rain": 0.12, "Heavy Rain": 0.18}[weather]
        event_boost = 0.22 if is_event_day else 0.0

        for z in zones:
            zone_bias = {
                "Zone A - EV Charging": 0.06,
                "Zone B - VIP Covered": 0.08 if weather in ["Rain", "Heavy Rain"] else 0.03,
                "Zone C - Standard North": 0.05,
                "Zone D - Economy South": -0.04,
            }[z["zone"]]

            raw_rate = 0.12 + 0.68 * time_factor + weather_boost + event_boost + zone_bias + rng.normal(0, 0.05)
            occupancy_rate = float(np.clip(raw_rate, 0.05, 1.0))
            occupied_slots = int(round(occupancy_rate * z["capacity"]))
            available_slots = z["capacity"] - occupied_slots

            # Dynamic surge multiplier based on demand
            surge = 1.0 + max(0.0, (occupancy_rate - 0.65) * 1.4)
            effective_rate = round(z["base_rate"] * surge, 2)

            records.append({
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "hour": hour,
                "day_of_week": day_of_week,
                "is_weekend": is_weekend,
                "is_event_day": is_event_day,
                "weather": weather,
                "zone": z["zone"],
                "capacity": z["capacity"],
                "occupied_slots": occupied_slots,
                "available_slots": available_slots,
                "occupancy_rate": round(occupancy_rate, 4),
                "base_rate_usd": z["base_rate"],
                "dynamic_rate_usd": effective_rate,
            })

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def create_initial_lot_state(seed: int = 101) -> pd.DataFrame:
    """Create a 40-slot live parking lot map with coordinates, attributes, and initial status."""
    rng = np.random.default_rng(seed)
    slots = []
    zone_configs = [
        ("A", "Zone A - EV Charging", 8, 5.0, True, True, 15),
        ("B", "Zone B - VIP Covered", 10, 4.5, False, True, 25),
        ("C", "Zone C - Standard North", 12, 3.0, False, False, 45),
        ("D", "Zone D - Economy South", 10, 2.0, False, False, 70),
    ]

    row_idx = 0
    for prefix, zone_name, count, base_rate, has_ev, is_covered, base_walk_m in zone_configs:
        for i in range(1, count + 1):
            slot_id = f"{prefix}-{i:02d}"
            occupied = bool(rng.random() < 0.58)
            slots.append({
                "slot_id": slot_id,
                "zone": zone_name,
                "row": row_idx,
                "col": i - 1,
                "has_ev_charger": has_ev,
                "is_covered": is_covered,
                "is_accessible": (i == 1),
                "distance_to_exit_m": base_walk_m + (i * 3),
                "base_rate_usd": base_rate,
                "status": "Occupied" if occupied else "Available",
                "vehicle_plate": f"AI-{rng.integers(1000, 9999)}" if occupied else "",
                "parked_minutes": int(rng.integers(10, 210)) if occupied else 0,
            })
        row_idx += 1

    return pd.DataFrame(slots)


if __name__ == "__main__":
    df_hist = generate_historical_data()
    print(f"Generated {len(df_hist)} historical records at data/parking_history.csv")
