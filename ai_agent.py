"""
Smart Parking AI Agent Engine
-----------------------------
Combines:
1. RandomForestRegressor (scikit-learn) for hourly zone occupancy forecasting.
2. Multi-Criteria Decision Agent (MCDA) for autonomous optimal slot allocation
   based on driver preferences (EV charging, covered spot, walking distance, budget)
   and real-time occupancy pressure.
3. Dynamic Pricing Engine that adjusts hourly rates based on predicted congestion.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score


class SmartParkingAgent:
    """Autonomous AI agent for parking demand forecasting, slot recommendation, and dynamic pricing."""

    def __init__(self):
        self.model_pipeline = None
        self.metrics = {"mae": 0.0, "r2": 0.0}
        self.is_trained = False

    def train_forecaster(self, df: pd.DataFrame) -> dict:
        """Train a Random Forest occupancy forecaster on historical parking records."""
        feature_cols = ["hour", "day_of_week", "is_weekend", "is_event_day", "weather", "zone"]
        target_col = "occupancy_rate"

        X = df[feature_cols]
        y = df[target_col]

        # Chronological 80/20 split to avoid data leakage
        split_idx = int(len(df) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), ["weather", "zone"]),
                ("num", "passthrough", ["hour", "day_of_week", "is_weekend", "is_event_day"]),
            ]
        )

        self.model_pipeline = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("rf", RandomForestRegressor(n_estimators=120, max_depth=12, random_state=42, n_jobs=-1)),
            ]
        )

        self.model_pipeline.fit(X_train, y_train)
        preds = self.model_pipeline.predict(X_test)

        self.metrics = {
            "mae": round(float(mean_absolute_error(y_test, preds)) * 100, 2),
            "r2": round(float(r2_score(y_test, preds)), 3),
        }
        self.is_trained = True
        return self.metrics

    def predict_zone_occupancy(
        self, hour: int, day_of_week: int, is_event_day: bool, weather: str, zones: list
    ) -> pd.DataFrame:
        """Predict occupancy rate and dynamic surge rate for every zone under given conditions."""
        if not self.is_trained:
            raise RuntimeError("Agent model must be trained before predicting.")

        is_weekend = 1 if day_of_week >= 5 else 0
        query_rows = [
            {
                "hour": hour,
                "day_of_week": day_of_week,
                "is_weekend": is_weekend,
                "is_event_day": int(is_event_day),
                "weather": weather,
                "zone": z,
            }
            for z in zones
        ]
        query_df = pd.DataFrame(query_rows)
        predicted_rates = np.clip(self.model_pipeline.predict(query_df), 0.05, 1.0)

        results = []
        for z, rate in zip(zones, predicted_rates):
            surge_multiplier = round(1.0 + max(0.0, (rate - 0.65) * 1.4), 2)
            results.append({
                "zone": z,
                "predicted_occupancy_pct": round(float(rate) * 100, 1),
                "surge_multiplier": surge_multiplier,
                "congestion_level": (
                    "High" if rate >= 0.80 else ("Moderate" if rate >= 0.55 else "Low")
                ),
            })
        return pd.DataFrame(results)

    def recommend_best_slot(
        self,
        lot_df: pd.DataFrame,
        needs_ev: bool = False,
        prefers_covered: bool = False,
        needs_accessible: bool = False,
        priority_mode: str = "Balanced",
        weather: str = "Clear",
    ) -> tuple:
        """
        Evaluate all currently available slots using utility scoring and return
        (best_slot_series_or_None, scored_candidates_df, reasoning_text).
        """
        available = lot_df[lot_df["status"] == "Available"].copy()
        if available.empty:
            return None, pd.DataFrame(), "Facility is at 100% capacity. No open slots available."

        # Hard constraints if required
        filtered = available.copy()
        notes = []
        if needs_ev:
            ev_slots = filtered[filtered["has_ev_charger"]]
            if not ev_slots.empty:
                filtered = ev_slots
                notes.append("Filtered to EV-equipped charging bays.")
            else:
                notes.append("No EV chargers open; falling back to standard bays.")

        if needs_accessible:
            acc_slots = filtered[filtered["is_accessible"]]
            if not acc_slots.empty:
                filtered = acc_slots
                notes.append("Prioritized ADA-accessible wide bays.")

        # Weight profiles based on driver goal
        weights = {
            "Balanced": {"dist": 0.40, "price": 0.35, "comfort": 0.25},
            "Lowest Cost": {"dist": 0.20, "price": 0.65, "comfort": 0.15},
            "Closest to Exit": {"dist": 0.70, "price": 0.15, "comfort": 0.15},
        }[priority_mode]

        max_dist = max(lot_df["distance_to_exit_m"].max(), 1)
        max_rate = max(lot_df["base_rate_usd"].max(), 1)

        dist_score = 1.0 - (filtered["distance_to_exit_m"] / max_dist)
        price_score = 1.0 - (filtered["base_rate_usd"] / max_rate)

        rain_bonus = 0.35 if weather in ["Rain", "Heavy Rain"] else 0.15
        comfort_score = np.where(
            filtered["is_covered"],
            1.0 if (prefers_covered or weather in ["Rain", "Heavy Rain"]) else 0.7,
            0.3 - (rain_bonus if prefers_covered else 0.0),
        )

        # Zone load balancing bonus (prefer less crowded zones slightly)
        zone_counts = lot_df.groupby("zone")["status"].apply(lambda s: (s == "Available").mean()).to_dict()
        availability_bonus = filtered["zone"].map(zone_counts) * 0.10

        filtered["agent_score"] = np.round(
            (
                weights["dist"] * dist_score
                + weights["price"] * price_score
                + weights["comfort"] * comfort_score
                + availability_bonus
            )
            * 100,
            1,
        )

        ranked = filtered.sort_values(by=["agent_score", "distance_to_exit_m"], ascending=[False, True])
        best = ranked.iloc[0]

        reason_parts = [
            f"Selected **{best['slot_id']}** ({best['zone']}) with an AI Utility Score of **{best['agent_score']}/100**.",
            f"Walking distance to exit is **{best['distance_to_exit_m']}m** at **${best['base_rate_usd']:.2f}/hr**.",
        ]
        if best["is_covered"] and weather in ["Rain", "Heavy Rain"]:
            reason_parts.append(f"Covered bay selected to protect vehicle during **{weather}** conditions.")
        if notes:
            reason_parts.extend(notes)

        return best, ranked, " ".join(reason_parts)
