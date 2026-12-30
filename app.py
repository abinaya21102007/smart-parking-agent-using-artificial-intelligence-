"""
Smart Parking AI Agent - Interactive Command Center
---------------------------------------------------
A self-contained Streamlit application demonstrating an AI-powered Smart Parking
Management & Driver Guidance Agent. Features:
- Real-time 40-slot interactive facility grid (assign, release, simulate arrivals)
- Autonomous Multi-Criteria Slot Allocation Agent tailored to driver preferences
- Random Forest Demand Forecaster & Dynamic Surge Pricing Simulator
- Historical Analytics & Peak Congestion Insights
"""

import os
import random
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.data_generator import generate_historical_data, create_initial_lot_state
from src.ai_agent import SmartParkingAgent

# Page configuration
st.set_page_config(
    page_title="SmartPark AI Agent",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = "data/parking_history.csv"


@st.cache_data
def load_or_create_history() -> pd.DataFrame:
    """Load historical CSV or generate synthetic data automatically on first run."""
    if not os.path.exists(DATA_PATH):
        return generate_historical_data(DATA_PATH)
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def get_trained_agent(df: pd.DataFrame) -> SmartParkingAgent:
    """Initialize and train the Random Forest forecasting & decision agent."""
    agent = SmartParkingAgent()
    agent.train_forecaster(df)
    return agent


def init_session_state():
    """Initialize live parking lot state in Streamlit session memory."""
    if "lot_df" not in st.session_state:
        st.session_state.lot_df = create_initial_lot_state()
    if "agent_logs" not in st.session_state:
        st.session_state.agent_logs = [
            "System initialized: 40 parking bays online across Zones A–D.",
            "Random Forest demand forecaster trained and active.",
        ]
    if "last_recommended_slot" not in st.session_state:
        st.session_state.last_recommended_slot = None


def log_event(message: str):
    st.session_state.agent_logs.insert(0, message)
    st.session_state.agent_logs = st.session_state.agent_logs[:12]


# --- Bootstrap Data & AI Agent ---
history_df = load_or_create_history()
agent = get_trained_agent(history_df)
init_session_state()
lot_df = st.session_state.lot_df

# --- Sidebar Controls ---
with st.sidebar:
    st.title("🅿️ SmartPark AI Agent")
    st.caption("Autonomous Slot Allocation & Predictive Demand Engine")

    st.subheader("1. Environmental Context")
    weather = st.selectbox("Current Weather", ["Clear", "Cloudy", "Rain", "Heavy Rain"], index=0)
    sim_hour = st.slider("Simulation Hour (24h)", 0, 23, 14)
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    sim_day = st.selectbox("Day of Week", list(range(7)), format_func=lambda x: day_names[x], index=2)
    is_event = st.checkbox("Nearby Stadium / Concert Event", value=False)

    st.divider()
    st.subheader("2. Live Lot Simulation")
    col_sim1, col_sim2 = st.columns(2)
    if col_sim1.button("🚗 +3 Arrivals", use_container_width=True):
        open_idx = lot_df[lot_df["status"] == "Available"].index.tolist()
        if open_idx:
            chosen = random.sample(open_idx, min(3, len(open_idx)))
            for idx in chosen:
                plate = f"EV-{random.randint(100,999)}" if lot_df.loc[idx, "has_ev_charger"] else f"CAR-{random.randint(100,999)}"
                lot_df.loc[idx, ["status", "vehicle_plate", "parked_minutes"]] = ["Occupied", plate, 1]
            log_event(f"Simulated {len(chosen)} incoming vehicle arrival(s).")
            st.rerun()

    if col_sim2.button("🏁 -3 Departures", use_container_width=True):
        occ_idx = lot_df[lot_df["status"] == "Occupied"].index.tolist()
        if occ_idx:
            chosen = random.sample(occ_idx, min(3, len(occ_idx)))
            for idx in chosen:
                lot_df.loc[idx, ["status", "vehicle_plate", "parked_minutes"]] = ["Available", "", 0]
            log_event(f"Released {len(chosen)} departed vehicle slot(s).")
            st.rerun()

    if st.button("🔄 Reset Facility State", use_container_width=True):
        st.session_state.lot_df = create_initial_lot_state(seed=random.randint(1, 999))
        st.session_state.last_recommended_slot = None
        log_event("Facility state reset with fresh sensor telemetry.")
        st.rerun()

    st.divider()
    st.metric("Forecast Model Accuracy (R²)", f"{agent.metrics['r2']:.3f}", f"MAE: ±{agent.metrics['mae']}%")

# --- Top KPI Header ---
total_slots = len(lot_df)
available_count = int((lot_df["status"] == "Available").sum())
occupied_count = total_slots - available_count
occupancy_pct = round((occupied_count / total_slots) * 100, 1)
ev_open = int(((lot_df["status"] == "Available") & (lot_df["has_ev_charger"])).sum())

zones_list = lot_df["zone"].unique().tolist()
forecast_df = agent.predict_zone_occupancy(sim_hour, sim_day, is_event, weather, zones_list)
avg_surge = round(forecast_df["surge_multiplier"].mean(), 2)

st.title("Smart Parking AI Agent — Live Operations & Forecast")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Available Bays", f"{available_count} / {total_slots}", f"{100 - occupancy_pct:.1f}% Free")
kpi2.metric("Current Occupancy", f"{occupancy_pct}%", f"{occupied_count} Occupied", delta_color="inverse")
kpi3.metric("Open EV Chargers", f"{ev_open} / 8", "Zone A")
kpi4.metric("AI Dynamic Surge Index", f"{avg_surge}x", f"Weather: {weather}")

# --- Main Tabs ---
tab_agent, tab_forecast, tab_analytics = st.tabs([
    "🤖 AI Slot Dispatcher & Live Map",
    "📈 Predictive Demand & Pricing",
    "📊 Historical Lot Analytics",
])

# ==================== TAB 1: AI AGENT & LIVE MAP ====================
with tab_agent:
    left_col, right_col = st.columns([1.15, 1.85], gap="large")

    with left_col:
        st.subheader("Autonomous Driver Dispatch Agent")
        st.write("Configure incoming vehicle requirements and let the AI agent assign the optimal bay:")

        plate_input = st.text_input("Vehicle License Plate", value="TN-09-AI-2026")
        priority_mode = st.radio(
            "Optimization Strategy",
            ["Balanced", "Closest to Exit", "Lowest Cost"],
            horizontal=True,
        )
        c1, c2, c3 = st.columns(3)
        needs_ev = c1.checkbox("⚡ EV Charger")
        prefers_covered = c2.checkbox("☂️ Covered")
        needs_accessible = c3.checkbox("♿ Accessible")

        if st.button("✨ Find & Reserve Optimal Slot", type="primary", use_container_width=True):
            best_slot, ranked_df, reasoning = agent.recommend_best_slot(
                lot_df=lot_df,
                needs_ev=needs_ev,
                prefers_covered=prefers_covered,
                needs_accessible=needs_accessible,
                priority_mode=priority_mode,
                weather=weather,
            )
            if best_slot is not None:
                slot_id = best_slot["slot_id"]
                idx = lot_df[lot_df["slot_id"] == slot_id].index[0]
                lot_df.loc[idx, ["status", "vehicle_plate", "parked_minutes"]] = ["Occupied", plate_input.strip() or "GUEST", 1]
                st.session_state.last_recommended_slot = slot_id
                log_event(f"Agent assigned {slot_id} to {plate_input} (Score: {best_slot['agent_score']}/100).")
                st.success(reasoning)
                with st.expander("View Top 5 Candidate Slots Evaluated by Agent"):
                    st.dataframe(
                        ranked_df[["slot_id", "zone", "distance_to_exit_m", "base_rate_usd", "agent_score"]].head(5),
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.error(reasoning)

        st.divider()
        st.subheader("Manual Bay Override (Check-Out)")
        occupied_slots = lot_df[lot_df["status"] == "Occupied"]["slot_id"].tolist()
        if occupied_slots:
            release_col1, release_col2 = st.columns([2, 1])
            slot_to_free = release_col1.selectbox("Select Occupied Bay", occupied_slots, label_visibility="collapsed")
            if release_col2.button("Release Bay", use_container_width=True):
                idx = lot_df[lot_df["slot_id"] == slot_to_free].index[0]
                lot_df.loc[idx, ["status", "vehicle_plate", "parked_minutes"]] = ["Available", "", 0]
                log_event(f"Manual checkout: Bay {slot_to_free} is now available.")
                st.rerun()

        st.subheader("Agent Decision Log")
        for entry in st.session_state.agent_logs[:5]:
            st.caption(f"• {entry}")

    with right_col:
        st.subheader("Live Digital Twin — Facility Bay Map")
        st.caption("🟢 Available   |   🔴 Occupied   |   ⭐ Last AI-Assigned Bay")

        for zone_name, group in lot_df.groupby("zone", sort=False):
            open_in_zone = int((group["status"] == "Available").sum())
            st.markdown(f"**{zone_name}** — `{open_in_zone}/{len(group)} open` | Base: `${group['base_rate_usd'].iloc[0]:.2f}/hr`")
            cols = st.columns(6)
            for idx_i, (_, row) in enumerate(group.iterrows()):
                col = cols[idx_i % 6]
                is_recent = row["slot_id"] == st.session_state.last_recommended_slot
                icon = "⭐" if is_recent else ("🟢" if row["status"] == "Available" else "🔴")
                badges = ""
                if row["has_ev_charger"]:
                    badges += "⚡"
                if row["is_covered"]:
                    badges += "☂️"
                if row["is_accessible"]:
                    badges += "♿"

                label = f"{icon} **{row['slot_id']}** {badges}

{row['distance_to_exit_m']}m"
                if row["status"] == "Available":
                    col.success(label)
                else:
                    col.error(f"{icon} **{row['slot_id']}**

`{row['vehicle_plate']}`")

# ==================== TAB 2: PREDICTIVE FORECASTING ====================
with tab_forecast:
    st.subheader(f"AI Occupancy & Surge Forecast ({day_names[sim_day]} at {sim_hour:02d}:00 | {weather})")

    merged_forecast = forecast_df.merge(
        lot_df[["zone", "base_rate_usd"]].drop_duplicates(), on="zone"
    )
    merged_forecast["recommended_dynamic_rate_usd"] = (
        merged_forecast["base_rate_usd"] * merged_forecast["surge_multiplier"]
    ).round(2)

    f_col1, f_col2 = st.columns([1.3, 1])
    with f_col1:
        fig_zone = px.bar(
            merged_forecast,
            x="zone",
            y="predicted_occupancy_pct",
            color="congestion_level",
            text="predicted_occupancy_pct",
            color_discrete_map={"Low": "#2ecc71", "Moderate": "#f39c12", "High": "#e74c3c"},
            title="Predicted Zone Occupancy (%) for Selected Conditions",
            labels={"predicted_occupancy_pct": "Predicted Occupancy (%)", "zone": "Parking Zone"},
        )
        fig_zone.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_zone.update_layout(yaxis_range=[0, 115])
        st.plotly_chart(fig_zone, use_container_width=True)

    with f_col2:
        st.markdown("#### Dynamic Tariff Recommendations")
        st.dataframe(
            merged_forecast[[
                "zone",
                "predicted_occupancy_pct",
                "congestion_level",
                "base_rate_usd",
                "recommended_dynamic_rate_usd",
            ]],
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            "💡 **Agent Pricing Policy:** When predicted occupancy exceeds **65%**, the agent "
            "automatically scales hourly tariffs to incentivize turnover and shift price-sensitive "
            "drivers toward Economy South (Zone D)."
        )

    # 24-Hour Curve for Selected Day & Weather
    st.subheader(f"24-Hour Demand Curve Forecast ({day_names[sim_day]} — {weather})")
    hourly_rows = []
    for h in range(24):
        hdf = agent.predict_zone_occupancy(h, sim_day, is_event, weather, zones_list)
        hdf["hour"] = h
        hourly_rows.append(hdf)
    curve_df = pd.concat(hourly_rows, ignore_index=True)

    fig_curve = px.line(
        curve_df,
        x="hour",
        y="predicted_occupancy_pct",
        color="zone",
        markers=True,
        title="Hourly Occupancy Trajectory Across Zones",
        labels={"hour": "Hour of Day (0-23)", "predicted_occupancy_pct": "Predicted Occupancy (%)"},
    )
    fig_curve.add_vline(x=sim_hour, line_dash="dash", line_color="gray", annotation_text="Selected Hour")
    st.plotly_chart(fig_curve, use_container_width=True)

# ==================== TAB 3: HISTORICAL ANALYTICS ====================
with tab_analytics:
    st.subheader("60-Day Historical Facility Performance")
    a_col1, a_col2 = st.columns(2)

    with a_col1:
        pivot_heat = (
            history_df.groupby(["day_of_week", "hour"])["occupancy_rate"]
            .mean()
            .unstack()
            * 100
        )
        pivot_heat.index = [day_names[i] for i in pivot_heat.index]
        fig_heat = px.imshow(
            pivot_heat,
            labels=dict(x="Hour of Day", y="Day of Week", color="Avg Occupancy %"),
            color_continuous_scale="YlOrRd",
            title="Weekly Congestion Heatmap (Avg Occupancy %)",
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    with a_col2:
        weather_impact = (
            history_df.groupby(["weather", "zone"])["occupancy_rate"]
            .mean()
            .reset_index()
        )
        weather_impact["occupancy_rate"] = (weather_impact["occupancy_rate"] * 100).round(1)
        fig_weather = px.bar(
            weather_impact,
            x="weather",
            y="occupancy_rate",
            color="zone",
            barmode="group",
            title="Weather Impact on Zone Utilization",
            labels={"occupancy_rate": "Avg Occupancy (%)", "weather": "Weather Condition"},
        )
        st.plotly_chart(fig_weather, use_container_width=True)
