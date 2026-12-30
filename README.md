# Smart Parking Agent using Artificial Intelligence

An interactive, end-to-end **Smart Parking Management & Autonomous Driver Dispatch System** built with Python, Scikit-Learn, and Streamlit. The agent combines machine learning demand forecasting, multi-criteria slot allocation, and dynamic surge pricing in a real-time digital twin dashboard.

## Overview

Urban parking facilities suffer from uneven utilization, circling traffic, and static pricing. This project implements an intelligent software agent that:
1. **Predicts Zone Occupancy** using a `RandomForestRegressor` trained on temporal, weather, and event features.
2. **Dispatches Optimal Parking Bays** using a Multi-Criteria Decision Agent (MCDA) that balances walking distance, hourly cost, weather protection, and EV charger availability.
3. **Adjusts Tariffs Dynamically** based on predicted congestion thresholds to balance load across zones.

## Features

- **Autonomous Slot Dispatch Agent**: Evaluates all open bays in real time and assigns the highest-utility slot based on driver constraints (EV charging, covered bay, ADA accessibility) and optimization strategy (*Balanced*, *Closest to Exit*, *Lowest Cost*).
- **Live 40-Bay Facility Digital Twin**: Interactive grid view across 4 zones (*Zone A - EV Charging*, *Zone B - VIP Covered*, *Zone C - Standard North*, *Zone D - Economy South*) with arrival/departure simulation and manual bay checkout.
- **24-Hour Predictive Demand Forecaster**: Forecasts occupancy trajectories and dynamic surge multipliers across weather conditions and event days.
- **Historical Congestion Analytics**: Interactive weekly heatmaps and weather-impact visualizations built on a 60-day dataset.

## Tech Stack

- **Language**: Python 3.9+
- **Frontend & Visualization**: Streamlit, Plotly
- **Machine Learning & Data**: Scikit-Learn (`RandomForestRegressor`), Pandas, NumPy

## Project Structure

```text
smart-parking-agent-ai/
├── app.py                   # Main Streamlit web application & interactive UI
├── requirements.txt         # Open-source Python dependencies
├── README.md                # Project documentation
├── data/
│   └── parking_history.csv  # Pre-generated 60-day historical parking dataset
└── src/
    ├── __init__.py
    ├── ai_agent.py          # Random Forest forecaster, MCDA slot ranker & dynamic pricer
    └── data_generator.py    # Synthetic dataset & live facility state generator
```

## Setup & Run Instructions

1. **Extract the project folder** and navigate into it:
   ```bash
   cd smart-parking-agent-ai
   ```

2. **Create a virtual environment (optional but recommended)**:
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the application**:
   ```bash
   streamlit run app.py
   ```

5. Open the local URL displayed in your terminal (typically `http://localhost:8501`).
