# 🎣 Fishing Forecast App

A quick Streamlit app that scores fishing conditions for the next few days using Open-Meteo (no API key needed).
It blends wind, temperature, cloud cover, and rain probability, and adds a dawn/dusk bonus.

## Features
- Geocode any location (Open-Meteo Geocoding)
- Fetch hourly weather for 1–5 days ahead
- Heuristic **Fishing Score (0–100)** per hour
- Daily summary using the best 3 hours
- Adjustable weights and thresholds in the sidebar

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL that Streamlit prints in your terminal.

## Notes
- Wind is in m/s, temperature is °C.
- Adjust weights if you fish specific species or waters.
- Next steps (optional): catch logs, tide data for coasts, and a learned model.
