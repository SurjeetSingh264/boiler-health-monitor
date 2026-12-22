# Boiler Health Monitor (Streamlit)

Interactive anomaly detection and 5-minute trip prediction portal for boiler sensor data.

## Features
- **Live Monitor**: ALL GOOD / WATCH OUT / ISSUE DETECTED banner, rolling 60-point charts (`1H`, `6H`, `1D`, `ALL`), live playback controls, and compact `From → To` date/time picker.
- **Live Issue Monitor (Sidebar)**: Pinned at the top showing which parameters are drifting abnormally, with controls tucked in **Settings** at the bottom.
- **Upload Your Own Data**: Upload a `.csv` or `.xlsx` file inside **Settings** to run the trained model live.
- **Plant Insights**: Fuel & Efficiency, Mills & Coal Quality, Fan Maintenance drift, Soot-Blowing Impact, Oil-Support Cost, and Training & Shift Handover.
- **Model Performance**: Unseen test scorecard (Days 43–60) and top sensors.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Pick your repo, branch `main`, and main file path `app.py` → **Deploy**.

> **Note:** Built-in data is synthetic/simulated for pipeline & dashboard testing.
