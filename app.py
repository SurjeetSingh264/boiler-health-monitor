"""Simple Boiler Health Monitor.

Shows incoming data in plain English:
  1. Is everything ALL GOOD, WATCH OUT, or ISSUE DETECTED?
  2. If there is an issue, WHICH parameter is causing it?
  3. Lets you upload your own CSV or Excel file to check it right away.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from features import build_features

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
MILLS = ["A", "B", "C", "D", "E", "F"]
SPLIT_DATE = pd.Timestamp("2026-02-12 00:00:00")

st.set_page_config(
    page_title="Boiler Health Monitor",
    page_icon="🟢",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.2rem !important;
        padding-bottom: 1.5rem !important;
    }
    h1 {
        margin-top: 0 !important;
        padding-top: 0 !important;
        margin-bottom: 0.4rem !important;
    }
    /* Pin Settings expander to the very bottom of the left sidebar */
    [data-testid="stSidebarUserContent"] {
        display: flex !important;
        flex-direction: column !important;
        min-height: calc(100vh - 5rem) !important;
        padding-bottom: 1.25rem !important;
    }
    [data-testid="stSidebarUserContent"] > div {
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
    }
    [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
    }
    [data-testid="stSidebarUserContent"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stExpander"]) {
        margin-top: auto !important;
        padding-top: 0.75rem !important;
    }
    .big-card {
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1rem;
    }
    .card-good    { background: rgba(16, 185, 129, 0.14); border: 2px solid #10b981; }
    .card-warn    { background: rgba(245, 158, 11, 0.18); border: 2px solid #f59e0b; }
    .card-bad     { background: rgba(239, 68, 68, 0.18);  border: 2px solid #ef4444; }
    .card-offline { background: rgba(148, 163, 184, 0.18); border: 2px solid #94a3b8; }
    .big-title { font-size: 1.85rem; font-weight: 800; margin: 0; }
    .big-sub   { font-size: 1.05rem; margin: 0.3rem 0 0 0; opacity: 0.9; }
    .issue-pill {
        background: rgba(239, 68, 68, 0.08);
        border-left: 5px solid #ef4444;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.55rem;
    }
    .warn-pill {
        background: rgba(245, 158, 11, 0.10);
        border-left: 5px solid #f59e0b;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.55rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Plain-English names for key parameters
PARAM_INFO = [
    ("draft_mean", "Furnace Draft", "mmWC"),
    ("pa_header_pressure_mmWC", "PA Header Pressure", "mmWC"),
    ("min_active_flame_pct", "Weakest Mill Flame", "%"),
    ("o2_eco_outlet_pct", "O₂ (Air-Fuel Balance)", "%"),
    ("total_air_flow_tph", "Total Air Flow", "tph"),
    ("windbox_furnace_dp_mmWC", "Windbox–Furnace Pressure", "mmWC"),
    ("id_current_mean", "ID Fan Current", "A"),
    ("fd_current_mean", "FD Fan Current", "A"),
    ("total_coal_tph", "Total Coal Flow", "tph"),
    ("oil_flow_tph", "Oil Support Flow", "tph"),
]

# Required raw columns so uploaded files can be checked by our trained model
RAW_SENSOR_COLS = [
    "timestamp",
    "unit_load_MW",
    "pa_header_pressure_mmWC",
    "oil_flow_tph",
    "oil_guns_in_service",
    "furnace_draft_1_mmWC",
    "furnace_draft_2_mmWC",
    "furnace_draft_3_mmWC",
    "total_air_flow_tph",
    "windbox_furnace_dp_mmWC",
    "fd_fan_A_current_A",
    "fd_fan_B_current_A",
    "fd_fan_A_position_pct",
    "fd_fan_B_position_pct",
    "id_fan_A_current_A",
    "id_fan_B_current_A",
    "id_fan_A_position_pct",
    "id_fan_B_position_pct",
    "o2_eco_outlet_pct",
    "soot_blowing_on",
    "draft_control_auto",
    "combustion_control_auto",
]
for _m in MILLS:
    RAW_SENSOR_COLS += [
        f"mill_{_m}_on",
        f"mill_{_m}_coal_tph",
        f"mill_{_m}_current_A",
        f"mill_{_m}_outlet_temp_C",
        f"flame_{_m}_intensity_pct",
    ]


@st.cache_resource
def load_models():
    trip_model = joblib.load(MODELS_DIR / "trip_model.joblib")
    feature_cols = json.loads((MODELS_DIR / "feature_cols.json").read_text())
    return trip_model, feature_cols


def add_helper_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.sort_values("timestamp").reset_index(drop=True)
    out["draft_mean"] = out[
        ["furnace_draft_1_mmWC", "furnace_draft_2_mmWC", "furnace_draft_3_mmWC"]
    ].mean(axis=1)
    on_cols = [f"mill_{m}_on" for m in MILLS]
    flame_cols = [f"flame_{m}_intensity_pct" for m in MILLS]
    coal_cols = [f"mill_{m}_coal_tph" for m in MILLS]
    on_mask = out[on_cols].to_numpy(dtype=float) > 0.5
    flames = np.where(on_mask, out[flame_cols].to_numpy(dtype=float), np.nan)
    coals = np.where(on_mask, out[coal_cols].to_numpy(dtype=float), 0.0)
    out["min_active_flame_pct"] = np.where(
        np.all(np.isnan(flames), axis=1), 0.0, np.nanmin(np.where(np.all(np.isnan(flames), axis=1, keepdims=True), 0.0, flames), axis=1)
    )
    out["total_coal_tph"] = coals.sum(axis=1)
    out["fd_current_mean"] = 0.5 * (out["fd_fan_A_current_A"] + out["fd_fan_B_current_A"])
    out["id_current_mean"] = 0.5 * (out["id_fan_A_current_A"] + out["id_fan_B_current_A"])
    if "unit_online" not in out.columns:
        out["unit_online"] = 1
    return out


@st.cache_data(show_spinner="Loading sample data...")
def load_sample_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float]]]:
    scored = pd.read_csv(MODELS_DIR / "test_scored.csv")
    scored["timestamp"] = pd.to_datetime(scored["timestamp"])

    minute_df = pd.read_csv(DATA_DIR / "minute_data.csv")
    minute_df["timestamp"] = pd.to_datetime(minute_df["timestamp"])
    test_df = minute_df[minute_df["timestamp"] >= SPLIT_DATE].copy()
    test_df = test_df.merge(scored[["timestamp", "trip_prob_pct"]], on="timestamp", how="left")
    test_df["trip_prob_pct"] = test_df["trip_prob_pct"].fillna(0.0)
    test_df = add_helper_columns(test_df)

    # Normal reference stats from healthy running minutes
    norm = test_df[(test_df["unit_online"] == 1) & (test_df["event_id"] == 0)]
    stats = {}
    for col, _, _ in PARAM_INFO:
        stats[col] = (float(norm[col].mean()), max(float(norm[col].std()), 1e-6))

    event_log = pd.read_csv(DATA_DIR / "event_log.csv")
    event_log["event_time"] = pd.to_datetime(event_log["event_time"])
    test_events = event_log[event_log["event_time"] >= SPLIT_DATE].copy()
    return test_df, test_events, stats


def score_uploaded_df(df_up: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    missing = [c for c in RAW_SENSOR_COLS if c not in df_up.columns]
    if missing:
        return None, missing

    trip_model, feature_cols = load_models()
    df_clean = df_up.copy()
    df_clean["timestamp"] = pd.to_datetime(df_clean["timestamp"], errors="coerce")
    df_clean = df_clean.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if "unit_online" not in df_clean.columns:
        df_clean["unit_online"] = 1

    meta, X, _ = build_features(df_clean, online_only=True)
    # Align columns exactly to trained model
    for c in feature_cols:
        if c not in X.columns:
            X[c] = 0.0
    X_aligned = X[feature_cols]
    probs = trip_model.predict_proba(X_aligned)[:, 1] * 100.0

    score_df = pd.DataFrame({"timestamp": meta["timestamp"], "trip_prob_pct": np.round(probs, 2)})
    merged = df_clean.merge(score_df, on="timestamp", how="left")
    merged["trip_prob_pct"] = merged["trip_prob_pct"].fillna(0.0)
    merged = add_helper_columns(merged)
    return merged, []


def find_problem_parameters(
    df_hist: pd.DataFrame,
    row: pd.Series,
    normal_stats: dict[str, tuple[float, float]],
    top_n: int = 3,
) -> list[dict]:
    """Return the top parameters behaving unusually right now, ranked by severity."""
    findings = []
    for col, label, unit in PARAM_INFO:
        if col not in normal_stats or col not in row:
            continue
        mu, sigma = normal_stats[col]
        val = float(row[col])
        z = (val - mu) / sigma

        # Check recent swing (volatility over last 5 readings)
        recent = df_hist[col].tail(5).to_numpy(dtype=float)
        swing = float(np.std(recent)) if len(recent) >= 3 else 0.0
        swing_z = swing / sigma

        severity = max(abs(z), swing_z * 1.1)
        if abs(z) >= 2.0 or swing_z >= 2.0:
            if swing_z > abs(z) and swing_z >= 2.0:
                tag = "Swinging Fast"
            elif z > 0:
                tag = "Too High"
            else:
                tag = "Too Low"
            findings.append(
                {
                    "col": col,
                    "label": label,
                    "unit": unit,
                    "value": val,
                    "normal": mu,
                    "tag": tag,
                    "severity": severity,
                }
            )
    findings.sort(key=lambda x: x["severity"], reverse=True)
    return findings[:top_n]


# ---------------------------------------------------------------------------
# Load built-in data & reference normal ranges
# ---------------------------------------------------------------------------
sample_df, sample_events, normal_stats = load_sample_data()

# ---------------------------------------------------------------------------
# Sidebar: Live Issues PINNED AT TOP, Settings pinned at BOTTOM via CSS
# ---------------------------------------------------------------------------
issue_sidebar_slot = st.sidebar.container()

uploaded_active = False
view_df = pd.DataFrame()
source_key = "sample"

with st.sidebar.expander("⚙️ Settings", expanded=False):
    data_source = st.radio(
        "Data source",
        ["Built-in sample data", "Upload my data (CSV / Excel)"],
    )

    if data_source == "Upload my data (CSV / Excel)":
        st.caption("Drop a CSV or Excel file with your minute-level sensor columns.")
        up_file = st.file_uploader("Upload file", type=["csv", "xlsx", "xls"])
        if up_file is not None:
            try:
                if up_file.name.lower().endswith(".csv"):
                    df_raw = pd.read_csv(up_file)
                else:
                    df_raw = pd.read_excel(up_file)
                scored_up, missing_cols = score_uploaded_df(df_raw)
                if missing_cols:
                    st.error(
                        f"Your file is missing **{len(missing_cols)}** expected column(s), "
                        f"so we can't run the boiler model on it yet. First few missing: "
                        f"`{', '.join(missing_cols[:8])}`"
                    )
                else:
                    view_df = scored_up
                    uploaded_active = True
                    source_key = f"up_{up_file.name}_{len(view_df)}"
                    st.success(f"Loaded **{len(view_df):,}** rows from {up_file.name}")
            except Exception as exc:
                st.error(f"Could not read file: {exc}")
        else:
            st.info("Upload a **CSV** or **Excel (.xlsx)** file inside **⚙️ Settings**, or switch back to **Built-in sample data**.")
            st.stop()
    else:
        view_mode = st.radio(
            "What do you want to watch?",
            ["All Data (All Days)", "Pick a Day", "Issue Examples"],
            index=0,
        )
        if view_mode == "All Data (All Days)":
            view_df = sample_df.copy()
            source_key = "sample_all_days"
            st.caption(
                f"Showing all **{len(view_df):,}** minutes "
                f"({view_df['timestamp'].min().strftime('%b %d')} – {view_df['timestamp'].max().strftime('%b %d')})"
            )
        elif view_mode == "Pick a Day":
            all_days = sorted(sample_df["timestamp"].dt.date.unique())
            picked_day = st.selectbox(
                "Choose a day",
                options=all_days,
                index=0,
                format_func=lambda d: d.strftime("%b %d, %Y (%a)"),
            )
            hr_start, hr_end = st.slider("Time of day (hours)", 0, 23, (0, 23), format="%02d:00")
            day_df = sample_df[sample_df["timestamp"].dt.date == picked_day]
            view_df = day_df[(day_df["timestamp"].dt.hour >= hr_start) & (day_df["timestamp"].dt.hour <= hr_end)].copy()
            source_key = f"sample_day_{picked_day}_{hr_start}_{hr_end}"
        else:
            issue_opts = {}
            for _, r in sample_events.iterrows():
                eid = int(r["event_id"])
                tag = "TRIP" if r["event_type"] == "Trip" else "Recovered"
                issue_opts[eid] = f"{tag}: {r['simulated_cause']} ({r['event_time'].strftime('%b %d %H:%M')})"
            picked_eid = st.selectbox(
                "Choose an issue",
                options=list(issue_opts.keys()),
                index=min(5, len(issue_opts) - 1),
                format_func=lambda x: issue_opts[x],
            )
            ev_time = sample_events[sample_events["event_id"] == picked_eid].iloc[0]["event_time"]
            w_start = ev_time - pd.Timedelta(minutes=30)
            w_end = ev_time + pd.Timedelta(minutes=10)
            view_df = sample_df[(sample_df["timestamp"] >= w_start) & (sample_df["timestamp"] <= w_end)].copy()
            source_key = f"sample_event_{picked_eid}"

    # One simple sensitivity slider instead of jargon thresholds
    sensitivity = st.select_slider(
        "Alert sensitivity",
        options=["Strict", "Balanced", "Sensitive"],
        value="Balanced",
        help="Sensitive warns earlier. Strict only warns on strong issues.",
    )
    play_speed = st.select_slider(
        "Play speed",
        options=["Fast (0.5s)", "Normal (1.2s)", "Slow (2.5s)"],
        value="Normal (1.2s)",
    )
play_delay = {"Fast (0.5s)": 0.5, "Normal (1.2s)": 1.2, "Slow (2.5s)": 2.5}[play_speed]
warn_thr, crit_thr = {
    "Strict": (45.0, 65.0),
    "Balanced": (30.0, 50.0),
    "Sensitive": (20.0, 40.0),
}[sensitivity]

if view_df.empty:
    st.warning("No data found to display.")
    st.stop()

view_df = view_df.reset_index(drop=True)
max_idx = len(view_df) - 1

# Keep playback cursor synced to selected source
if st.session_state.get("source_key") != source_key:
    st.session_state["source_key"] = source_key
    # Default near the most interesting moment for issue examples, or end for full view
    if not uploaded_active and "sample_event_" in source_key:
        st.session_state["cursor"] = min(max_idx, max(0, max_idx - 12))
    elif source_key == "sample_all_days":
        st.session_state["cursor"] = max_idx
    else:
        st.session_state["cursor"] = min(max_idx, 60)
    st.session_state["playing"] = False

if st.session_state["cursor"] > max_idx:
    st.session_state["cursor"] = max_idx

# ---------------------------------------------------------------------------
# Header + 2 Simple Tabs
# ---------------------------------------------------------------------------
st.title("Boiler Health Monitor")

# Keep full range state for compact From -> To popover
_full_min = view_df["timestamp"].min()
_full_max = view_df["timestamp"].max()
_range_key = f"range_{source_key}"
if st.session_state.get("range_key") != _range_key:
    st.session_state["range_key"] = _range_key
    st.session_state["from_date"] = _full_min.date()
    st.session_state["from_time"] = _full_min.time().replace(second=0, microsecond=0)
    st.session_state["to_date"] = _full_max.date()
    st.session_state["to_time"] = _full_max.time().replace(second=0, microsecond=0)

# Same horizontal row: Tabs on the LEFT, compact From -> To selector right-aligned on the RIGHT
nav_col, range_col = st.columns([3.7, 1.4], vertical_alignment="center")
with nav_col:
    active_page = st.radio(
        "Page",
        ["🟢 Live Monitor", "🛠️ Plant Insights", "📊 Model Performance"],
        horizontal=True,
        label_visibility="collapsed",
        key="active_page_nav",
    )
with range_col:
    if st.session_state["from_date"] == st.session_state["to_date"]:
        _lbl = f"📅 {st.session_state['from_date'].strftime('%b %d')} · {st.session_state['from_time'].strftime('%H:%M')}–{st.session_state['to_time'].strftime('%H:%M')}"
    else:
        _lbl = f"📅 {st.session_state['from_date'].strftime('%b %d')} → {st.session_state['to_date'].strftime('%b %d')}"
    with st.popover(_lbl, use_container_width=True):
        pf1, pf2 = st.columns(2)
        with pf1:
            f_date = st.date_input("From date", min_value=_full_min.date(), max_value=_full_max.date(), key="from_date")
        with pf2:
            f_time = st.time_input("From time", step=60, key="from_time")
        pt1, pt2 = st.columns(2)
        with pt1:
            t_date = st.date_input("To date", min_value=_full_min.date(), max_value=_full_max.date(), key="to_date")
        with pt2:
            t_time = st.time_input("To time", step=60, key="to_time")
        if st.button("Reset to Full Range", use_container_width=True):
            st.session_state["from_date"] = _full_min.date()
            st.session_state["from_time"] = _full_min.time().replace(second=0, microsecond=0)
            st.session_state["to_date"] = _full_max.date()
            st.session_state["to_time"] = _full_max.time().replace(second=0, microsecond=0)
            st.rerun()

st.markdown("<hr style='margin:0.35rem 0 0.85rem 0; border-color:rgba(148,163,184,0.28);'/>", unsafe_allow_html=True)

_from_dt = pd.Timestamp.combine(st.session_state["from_date"], st.session_state["from_time"])
_to_dt = pd.Timestamp.combine(st.session_state["to_date"], st.session_state["to_time"])
if _from_dt > _to_dt:
    st.warning("`From` time is after `To` time — showing the full available range instead.")
    _from_dt, _to_dt = _full_min, _full_max

view_df = view_df[(view_df["timestamp"] >= _from_dt) & (view_df["timestamp"] <= _to_dt)].reset_index(drop=True)
if view_df.empty:
    st.warning("No data in the selected From → To range. Open the 📅 picker to widen the dates or click Reset.")
    st.stop()

max_idx = len(view_df) - 1
if st.session_state["cursor"] > max_idx:
    st.session_state["cursor"] = max_idx


def _sample_60_points(df_in: pd.DataFrame, col: str, agg: str = "mean", target_pts: int = 60) -> tuple[pd.DataFrame, str]:
    """Return ~60 evenly distributed points across df_in (e.g., 6H -> every 6 min)."""
    n = len(df_in)
    if n == 0:
        return df_in[["timestamp", col]], "—"
    if n <= target_pts:
        return df_in[["timestamp", col]].copy(), "every 1 min"
    span_min = max(1.0, (df_in["timestamp"].iloc[-1] - df_in["timestamp"].iloc[0]).total_seconds() / 60.0)
    step_min = span_min / target_pts
    # Partition rows into exactly target_pts evenly spaced index buckets
    bucket = np.floor(np.linspace(0, target_pts - 1e-9, n)).astype(int)
    tmp = df_in[["timestamp", col]].copy()
    tmp["_b"] = bucket
    if agg == "max":
        res = tmp.groupby("_b", as_index=False).agg(timestamp=("timestamp", "last"), **{col: (col, "max")})
        label = f"every ~{step_min:.0f} min (peak)" if step_min >= 1.5 else "every 1 min"
    else:
        res = tmp.groupby("_b", as_index=False).agg(timestamp=("timestamp", "last"), **{col: (col, "mean")})
        label = f"every ~{step_min:.0f} min (avg)" if step_min >= 1.5 else "every 1 min"
    return res[["timestamp", col]], label


# Default chart window (controlled by compact pills right above the charts, like Google Finance)
chart_window = st.session_state.get("chart_range_pill", "1H")
window_minutes = {"1H": 60, "6H": 360, "1D": 1440, "ALL": None}.get(chart_window, 60)

# Always compute shared cursor/hist/online context for all pages
cursor = int(st.session_state["cursor"])
cur = view_df.iloc[cursor]
all_so_far = view_df.iloc[: cursor + 1]
if window_minutes is None:
    hist = all_so_far
else:
    hist = view_df.iloc[max(0, cursor - (window_minutes - 1)) : cursor + 1]
risk = float(cur["trip_prob_pct"])
online = int(cur["unit_online"]) == 1
problems = find_problem_parameters(hist, cur, normal_stats, top_n=4) if online else []

# Always populate Live Issue Monitor at the PINNED TOP of the sidebar across every page
with issue_sidebar_slot:
    st.subheader("Live Issue Monitor")
    if not online:
        st.caption("⏸️ Unit is offline right now.")
    elif not problems and risk < warn_thr:
        st.success("✅ All parameters normal.")
    elif not problems:
        st.warning("Slight multi-sensor drift. Watch draft, flame & PA pressure.")
    else:
        pill_class = "issue-pill" if risk >= crit_thr else "warn-pill"
        for p in problems:
            st.markdown(
                f"""
                <div class="{pill_class}" style="font-size:0.86rem; padding:0.55rem 0.75rem;">
                    <strong>{p['label']}</strong> · {p['tag']}<br>
                    Now: <strong>{p['value']:.1f} {p['unit']}</strong> (norm ~{p['normal']:.1f})
                </div>
                """,
                unsafe_allow_html=True,
            )

if active_page == "🟢 Live Monitor":
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([0.9, 1.0, 1.2, 3.0, 1.6])
    with ctrl1:
        if st.button("▶ Play" if not st.session_state["playing"] else "⏸ Pause", use_container_width=True):
            st.session_state["playing"] = not st.session_state["playing"]
            st.rerun()
    with ctrl2:
        if st.button("↺ Restart", use_container_width=True):
            st.session_state["cursor"] = 0
            st.session_state["playing"] = False
            st.rerun()
    with ctrl3:
        if st.button("⏭ Next Issue", use_container_width=True):
            future_issues = view_df.index[
                (view_df.index > st.session_state["cursor"])
                & (view_df["unit_online"] == 1)
                & (view_df["trip_prob_pct"] >= warn_thr)
            ]
            if len(future_issues):
                st.session_state["cursor"] = int(future_issues[0])
                st.session_state["playing"] = False
                st.rerun()
    with ctrl4:
        # Use datetime slider on Python native datetimes so real date/time shows on hover & endpoints
        ts_list = view_df["timestamp"].dt.to_pydatetime()
        cur_dt = ts_list.iloc[int(st.session_state["cursor"])]
        picked_dt = st.slider(
            "Incoming data timeline",
            min_value=ts_list.iloc[0],
            max_value=ts_list.iloc[-1],
            value=cur_dt,
            format="MMM DD, HH:mm",
            label_visibility="collapsed",
        )
        # Snap picked datetime to the nearest row index
        target_ts = pd.Timestamp(picked_dt)
        cursor = int((view_df["timestamp"] - target_ts).abs().idxmin())
        st.session_state["cursor"] = cursor
    with ctrl5:
        st.markdown(f"**{view_df['timestamp'].iloc[cursor].strftime('%b %d, %Y · %H:%M')}**")

    cur = view_df.iloc[cursor]
    all_so_far = view_df.iloc[: cursor + 1]
    # Keep selected rolling time window so charts stay clean and easy to read
    if window_minutes is None:
        hist = all_so_far
    else:
        hist = view_df.iloc[max(0, cursor - (window_minutes - 1)) : cursor + 1]
    risk = float(cur["trip_prob_pct"])
    online = int(cur["unit_online"]) == 1

    # 1. BIG ANSWER: IS ALL GOOD OR IS THERE AN ISSUE?
    if not online:
        st.markdown(
            f"""
            <div class="big-card card-offline">
                <p class="big-title">⏸️ UNIT OFFLINE</p>
                <p class="big-sub">Time: {cur['timestamp'].strftime('%b %d, %H:%M')} · The boiler is currently stopped or offline.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif risk >= crit_thr:
        st.markdown(
            f"""
            <div class="big-card card-bad">
                <p class="big-title">🚨 ISSUE DETECTED</p>
                <p class="big-sub">Time: {cur['timestamp'].strftime('%b %d, %H:%M')} · High risk of a trip in the next few minutes ({risk:.0f}%). Check the parameters below.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif risk >= warn_thr:
        st.markdown(
            f"""
            <div class="big-card card-warn">
                <p class="big-title">⚠️ WATCH OUT</p>
                <p class="big-sub">Time: {cur['timestamp'].strftime('%b %d, %H:%M')} · Readings are drifting from normal ({risk:.0f}% risk). Keep an eye on the parameters below.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="big-card card-good">
                <p class="big-title">✅ ALL GOOD</p>
                <p class="big-sub">Time: {cur['timestamp'].strftime('%b %d, %H:%M')} · Everything is running normally ({risk:.0f}% risk).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    k1, k2, k3 = st.columns(3)
    k1.metric("Current Time", cur["timestamp"].strftime("%H:%M"))
    k2.metric("Unit Load", f"{cur['unit_load_MW']:.1f} MW")
    k3.metric("Trip Risk", f"{risk:.0f}%")

    # 2. CLEAN GOOGLE-FINANCE-STYLE CHARTS (60 evenly distributed samples per window)
    problems = find_problem_parameters(hist, cur, normal_stats, top_n=4) if online else []

    ch_hdr_l, ch_hdr_r = st.columns([2.7, 1.8], vertical_alignment="center")
    with ch_hdr_r:
        chart_window = st.segmented_control(
            "Range",
            options=["1H", "6H", "1D", "ALL"],
            default="1H",
            label_visibility="collapsed",
            key="chart_range_pill",
        ) or "1H"
        window_minutes = {"1H": 60, "6H": 360, "1D": 1440, "ALL": None}[chart_window]

    x_end = cur["timestamp"]
    if window_minutes is None:
        win_slice = all_so_far
    else:
        x_start_cut = x_end - pd.Timedelta(minutes=window_minutes)
        win_slice = all_so_far[all_so_far["timestamp"] >= x_start_cut]
    if win_slice.empty:
        win_slice = view_df.iloc[[cursor]]
    x_start = win_slice["timestamp"].iloc[0]

    r_plot, r_res = _sample_60_points(win_slice, "trip_prob_pct", agg="max", target_pts=60)
    with ch_hdr_l:
        st.caption(
            f"**{chart_window}** ({x_start.strftime('%b %d %H:%M')} – {x_end.strftime('%b %d %H:%M')}) · "
            f"**{len(r_plot)} points** ({r_res})"
        )

    risk_color = "#ef4444" if risk >= crit_thr else "#f59e0b" if risk >= warn_thr else "#10b981"
    risk_fill = (
        "rgba(239,68,68,0.14)" if risk >= crit_thr
        else "rgba(245,158,11,0.14)" if risk >= warn_thr
        else "rgba(16,185,129,0.14)"
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(f"#### Issue Risk ({chart_window})")
        fig_r = go.Figure()
        fig_r.add_trace(
            go.Scatter(
                x=r_plot["timestamp"],
                y=r_plot["trip_prob_pct"],
                mode="lines",
                line=dict(color=risk_color, width=2.4, shape="spline", smoothing=0.35),
                fill="tozeroy",
                fillcolor=risk_fill,
                hovertemplate="%{x|%b %d %H:%M}<br>Risk: <b>%{y:.0f}%</b><extra></extra>",
                name="Risk %",
            )
        )
        fig_r.add_hline(y=warn_thr, line_dash="dot", line_color="rgba(245,158,11,0.75)", annotation_text="Watch")
        fig_r.add_hline(y=crit_thr, line_dash="dot", line_color="rgba(239,68,68,0.75)", annotation_text="Issue")
        fig_r.update_layout(
            height=330,
            margin=dict(l=12, r=12, t=12, b=12),
            yaxis_range=[0, 100],
            yaxis_title="Risk %",
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            hovermode="x unified",
            uirevision="risk_chart",
        )
        st.plotly_chart(fig_r, use_container_width=True, key="chart_risk_live")

    with c_right:
        default_col = problems[0]["col"] if problems else "draft_mean"
        param_map = {col: f"{label} ({unit})" for col, label, unit in PARAM_INFO}
        param_keys = list(param_map.keys())
        pick_col = st.selectbox(
            "Watch parameter trend",
            options=param_keys,
            index=param_keys.index(default_col),
            format_func=lambda c: param_map[c],
            label_visibility="collapsed",
        )
        mu, _ = normal_stats[pick_col]
        p_plot, _ = _sample_60_points(win_slice, pick_col, agg="mean", target_pts=60)
        fig_p = go.Figure()
        fig_p.add_trace(
            go.Scatter(
                x=p_plot["timestamp"],
                y=p_plot[pick_col],
                mode="lines",
                line=dict(color="#0ea5e9", width=2.4, shape="spline", smoothing=0.35),
                fill="tozeroy",
                fillcolor="rgba(14,165,233,0.12)",
                hovertemplate="%{x|%b %d %H:%M}<br><b>%{y:.1f}</b><extra></extra>",
                name=param_map[pick_col],
            )
        )
        fig_p.add_hline(y=mu, line_dash="dot", line_color="rgba(16,185,129,0.8)", annotation_text="Normal avg")
        fig_p.update_layout(
            height=330,
            margin=dict(l=12, r=12, t=12, b=12),
            yaxis_title=param_map[pick_col],
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            hovermode="x unified",
            uirevision="param_chart",
        )
        st.plotly_chart(fig_p, use_container_width=True, key="chart_param_live")

    # 3. RECENT ISSUES & WARNINGS LOG (model trip risk + parameter drift warnings)
    win_on = win_slice[win_slice["unit_online"] == 1].copy()
    log_rows = []
    n_issues = 0
    n_warns = 0
    if not win_on.empty:
        # Vectorized check for any parameter drifting >= 2.0 std from normal
        drift_mask = pd.Series(False, index=win_on.index)
        for col, _, _ in PARAM_INFO:
            if col in normal_stats and col in win_on.columns:
                mu, sigma = normal_stats[col]
                drift_mask |= ((win_on[col] - mu).abs() / sigma) >= 2.0
        flagged_mask = (win_on["trip_prob_pct"] >= warn_thr) | drift_mask
        flagged_df = win_on[flagged_mask]
        n_issues = int((flagged_df["trip_prob_pct"] >= crit_thr).sum())
        n_warns = int(len(flagged_df) - n_issues)

        for idx, r in flagged_df.tail(25).iloc[::-1].iterrows():
            sub_h = win_on.loc[:idx].tail(5)
            ps = find_problem_parameters(sub_h, r, normal_stats, top_n=1)
            cause_txt = f"{ps[0]['label']} ({ps[0]['tag']}: {ps[0]['value']:.1f} {ps[0]['unit']})" if ps else "Multi-sensor drift"
            if r["trip_prob_pct"] >= crit_thr:
                status_txt = "🚨 Issue"
            elif r["trip_prob_pct"] >= warn_thr:
                status_txt = "⚠️ Watch Out"
            else:
                status_txt = "🟡 Param Warning"
            log_rows.append(
                {
                    "Time": r["timestamp"].strftime("%b %d %H:%M"),
                    "Level": status_txt,
                    "Risk %": f"{r['trip_prob_pct']:.0f}%",
                    "Main Parameter": cause_txt,
                }
            )

    with st.expander(f"Recent Issues & Warnings in {chart_window} ({n_issues} issues · {n_warns} warnings)", expanded=False):
        if not log_rows:
            st.write(f"No issues or warnings detected in {chart_window}.")
        else:
            st.dataframe(pd.DataFrame(log_rows), hide_index=True, use_container_width=True)

elif active_page == "🛠️ Plant Insights":
    st.subheader(f"Plant Insights — {cur['timestamp'].strftime('%b %d, %H:%M')}")
    insight_scope = st.radio(
        "Time range for insights",
        ["Last 1 Hour", "Today (Current Day)", "All So Far"],
        index=1,
        horizontal=True,
    )
    st.caption("All 6 tools below update live with your timeline and selected time range.")

    in_fuel, in_mills, in_fans, in_soot, in_oil, in_train = st.tabs([
        "🔥 Fuel & Efficiency",
        "⚙️ Mills & Coal Quality",
        "🌀 Fan Maintenance",
        "💨 Soot-Blowing Impact",
        "🛢️ Oil-Support Cost",
        "🎓 Training & Handover",
    ])

    so_far = view_df.iloc[: cursor + 1]
    if insight_scope == "Last 1 Hour":
        scoped = so_far.iloc[max(0, len(so_far) - 60) :]
    elif insight_scope == "Today (Current Day)":
        cur_date = cur["timestamp"].date()
        scoped = so_far[so_far["timestamp"].dt.date == cur_date]
    else:
        scoped = so_far
    all_online = scoped[scoped["unit_online"] == 1].copy()

    # --- 1. FUEL & EFFICIENCY TUNING ---
    with in_fuel:
        if not online:
            st.info("Move the Live Monitor slider to a running minute for live readings.")
        else:
            total_coal_now = float(cur["total_coal_tph"])
            load_now = float(cur["unit_load_MW"])
            air_now = float(cur["total_air_flow_tph"])
            o2_now = float(cur["o2_eco_outlet_pct"])
            air_coal_ratio = air_now / total_coal_now if total_coal_now > 1.0 else 0.0
            coal_per_mw = total_coal_now / load_now if load_now > 1.0 else 0.0
            o2_state = "Normal" if 3.0 <= o2_now <= 4.5 else ("Excess Air" if o2_now > 4.5 else "Low Air")

            f1, f2, f3, f4 = st.columns(4)
            f1.metric("O₂ (Eco Outlet)", f"{o2_now:.2f}%", delta=o2_state, delta_color="normal" if o2_state == "Normal" else "inverse")
            f2.metric("Total Air Flow", f"{air_now:.0f} tph")
            f3.metric("Air-to-Coal Ratio", f"{air_coal_ratio:.2f}")
            f4.metric("Coal per MW", f"{coal_per_mw:.2f} tph/MW")

        st.markdown("#### Unit Load vs. Total Coal Flow (Last 1 Hour)")
        hist_on = hist[hist["unit_online"] == 1].copy()
        if not hist_on.empty:
            hist_on["o2_status"] = np.where(
                hist_on["o2_eco_outlet_pct"] > 4.5, "Excess Air (>4.5% O₂)",
                np.where(hist_on["o2_eco_outlet_pct"] < 3.0, "Low Air (<3.0% O₂)", "Normal (3–4.5% O₂)")
            )
            fc_l, fc_r = st.columns(2)
            with fc_l:
                fig_lc = go.Figure()
                for st_lbl, clr in [("Normal (3–4.5% O₂)", "#10b981"), ("Excess Air (>4.5% O₂)", "#f59e0b"), ("Low Air (<3.0% O₂)", "#ef4444")]:
                    sub_c = hist_on[hist_on["o2_status"] == st_lbl]
                    if not sub_c.empty:
                        fig_lc.add_trace(go.Scatter(x=sub_c["total_coal_tph"], y=sub_c["unit_load_MW"], mode="markers", marker=dict(size=7, color=clr), name=st_lbl))
                fig_lc.update_layout(height=280, margin=dict(l=15, r=15, t=15, b=15), xaxis_title="Total Coal Flow (tph)", yaxis_title="Unit Load (MW)")
                st.plotly_chart(fig_lc, use_container_width=True)
            with fc_r:
                fig_o2 = go.Figure(go.Scatter(x=hist_on["timestamp"], y=hist_on["o2_eco_outlet_pct"], mode="lines+markers", marker=dict(size=4), line=dict(color="#14b8a6", width=2.2), name="O₂ %"))
                fig_o2.add_hline(y=3.0, line_dash="dot", line_color="#f59e0b", annotation_text="Low 3%")
                fig_o2.add_hline(y=4.5, line_dash="dot", line_color="#f59e0b", annotation_text="High 4.5%")
                fig_o2.update_layout(height=280, margin=dict(l=15, r=15, t=15, b=15), yaxis_title="O₂ % (Last 1 Hr)")
                st.plotly_chart(fig_o2, use_container_width=True)
        st.caption("Tip: Amber points (O₂ > 4.5%) indicate excess air that wastes heat and coal. Red points (O₂ < 3.0%) risk incomplete combustion.")

    # --- 2. MILL & COAL-QUALITY MONITORING ---
    with in_mills:
        if not online:
            st.info("Unit is offline right now. Move the Live Monitor slider to a running minute.")
        else:
            mill_rows = []
            active_coals = []
            active_temps = []
            wet_flags = []
            bridge_flags = []
            for m in MILLS:
                is_on = int(cur[f"mill_{m}_on"]) == 1
                coal = float(cur[f"mill_{m}_coal_tph"])
                curr = float(cur[f"mill_{m}_current_A"])
                temp = float(cur[f"mill_{m}_outlet_temp_C"])
                flame = float(cur[f"flame_{m}_intensity_pct"])
                if is_on:
                    active_coals.append(coal)
                    active_temps.append(temp)
                if not is_on:
                    health = "⚪ Off"
                elif flame < 65.0:
                    health = "🚨 Low Flame"
                elif temp < 68.0 or (curr > 49.0 and temp < 74.0):
                    health = "⚠️ Wet Coal Suspected"
                    wet_flags.append(f"Mill {m}")
                elif coal < 15.0:
                    health = "⚠️ Feeder Bridging / Low Feed"
                    bridge_flags.append(f"Mill {m}")
                else:
                    health = "✅ Good"
                mill_rows.append({
                    "Mill": f"Mill {m}",
                    "Status": "ON" if is_on else "OFF",
                    "Coal (tph)": round(coal, 1),
                    "Current (A)": round(curr, 1),
                    "Outlet Temp (°C)": round(temp, 1),
                    "Flame (%)": round(flame, 1),
                    "Health": health,
                })
            mill_df = pd.DataFrame(mill_rows)
            coal_spread = (max(active_coals) - min(active_coals)) if len(active_coals) >= 2 else 0.0
            share_ok = coal_spread <= 3.5

            mm1, mm2, mm3 = st.columns(3)
            mm1.metric("Load Sharing Spread (Running Mills)", f"{coal_spread:.1f} tph", delta="Even" if share_ok else "Uneven!", delta_color="normal" if share_ok else "inverse")
            mm2.metric("Wet Coal Alerts", f"{len(wet_flags)}", delta=", ".join(wet_flags) if wet_flags else "None", delta_color="off")
            mm3.metric("Feeder Blockage / Low Feed", f"{len(bridge_flags)}", delta=", ".join(bridge_flags) if bridge_flags else "None", delta_color="off")

            ml_col, mr_col = st.columns([1.35, 1.0])
            with ml_col:
                st.dataframe(mill_df, hide_index=True, use_container_width=True)
            with mr_col:
                fig_m = go.Figure(go.Bar(
                    x=mill_df["Mill"],
                    y=mill_df["Coal (tph)"],
                    marker_color=["#94a3b8" if r["Status"] == "OFF" else "#ef4444" if r["Flame (%)"] < 65 else "#f59e0b" if r["Coal (tph)"] < 15 else "#0ea5e9" for _, r in mill_df.iterrows()],
                    name="Coal (tph)",
                ))
                fig_m.update_layout(height=270, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Coal Feed (tph)")
                st.plotly_chart(fig_m, use_container_width=True)

    # --- 3. FAN & EQUIPMENT MAINTENANCE (PREDICTIVE DRIFT) ---
    with in_fans:
        if online:
            fd_a_c, fd_b_c = float(cur["fd_fan_A_current_A"]), float(cur["fd_fan_B_current_A"])
            fd_a_p, fd_b_p = float(cur["fd_fan_A_position_pct"]), float(cur["fd_fan_B_position_pct"])
            id_a_c, id_b_c = float(cur["id_fan_A_current_A"]), float(cur["id_fan_B_current_A"])
            id_a_p, id_b_p = float(cur["id_fan_A_position_pct"]), float(cur["id_fan_B_position_pct"])
            fd_diff, id_diff = abs(fd_a_c - fd_b_c), abs(id_a_c - id_b_c)
            fc1, fc2 = st.columns(2)
            with fc1:
                st.metric("FD Fan Current Gap (A vs B)", f"{fd_diff:.1f} A", delta="Balanced" if fd_diff < 5.0 else "Check wear/imbalance", delta_color="normal" if fd_diff < 5.0 else "inverse")
                st.caption(f"FD-A: **{fd_a_c:.1f} A** ({fd_a_p:.0f}% damper) · FD-B: **{fd_b_c:.1f} A** ({fd_b_p:.0f}% damper)")
            with fc2:
                st.metric("ID Fan Current Gap (A vs B)", f"{id_diff:.1f} A", delta="Balanced" if id_diff < 8.0 else "Check wear/imbalance", delta_color="normal" if id_diff < 8.0 else "inverse")
                st.caption(f"ID-A: **{id_a_c:.1f} A** ({id_a_p:.0f}% damper) · ID-B: **{id_b_c:.1f} A** ({id_b_p:.0f}% damper)")

        st.markdown("#### Multi-Day Fan Drift (A − B Daily Average)")
        if not all_online.empty:
            daily_f = all_online.copy()
            daily_f["day"] = daily_f["timestamp"].dt.date
            daily_f["fd_curr_gap"] = (daily_f["fd_fan_A_current_A"] - daily_f["fd_fan_B_current_A"]).abs()
            daily_f["id_curr_gap"] = (daily_f["id_fan_A_current_A"] - daily_f["id_fan_B_current_A"]).abs()
            daily_f["fd_pos_gap"] = (daily_f["fd_fan_A_position_pct"] - daily_f["fd_fan_B_position_pct"]).abs()
            daily_f["id_pos_gap"] = (daily_f["id_fan_A_position_pct"] - daily_f["id_fan_B_position_pct"]).abs()
            df_g = daily_f.groupby("day", as_index=False)[["fd_curr_gap", "id_curr_gap", "fd_pos_gap", "id_pos_gap"]].mean()

            g1, g2 = st.columns(2)
            with g1:
                fig_fc = go.Figure()
                fig_fc.add_trace(go.Scatter(x=df_g["day"], y=df_g["fd_curr_gap"], mode="lines+markers", name="FD Current Gap (A)", line=dict(color="#0ea5e9")))
                fig_fc.add_trace(go.Scatter(x=df_g["day"], y=df_g["id_curr_gap"], mode="lines+markers", name="ID Current Gap (A)", line=dict(color="#6366f1")))
                fig_fc.update_layout(height=270, margin=dict(l=15, r=15, t=15, b=15), yaxis_title="Avg |A − B| Current (A)")
                st.plotly_chart(fig_fc, use_container_width=True)
            with g2:
                fig_fp = go.Figure()
                fig_fp.add_trace(go.Scatter(x=df_g["day"], y=df_g["fd_pos_gap"], mode="lines+markers", name="FD Damper Gap (%)", line=dict(color="#14b8a6")))
                fig_fp.add_trace(go.Scatter(x=df_g["day"], y=df_g["id_pos_gap"], mode="lines+markers", name="ID Damper Gap (%)", line=dict(color="#f97316")))
                fig_fp.update_layout(height=270, margin=dict(l=15, r=15, t=15, b=15), yaxis_title="Avg |A − B| Damper (%)")
                st.plotly_chart(fig_fp, use_container_width=True)
        st.caption("Tip: A steady upward climb over weeks usually points to bearing wear, impeller fouling, or damper drift before a breakdown.")

    # --- 4. SOOT-BLOWING IMPACT ---
    with in_soot:
        if all_online.empty:
            st.info("No running data loaded.")
        else:
            sb_on = all_online[all_online["soot_blowing_on"] == 1]
            sb_off = all_online[all_online["soot_blowing_on"] == 0]
            sb_pct = len(sb_on) / len(all_online) * 100.0
            st.metric("Soot Blowing Active Time", f"{sb_pct:.1f}%", delta=f"{len(sb_on):,} of {len(all_online):,} running mins", delta_color="off")

            sb_rows = []
            for label, sub in [("Soot Blowing OFF (Normal)", sb_off), ("Soot Blowing ON", sb_on)]:
                if len(sub):
                    sb_rows.append({
                        "Condition": label,
                        "Minutes": len(sub),
                        "Avg Draft (mmWC)": round(float(sub["draft_mean"].mean()), 1),
                        "Draft Swings (std)": round(float(sub["draft_mean"].std()), 1),
                        "Worst High Draft": round(float(sub["draft_mean"].max()), 1),
                        "Avg O₂ (%)": round(float(sub["o2_eco_outlet_pct"].mean()), 2),
                    })
            st.dataframe(pd.DataFrame(sb_rows), hide_index=True, use_container_width=True)
            if len(sb_on) and len(sb_off):
                d_shift = float(sb_on["draft_mean"].std() - sb_off["draft_mean"].std())
                if d_shift > 3.0:
                    st.warning(f"Soot blowing increases draft swings by **+{d_shift:.1f} mmWC** — keep draft control on AUTO during blowing.")
                else:
                    st.success("Soot blowing is well controlled and not pushing furnace draft close to limits.")

    # --- 5. OIL-SUPPORT TRACKING ---
    with in_oil:
        if all_online.empty:
            st.info("No running data loaded.")
        else:
            oil_used = all_online[all_online["oil_flow_tph"] > 0.05]
            oil_tonnes = float(all_online["oil_flow_tph"].sum() / 60.0)
            oil_pct = len(oil_used) / len(all_online) * 100.0
            peak_oil = float(all_online["oil_flow_tph"].max())

            o1, o2, o3, o4 = st.columns(4)
            o1.metric("Oil Used (Total)", f"{oil_tonnes:.1f} tonnes")
            o2.metric("Time With Oil ON", f"{oil_pct:.1f}%")
            o3.metric("Minutes With Oil ON", f"{len(oil_used):,}")
            o4.metric("Peak Oil Flow", f"{peak_oil:.1f} tph")

            daily_o = all_online.copy()
            daily_o["day"] = daily_o["timestamp"].dt.date
            daily_o["oil_tonnes"] = daily_o["oil_flow_tph"] / 60.0
            do_g = daily_o.groupby("day", as_index=False)["oil_tonnes"].sum()
            fig_od = go.Figure(go.Bar(x=do_g["day"], y=do_g["oil_tonnes"], marker_color="#f97316", name="Oil (tonnes/day)"))
            fig_od.update_layout(height=270, margin=dict(l=15, r=15, t=15, b=15), yaxis_title="Oil Used (tonnes / day)")
            st.plotly_chart(fig_od, use_container_width=True)
            st.caption("Tip: Rising daily oil usage often reveals hidden fuel cost and unstable coal combustion.")

    # --- 6. OPERATOR TRAINING & SHIFT HANDOVER ---
    with in_train:
        st.markdown("#### Auto Shift Handover Summary (Current 1-Hour Window)")
        hr_on = hist[hist["unit_online"] == 1]
        hr_issues = hr_on[hr_on["trip_prob_pct"] >= warn_thr]
        hr_crit = hr_on[hr_on["trip_prob_pct"] >= crit_thr]
        hr_oil_t = float(hr_on["oil_flow_tph"].sum() / 60.0) if len(hr_on) else 0.0
        hr_status = "🚨 Critical issue seen" if len(hr_crit) else ("⚠️ Early warning seen" if len(hr_issues) else "✅ Clean / normal")
        st.markdown(
            f"""
            <div class="warn-pill" style="border-left-color:#3b82f6; background:rgba(59,130,246,0.08);">
                <strong>Window:</strong> {hist['timestamp'].iloc[0].strftime('%b %d, %H:%M')} → {hist['timestamp'].iloc[-1].strftime('%H:%M')}<br>
                <strong>Overall status:</strong> {hr_status} ({len(hr_issues)} warning min, {len(hr_crit)} critical min)<br>
                <strong>Avg Load:</strong> {hr_on['unit_load_MW'].mean():.1f} MW &nbsp;·&nbsp; <strong>Avg O₂:</strong> {hr_on['o2_eco_outlet_pct'].mean():.2f}% &nbsp;·&nbsp; <strong>Oil used:</strong> {hr_oil_t:.2f} tonnes
            </div>
            """ if len(hr_on) else "No online minutes in this window.",
            unsafe_allow_html=True,
        )

        st.markdown("#### Operator Training Drills (Replay Simulator)")
        st.write(
            "Use the left sidebar (**What do you want to watch?** → **Issue Examples**) with **▶ Play** to train new operators on spotting trouble early:"
        )
        drills = [
            {"Drill": "1. PA Header Pressure Dip", "Where to Pick": "Feb 17, 11:45", "Goal": "Spot the risk jump at 11:41 (4 min before trip) and check PA pressure + flame."},
            {"Drill": "2. Wet Coal / Poor Combustion", "Where to Pick": "Feb 15, 16:41", "Goal": "Watch mill outlet temp & flame intensity drop 3 min before trip."},
            {"Drill": "3. FD Fan Disturbance", "Where to Pick": "Feb 20, 15:50", "Goal": "Identify furnace draft swings and fan imbalance early."},
            {"Drill": "4. Coal Feed Interruption", "Where to Pick": "Mar 01, 10:47", "Goal": "Catch sudden coal feed drop in the Mills & Coal Quality tab."},
        ]
        st.dataframe(pd.DataFrame(drills), hide_index=True, use_container_width=True)

elif active_page == "📊 Model Performance":
    metrics = json.loads((MODELS_DIR / "metrics_summary.json").read_text())
    e30 = metrics["rf_eval_30"]
    e50 = metrics["rf_eval_50"]

    st.subheader("How Well Did the Model Perform on Unseen Test Data?")
    st.caption(
        f"Tested on **18 brand-new days** ({metrics['split_date'][:10]} onward — "
        f"{metrics['test_rows']:,} minutes, **{e50['trips_total']} real trips**, never seen during training)."
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Trips Caught Early (Issue ≥50%)", f"{e50['trips_caught']} / {e50['trips_total']}")
    p2.metric("False Alarms (Normal Days ≥50%)", f"{e50['normal_false_alarm_episodes']}")
    p3.metric("Typical Warning Time (≥30%)", f"{e30['median_lead_min']} min")
    p4.metric("Trips Caught (Watch Out ≥30%)", f"{e30['trips_caught']} / {e30['trips_total']}")

    st.markdown("#### Test Events — What the Model Caught vs. Missed")
    ev_rows = []
    for e in e30["events"]:
        ev_rows.append(
            {
                "Date & Time": e["event_time"][:16],
                "Type": e["event_type"],
                "Cause": e["cause"],
                "Peak Risk %": f"{e['max_score']:.0f}%",
                "Warning Time": f"{e['lead_time_min']:.1f} min early" if e["lead_time_min"] is not None else "—",
                "Result": "✅ Caught" if e["flagged"] else "❌ Missed",
            }
        )
    st.dataframe(pd.DataFrame(ev_rows), hide_index=True, use_container_width=True)

    st.info(
        "**Why was Clinker fall missed here?** It only gives **13 seconds** of warning before the trip—too fast for 1-minute readings. "
        "It requires the **1-second data** to catch it in time."
    )

    st.markdown("#### Top Sensors the Model Watches Most")
    top_f = pd.DataFrame(metrics["top_features"]).head(10).sort_values("importance", ascending=True)
    fig_f = go.Figure(
        go.Bar(x=top_f["importance"], y=top_f["feature"], orientation="h", marker_color="#3b82f6")
    )
    fig_f.update_layout(height=340, margin=dict(l=15, r=15, t=10, b=15), xaxis_title="Importance")
    st.plotly_chart(fig_f, use_container_width=True)

# ---------------------------------------------------------------------------
# Auto-play tick (simulates live incoming data)
# ---------------------------------------------------------------------------
if st.session_state["playing"]:
    if st.session_state["cursor"] < max_idx:
        time.sleep(play_delay)
        st.session_state["cursor"] += 1
        st.rerun()
    else:
        st.session_state["playing"] = False
