"""Shared feature engineering for boiler anomaly detection and trip prediction.

Used identically during training and live portal scoring to avoid train/serve skew.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MILLS = ["A", "B", "C", "D", "E", "F"]

LEAKAGE_COLS = {
    "timestamp",
    "unit_online",
    "event_id",
    "trip_flag",
    "trip_within_next_5min",
}

DRAFT_SETPOINT_MMWC = -10.0

KEY_TREND_COLS = [
    "unit_load_MW",
    "pa_header_pressure_mmWC",
    "draft_mean",
    "draft_abs_from_sp",
    "min_active_flame_pct",
    "mean_active_flame_pct",
    "total_coal_tph",
    "total_air_flow_tph",
    "windbox_furnace_dp_mmWC",
    "o2_eco_outlet_pct",
    "fd_current_mean",
    "id_current_mean",
    "fd_pos_mean",
    "id_pos_mean",
    "oil_flow_tph",
]


def _active_mill_matrix(df: pd.DataFrame, suffix: str) -> np.ndarray:
    """Return (n_rows, 6) array masked with NaN wherever a mill is OFF."""
    on_cols = [f"mill_{m}_on" for m in MILLS]
    if suffix == "flame":
        val_cols = [f"flame_{m}_intensity_pct" for m in MILLS]
    else:
        val_cols = [f"mill_{m}_{suffix}" for m in MILLS]
    on_mask = df[on_cols].to_numpy(dtype=float) > 0.5
    vals = df[val_cols].to_numpy(dtype=float)
    return np.where(on_mask, vals, np.nan)


def _safe_nanstat(arr: np.ndarray, fn: str, fill: float = 0.0) -> np.ndarray:
    """Compute row-wise nanmin/nanmean/nanstd without empty-slice warnings."""
    all_nan = np.all(np.isnan(arr), axis=1)
    out = np.full(arr.shape[0], fill, dtype=float)
    valid = ~all_nan
    if np.any(valid):
        if fn == "min":
            out[valid] = np.nanmin(arr[valid], axis=1)
        elif fn == "mean":
            out[valid] = np.nanmean(arr[valid], axis=1)
        elif fn == "std":
            out[valid] = np.nanstd(arr[valid], axis=1)
    return out


def build_features(df_raw: pd.DataFrame, online_only: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build domain + time-series trend features from minute-level boiler data.

    Returns:
        meta_df: aligned metadata/label columns (never passed to models)
        X: feature matrix ready for training or inference
        feature_cols: ordered list of feature column names
    """
    df = df_raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Identify continuous online segments so rolling/diffs don't bridge offline gaps
    if "unit_online" in df.columns:
        time_gap = df["timestamp"].diff().dt.total_seconds().fillna(60) > 120
        was_offline = df["unit_online"].shift(1, fill_value=1) == 0
        seg_start = time_gap | was_offline
        df["_seg"] = seg_start.cumsum()
        if online_only:
            df = df[df["unit_online"] == 1].reset_index(drop=True)
    else:
        time_gap = df["timestamp"].diff().dt.total_seconds().fillna(60) > 120
        df["_seg"] = time_gap.cumsum()

    # Base sensor inputs (strictly exclude labels/leakage)
    base_cols = [c for c in df.columns if c not in LEAKAGE_COLS and c != "_seg"]
    feats: dict[str, np.ndarray | pd.Series] = {}
    for c in base_cols:
        feats[c] = df[c].to_numpy(dtype=float)

    # 1. Active mill aggregates (ignore OFF mills so normal changeovers don't look abnormal)
    on_matrix = df[[f"mill_{m}_on" for m in MILLS]].to_numpy(dtype=float)
    mills_on_count = on_matrix.sum(axis=1)
    coal_active = _active_mill_matrix(df, "coal_tph")
    curr_active = _active_mill_matrix(df, "current_A")
    temp_active = _active_mill_matrix(df, "outlet_temp_C")
    flame_active = _active_mill_matrix(df, "flame")

    total_coal = np.nansum(coal_active, axis=1)
    feats["mills_on_count"] = mills_on_count
    feats["total_coal_tph"] = total_coal
    feats["min_active_coal_tph"] = _safe_nanstat(coal_active, "min")
    feats["mean_active_coal_tph"] = _safe_nanstat(coal_active, "mean")
    feats["std_active_coal_tph"] = _safe_nanstat(coal_active, "std")
    feats["min_active_current_A"] = _safe_nanstat(curr_active, "min")
    feats["mean_active_current_A"] = _safe_nanstat(curr_active, "mean")
    feats["mean_active_temp_C"] = _safe_nanstat(temp_active, "mean")
    feats["min_active_temp_C"] = _safe_nanstat(temp_active, "min")
    feats["min_active_flame_pct"] = _safe_nanstat(flame_active, "min")
    feats["mean_active_flame_pct"] = _safe_nanstat(flame_active, "mean")
    feats["std_active_flame_pct"] = _safe_nanstat(flame_active, "std")

    # 2. Furnace draft health (3 redundant sensors)
    draft_mat = df[["furnace_draft_1_mmWC", "furnace_draft_2_mmWC", "furnace_draft_3_mmWC"]].to_numpy(dtype=float)
    draft_mean = np.mean(draft_mat, axis=1)
    feats["draft_mean"] = draft_mean
    feats["draft_spread"] = np.max(draft_mat, axis=1) - np.min(draft_mat, axis=1)
    feats["draft_abs_from_sp"] = np.abs(draft_mean - DRAFT_SETPOINT_MMWC)

    # 3. Fan balance & air/fuel ratios
    fd_curr_a = df["fd_fan_A_current_A"].to_numpy(dtype=float)
    fd_curr_b = df["fd_fan_B_current_A"].to_numpy(dtype=float)
    id_curr_a = df["id_fan_A_current_A"].to_numpy(dtype=float)
    id_curr_b = df["id_fan_B_current_A"].to_numpy(dtype=float)
    fd_pos_a = df["fd_fan_A_position_pct"].to_numpy(dtype=float)
    fd_pos_b = df["fd_fan_B_position_pct"].to_numpy(dtype=float)
    id_pos_a = df["id_fan_A_position_pct"].to_numpy(dtype=float)
    id_pos_b = df["id_fan_B_position_pct"].to_numpy(dtype=float)

    feats["fd_current_mean"] = 0.5 * (fd_curr_a + fd_curr_b)
    feats["fd_current_diff"] = np.abs(fd_curr_a - fd_curr_b)
    feats["id_current_mean"] = 0.5 * (id_curr_a + id_curr_b)
    feats["id_current_diff"] = np.abs(id_curr_a - id_curr_b)
    feats["fd_pos_mean"] = 0.5 * (fd_pos_a + fd_pos_b)
    feats["fd_pos_diff"] = np.abs(fd_pos_a - fd_pos_b)
    feats["id_pos_mean"] = 0.5 * (id_pos_a + id_pos_b)
    feats["id_pos_diff"] = np.abs(id_pos_a - id_pos_b)

    total_air = df["total_air_flow_tph"].to_numpy(dtype=float)
    unit_load = df["unit_load_MW"].to_numpy(dtype=float)
    feats["air_to_coal_ratio"] = np.where(total_coal > 1.0, total_air / np.maximum(total_coal, 1.0), 0.0)
    feats["load_to_coal_ratio"] = np.where(total_coal > 1.0, unit_load / np.maximum(total_coal, 1.0), 0.0)

    X = pd.DataFrame(feats, index=df.index)

    # 4. Rolling trend & volatility features (per continuous online segment)
    seg = df["_seg"]
    trend_dict: dict[str, pd.Series] = {}
    for col in KEY_TREND_COLS:
        g = X[col].groupby(seg)
        # 1-min and 3-min rate of change (momentum)
        trend_dict[f"{col}_diff1"] = g.diff(1).fillna(0.0)
        trend_dict[f"{col}_diff3"] = g.diff(3).fillna(0.0)
        # 3-min and 5-min rolling mean & std (volatility)
        r3_mean = g.transform(lambda s: s.rolling(3, min_periods=1).mean())
        r5_mean = g.transform(lambda s: s.rolling(5, min_periods=1).mean())
        r5_std = g.transform(lambda s: s.rolling(5, min_periods=1).std().fillna(0.0))
        trend_dict[f"{col}_rmean5"] = r5_mean
        trend_dict[f"{col}_rstd5"] = r5_std
        trend_dict[f"{col}_dev_from_r5"] = X[col] - r5_mean
        trend_dict[f"{col}_r3_minus_r5"] = r3_mean - r5_mean

    X = pd.concat([X, pd.DataFrame(trend_dict, index=df.index)], axis=1)
    X = X.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    meta_cols = [c for c in ["timestamp", "unit_online", "event_id", "trip_flag", "trip_within_next_5min"] if c in df.columns]
    meta_df = df[meta_cols].copy()
    feature_cols = list(X.columns)
    return meta_df, X, feature_cols
