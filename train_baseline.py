"""Train baseline anomaly detector + 5-min trip predictor on minute_data.csv.

Strict chronological split (Days 1-42 train, Days 43-60 unseen test).
Zero leakage: event_id, trip_flag, unit_online, and event_log are NEVER model inputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from features import build_features

DATA_DIR = Path("/Users/surjeet/Downloads/Synthetic Trip Data 60 Days (1)")
PROJECT_DIR = Path("/Users/surjeet/boiler-anomaly-portal")
MODELS_DIR = PROJECT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SPLIT_DATE = pd.Timestamp("2026-02-12 00:00:00")  # Days 1-42 train, Days 43-60 test


def normalize_anomaly_scores(raw_decision: np.ndarray, ref_low: float, ref_high: float) -> np.ndarray:
    """Convert IsolationForest decision_function (higher=normal) to 0-100 risk (higher=abnormal)."""
    raw_anom = -raw_decision
    denom = max(ref_high - ref_low, 1e-6)
    scaled = (raw_anom - ref_low) / denom * 100.0
    return np.clip(scaled, 0.0, 100.0)


def count_alert_episodes(flag_series: pd.Series, min_gap_minutes: int = 5) -> int:
    """Count distinct alert episodes (consecutive alerts separated by >= min_gap_minutes)."""
    idx = np.flatnonzero(flag_series.to_numpy(dtype=bool))
    if len(idx) == 0:
        return 0
    return int(1 + np.sum(np.diff(idx) > min_gap_minutes))


def evaluate_events(
    test_scored: pd.DataFrame,
    event_log: pd.DataFrame,
    score_col: str,
    threshold: float,
) -> dict:
    """Evaluate event-level early warning performance on unseen test events."""
    test_events = event_log[event_log["event_time"] >= SPLIT_DATE].copy()
    trips_total = 0
    trips_caught = 0
    lead_times_min = []
    rec_total = 0
    rec_flagged = 0
    event_details = []

    for _, ev in test_events.iterrows():
        ev_time = ev["event_time"]
        win = test_scored[
            (test_scored["timestamp"] >= ev_time - pd.Timedelta(minutes=10))
            & (test_scored["timestamp"] <= ev_time)
        ]
        hits = win[win[score_col] >= threshold]
        caught = len(hits) > 0
        lead_min = None
        if caught:
            first_hit = hits["timestamp"].iloc[0]
            lead_min = round((ev_time - first_hit).total_seconds() / 60.0, 2)

        if ev["event_type"] == "Trip":
            trips_total += 1
            if caught:
                trips_caught += 1
                lead_times_min.append(lead_min)
        else:
            rec_total += 1
            if caught:
                rec_flagged += 1

        event_details.append({
            "event_id": int(ev["event_id"]),
            "event_time": str(ev_time),
            "event_type": ev["event_type"],
            "trip_category": ev["trip_category"],
            "cause": ev["simulated_cause"],
            "precursor_s": int(ev["precursor_seconds"]),
            "max_score": round(float(win[score_col].max()), 1) if len(win) else 0.0,
            "flagged": caught,
            "lead_time_min": lead_min,
        })

    # False-alarm episodes during completely normal test rows (event_id == 0)
    normal_mask = test_scored["event_id"] == 0
    normal_alerts = test_scored.loc[normal_mask, score_col] >= threshold
    false_alarm_rows = int(normal_alerts.sum())
    false_alarm_episodes = count_alert_episodes(normal_alerts)

    return {
        "threshold": threshold,
        "trips_caught": trips_caught,
        "trips_total": trips_total,
        "median_lead_min": round(float(np.median(lead_times_min)), 2) if lead_times_min else None,
        "recovered_flagged": rec_flagged,
        "recovered_total": rec_total,
        "normal_false_alarm_rows": false_alarm_rows,
        "normal_false_alarm_episodes": false_alarm_episodes,
        "events": event_details,
    }


def main() -> None:
    print("Loading datasets...")
    minute_df = pd.read_csv(DATA_DIR / "minute_data.csv")
    event_log = pd.read_csv(DATA_DIR / "event_log.csv")
    event_log["event_time"] = pd.to_datetime(event_log["event_time"])

    print(f"Raw minute_data shape: {minute_df.shape}")
    print("Engineering domain & rolling trend features (online rows only)...")
    meta, X, feature_cols = build_features(minute_df, online_only=True)
    print(f"Online rows: {len(X)} | Feature count: {len(feature_cols)}")

    # Chronological split
    train_mask = meta["timestamp"] < SPLIT_DATE
    test_mask = meta["timestamp"] >= SPLIT_DATE

    X_train, meta_train = X[train_mask].reset_index(drop=True), meta[train_mask].reset_index(drop=True)
    X_test, meta_test = X[test_mask].reset_index(drop=True), meta[test_mask].reset_index(drop=True)
    y_train = meta_train["trip_within_next_5min"].to_numpy(dtype=int)
    y_test = meta_test["trip_within_next_5min"].to_numpy(dtype=int)

    n_train_trips = int(meta_train["trip_flag"].sum())
    n_test_trips = int(meta_test["trip_flag"].sum())
    print(f"Train: {len(X_train)} rows ({n_train_trips} trips, {int(y_train.sum())} warning mins)")
    print(f"Test : {len(X_test)} rows ({n_test_trips} trips, {int(y_test.sum())} warning mins)")

    # 1. Unsupervised Anomaly Detector (Isolation Forest on normal rows only)
    print("\nTraining Isolation Forest (normal operation only)...")
    normal_train_mask = meta_train["event_id"] == 0
    scaler = StandardScaler()
    X_train_norm_s = scaler.fit_transform(X_train[normal_train_mask])
    X_test_s = scaler.transform(X_test)

    iso = IsolationForest(
        n_estimators=200,
        max_samples=512,
        contamination=0.01,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_train_norm_s)

    ref_anom = -iso.decision_function(X_train_norm_s)
    ref_low = float(np.percentile(ref_anom, 50))   # typical normal -> 0
    ref_high = float(np.percentile(ref_anom, 99.9))  # extreme tail -> ~100

    test_anom_score = normalize_anomaly_scores(iso.decision_function(X_test_s), ref_low, ref_high)

    # 2. Supervised 5-Min Trip Predictor (Random Forest)
    print("Training Random Forest 5-min trip predictor...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    test_trip_prob = rf.predict_proba(X_test)[:, 1] * 100.0

    # Row-level evaluation
    roc_trip = roc_auc_score(y_test, test_trip_prob)
    pr_trip = average_precision_score(y_test, test_trip_prob)
    roc_anom = roc_auc_score(y_test, test_anom_score)
    pr_anom = average_precision_score(y_test, test_anom_score)

    print("\n=== ROW-LEVEL TEST METRICS (UNSEEN DAYS 43-60) ===")
    print(f"Trip Predictor (RF)  -> ROC-AUC: {roc_trip:.3f} | PR-AUC: {pr_trip:.3f}")
    print(f"Anomaly Detector (IF)-> ROC-AUC: {roc_anom:.3f} | PR-AUC: {pr_anom:.3f}")

    # Build scored test dataframe
    test_scored = meta_test.copy()
    test_scored["anomaly_score"] = np.round(test_anom_score, 2)
    test_scored["trip_prob_pct"] = np.round(test_trip_prob, 2)

    # Event-level evaluation at clean thresholds
    rf_eval_30 = evaluate_events(test_scored, event_log, "trip_prob_pct", threshold=30.0)
    rf_eval_50 = evaluate_events(test_scored, event_log, "trip_prob_pct", threshold=50.0)
    if_eval_70 = evaluate_events(test_scored, event_log, "anomaly_score", threshold=70.0)

    for name, ev in [
        ("RF Trip Risk >= 30%", rf_eval_30),
        ("RF Trip Risk >= 50%", rf_eval_50),
        ("IF Anomaly Score >= 70", if_eval_70),
    ]:
        print(f"\n=== EVENT-LEVEL: {name} ===")
        print(f"  Unseen trips caught        : {ev['trips_caught']} / {ev['trips_total']} (median lead: {ev['median_lead_min']} min)")
        print(f"  Recovered events flagged   : {ev['recovered_flagged']} / {ev['recovered_total']}")
        print(f"  Normal false-alarm episodes: {ev['normal_false_alarm_episodes']} ({ev['normal_false_alarm_rows']} mins)")

    # Print per-event table for RF >= 30%
    print("\n=== UNSEEN TEST EVENTS DETAIL (RF Trip Risk >= 30%) ===")
    for e in rf_eval_30["events"]:
        status = "CAUGHT" if e["flagged"] else "MISSED"
        lead = f"{e['lead_time_min']:.1f}m early" if e["lead_time_min"] is not None else "-"
        print(
            f"  #{e['event_id']:2d} | {e['event_time'][:16]} | {e['event_type'][:9]:9s} | "
            f"{e['cause'][:26]:26s} | prec={e['precursor_s']:3d}s | max={e['max_score']:5.1f}% | {status:6s} | {lead}"
        )

    # Top 15 features
    imp = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n=== TOP 15 EARLY-WARNING FEATURES ===")
    for feat, score in imp.head(15).items():
        print(f"  {feat:35s}: {score:.4f}")

    # Save artifacts for the web portal (Step 2)
    joblib.dump({"scaler": scaler, "iso": iso, "ref_low": ref_low, "ref_high": ref_high}, MODELS_DIR / "anomaly_model.joblib")
    joblib.dump(rf, MODELS_DIR / "trip_model.joblib")
    (MODELS_DIR / "feature_cols.json").write_text(json.dumps(feature_cols, indent=2))
    test_scored.to_csv(MODELS_DIR / "test_scored.csv", index=False)

    summary = {
        "split_date": str(SPLIT_DATE),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_trips": n_train_trips,
        "test_trips": n_test_trips,
        "feature_count": len(feature_cols),
        "row_metrics": {
            "rf_roc_auc": round(float(roc_trip), 4),
            "rf_pr_auc": round(float(pr_trip), 4),
            "if_roc_auc": round(float(roc_anom), 4),
            "if_pr_auc": round(float(pr_anom), 4),
        },
        "rf_eval_30": rf_eval_30,
        "rf_eval_50": rf_eval_50,
        "if_eval_70": if_eval_70,
        "top_features": [{"feature": k, "importance": round(float(v), 4)} for k, v in imp.head(20).items()],
    }
    (MODELS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved models & metrics to {MODELS_DIR}")


if __name__ == "__main__":
    main()
