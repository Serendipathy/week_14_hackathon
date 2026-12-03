"""New columns computed from the kept readings.

Every function here is pure: nothing is learned from the data (the health score uses the guide's stated
ranges, not train statistics), so the same function applied to train and test gives no leakage.
"""
import numpy as np
import pandas as pd

# reading: (stated low, stated high, higher means healthier) — guide data dictionary, section 2
HEALTH_READINGS = {
    "battery_health_pct": (0, 100, True),
    "vision_accuracy": (0.30, 1.00, True),
    "task_completion_rate": (0.20, 1.00, True),
    "sensor_calibration_score": (0.20, 1.00, True),
    "load_capacity_pct": (0.10, 1.00, True),
    "self_diagnostic_score": (5, 100, True),
    "joint_torque_variance": (0.01, 0.80, False),
}


def errors_per_shift_hour(df):
    """Errors in the last 7 days per hour worked in the last 7 days; blank when no hours were worked."""
    return df["error_count_7d"] / df["shift_hours_last_7d"].replace(0, np.nan)


def uptime_vs_usual(df):
    """Hours worked in the last 24 h divided by the average hours per day over the last 7 days;
    blank when no hours were worked in the 7 days."""
    return df["uptime_hrs"] / (df["shift_hours_last_7d"].replace(0, np.nan) / 7)


def torque_missing(df):
    """1 when joint_torque_variance is missing, else 0."""
    return df["joint_torque_variance"].isna().astype(int)


def health_score(df):
    """Mean of the health readings, each scaled to 0-1 by its stated range (1 = healthiest end),
    clipped to 0-1; missing readings are skipped."""
    parts = []
    for col, (lo, hi, up) in HEALTH_READINGS.items():
        s = ((df[col] - lo) / (hi - lo)).clip(0, 1)
        parts.append(s if up else 1 - s)
    return pd.concat(parts, axis=1).mean(axis=1, skipna=True)


NEW_COLUMNS = {
    "errors_per_shift_hour": errors_per_shift_hour,
    "uptime_vs_usual": uptime_vs_usual,
    "torque_missing": torque_missing,
    "health_score": health_score,
}
BATTERY_CAPPED = "battery_capped"  # not a new column: replaces battery_health_pct by its value capped at 100


def build(df, keep, extras=()):
    """The kept readings plus the requested extras (names from NEW_COLUMNS, or BATTERY_CAPPED)."""
    out = df[keep].copy()
    for name in extras:
        if name == BATTERY_CAPPED:
            out["battery_health_pct"] = out["battery_health_pct"].clip(upper=100)
        else:
            out[name] = NEW_COLUMNS[name](df)
    return out
