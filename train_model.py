"""
train_model.py  –  Vitality Leisure Park  –  Visitor Forecast Model
Run once offline:  python3 train_model.py
Outputs: model.joblib, model_meta.json
"""

import pandas as pd
import numpy as np
import json, joblib
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score

# ── 1. Load ────────────────────────────────────────────────────────────────
df = pd.read_excel("data.xlsx", parse_dates=["date"])

print(f"Training rows: {len(df)}")

# ── 2. Feature engineering ─────────────────────────────────────────────────

# Cyclical encodings
df["month_sin"]   = np.sin(2 * np.pi * df["month"]       / 12)
df["month_cos"]   = np.cos(2 * np.pi * df["month"]       / 12)
df["wd_sin"]      = np.sin(2 * np.pi * df["weekday_num"] / 7)
df["wd_cos"]      = np.cos(2 * np.pi * df["weekday_num"] / 7)
df["doy_sin"]     = np.sin(2 * np.pi * df["day_of_year"] / 365)
df["doy_cos"]     = np.cos(2 * np.pi * df["day_of_year"] / 365)

# Season
df["season"] = df["month"].map({
    12:0, 1:0, 2:0,
    3:1,  4:1, 5:1,
    6:2,  7:2, 8:2,
    9:3, 10:3, 11:3
})

# One-hot: weekday (Mon=0 … Sun=6)  → drop one to avoid multicollinearity
wd_dummies = pd.get_dummies(df["weekday_num"], prefix="wd").astype(int)
df = pd.concat([df, wd_dummies], axis=1)

# One-hot: weather condition
wx_dummies = pd.get_dummies(df["weather_condition"], prefix="wx").astype(int)
df = pd.concat([df, wx_dummies], axis=1)

# Ordinal: temperature
temp_order = {"freezing": 0, "cold": 1, "cool": 2, "mild": 3, "warm": 4, "hot": 5}
df["temp_num"] = df["temp_category"].map(temp_order).fillna(2)

# One-hot: temperature (also)
tc_dummies = pd.get_dummies(df["temp_category"], prefix="tc").astype(int)
df = pd.concat([df, tc_dummies], axis=1)

# ── 3. Build feature list ─────────────────────────────────────────────────
wd_cols = sorted([c for c in df.columns if c.startswith("wd_")])
wx_cols = sorted([c for c in df.columns if c.startswith("wx_")])
tc_cols = sorted([c for c in df.columns if c.startswith("tc_")])

FEATURES = (
    ["weekday_num", "is_weekend", "month", "season",
     "month_sin", "month_cos", "wd_sin", "wd_cos",
     "doy_sin", "doy_cos", "temp_num"]
    + wd_cols + wx_cols + tc_cols
)
TARGET = "total_visitors"

X = df[FEATURES].fillna(0)
y = df[TARGET]

# ── 4. Train ──────────────────────────────────────────────────────────────
model = GradientBoostingRegressor(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.04,
    subsample=0.8,
    min_samples_leaf=5,
    random_state=42,
)
model.fit(X, y)

# ── 5. Evaluate ───────────────────────────────────────────────────────────
cv_mae = -cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
preds  = model.predict(X)
r2     = r2_score(y, preds)
train_mae = mean_absolute_error(y, preds)

print(f"CV MAE  : {cv_mae.mean():.0f} ± {cv_mae.std():.0f} visitors")
print(f"Train MAE: {train_mae:.0f}  |  R²: {r2:.3f}")

# ── 6. Save ───────────────────────────────────────────────────────────────
joblib.dump(model, "model.joblib")

meta = {
    "features":   FEATURES,
    "wd_cols":    wd_cols,
    "wx_cols":    wx_cols,
    "tc_cols":    tc_cols,
    "temp_order": temp_order,
    "cv_mae":     float(cv_mae.mean()),
    "r2":         float(r2),
    "mean_visitors": float(y.mean()),
    "std_visitors":  float(y.std()),
    "weather_categories": sorted(df["weather_condition"].unique().tolist()),
    "temp_categories":    sorted(df["temp_category"].unique().tolist()),
}
with open("model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

# Monthly & weekday averages for baseline comparisons
monthly_avg = df.groupby("month")["total_visitors"].mean().to_dict()
with open("monthly_avg.json", "w") as f:
    json.dump({str(k): round(v, 1) for k, v in monthly_avg.items()}, f)

wd_avg = df.groupby("weekday_num")["total_visitors"].mean().to_dict()
with open("weekday_avg.json", "w") as f:
    json.dump({str(int(k)): round(v, 1) for k, v in wd_avg.items()}, f)

# Year-month averages for trend charts
ym_avg = df.groupby(["year", "month"])["total_visitors"].mean().reset_index()
ym_avg.columns = ["year", "month", "avg_visitors"]
ym_avg.to_csv("yearmonth_avg.csv", index=False)

print("Saved: model.joblib, model_meta.json, monthly_avg.json, weekday_avg.json, yearmonth_avg.csv")
