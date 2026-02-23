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

# ── 1. Load & normalise ────────────────────────────────────────────────────
df = pd.read_excel("data.xlsx", parse_dates=["date"])

# Normalise string columns: strip whitespace + lowercase + fix known typo
df["weather_condition"] = (
    df["weather_condition"].str.strip().str.lower()
    .replace({"bewölkt": "cloudy", "bewölkt ": "cloudy"})
)
df["temp_category"] = df["temp_category"].str.strip().str.lower()

print(f"Training rows  : {len(df)}")
print(f"Weather values : {sorted(df['weather_condition'].unique())}")
print(f"Temp values    : {sorted(df['temp_category'].unique())}")

# ── 2. Cyclical & derived features ────────────────────────────────────────
df["month_sin"] = np.sin(2 * np.pi * df["month"]       / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"]       / 12)
df["wd_sin"]    = np.sin(2 * np.pi * df["weekday_num"] / 7)
df["wd_cos"]    = np.cos(2 * np.pi * df["weekday_num"] / 7)
df["doy_sin"]   = np.sin(2 * np.pi * df["day_of_year"] / 365)
df["doy_cos"]   = np.cos(2 * np.pi * df["day_of_year"] / 365)

df["season"] = df["month"].map({
    12: 0, 1: 0, 2: 0,
     3: 1, 4: 1, 5: 1,
     6: 2, 7: 2, 8: 2,
     9: 3,10: 3,11: 3,
})

# ── 3. One-hot encodings ───────────────────────────────────────────────────
# Weekday: prefix "wday_" avoids collision with wd_sin / wd_cos
wd_dummies = pd.get_dummies(df["weekday_num"], prefix="wday").astype(int)
df = pd.concat([df, wd_dummies], axis=1)

# Weather
wx_dummies = pd.get_dummies(df["weather_condition"], prefix="wx").astype(int)
df = pd.concat([df, wx_dummies], axis=1)

# Temperature ordinal
temp_order = {"freezing": 0, "cold": 1, "cool": 2, "mild": 3, "warm": 4, "hot": 5}
df["temp_num"] = df["temp_category"].map(temp_order).fillna(2)

# Temperature one-hot
tc_dummies = pd.get_dummies(df["temp_category"], prefix="tc").astype(int)
df = pd.concat([df, tc_dummies], axis=1)

# ── 4. Build clean feature list ───────────────────────────────────────────
wday_cols = sorted([c for c in df.columns if c.startswith("wday_")])
wx_cols   = sorted([c for c in df.columns if c.startswith("wx_")])
tc_cols   = sorted([c for c in df.columns if c.startswith("tc_")])

BASE_FEATURES = [
    "weekday_num", "is_weekend", "month", "season",
    "month_sin", "month_cos",
    "wd_sin", "wd_cos",
    "doy_sin", "doy_cos",
    "temp_num",
]
FEATURES = BASE_FEATURES + wday_cols + wx_cols + tc_cols

# Sanity check
assert len(FEATURES) == len(set(FEATURES)), "Duplicate features detected!"
print(f"Total features : {len(FEATURES)}")
print(f"  wday cols    : {wday_cols}")
print(f"  wx cols      : {wx_cols}")
print(f"  tc cols      : {tc_cols}")

TARGET = "total_visitors"
X = df[FEATURES].fillna(0)
y = df[TARGET]

# ── 5. Train ──────────────────────────────────────────────────────────────
model = GradientBoostingRegressor(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.04,
    subsample=0.8,
    min_samples_leaf=5,
    random_state=42,
)
model.fit(X, y)

# ── 6. Evaluate ───────────────────────────────────────────────────────────
cv_mae    = -cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
preds     = model.predict(X)
r2        = r2_score(y, preds)
train_mae = mean_absolute_error(y, preds)

print(f"\nCV MAE   : {cv_mae.mean():.0f} ± {cv_mae.std():.0f} visitors")
print(f"Train MAE: {train_mae:.0f}  |  R²: {r2:.3f}")

# ── 7. Save ───────────────────────────────────────────────────────────────
joblib.dump(model, "model.joblib")

meta = {
    "features":           FEATURES,
    "wday_cols":          wday_cols,
    "wx_cols":            wx_cols,
    "tc_cols":            tc_cols,
    "temp_order":         temp_order,
    "cv_mae":             float(cv_mae.mean()),
    "r2":                 float(r2),
    "mean_visitors":      float(y.mean()),
    "std_visitors":       float(y.std()),
    "weather_categories": sorted(df["weather_condition"].unique().tolist()),
    "temp_categories":    sorted(df["temp_category"].unique().tolist()),
}
with open("model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

monthly_avg = df.groupby("month")["total_visitors"].mean().to_dict()
with open("monthly_avg.json", "w") as f:
    json.dump({str(k): round(v, 1) for k, v in monthly_avg.items()}, f)

wd_avg = df.groupby("weekday_num")["total_visitors"].mean().to_dict()
with open("weekday_avg.json", "w") as f:
    json.dump({str(int(k)): round(v, 1) for k, v in wd_avg.items()}, f)

ym_avg = df.groupby(["year", "month"])["total_visitors"].mean().reset_index()
ym_avg.columns = ["year", "month", "avg_visitors"]
ym_avg.to_csv("yearmonth_avg.csv", index=False)

print("\nSaved: model.joblib, model_meta.json, monthly_avg.json, weekday_avg.json, yearmonth_avg.csv")
