import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

print("Loading ADS-B Dataset...")

df = pd.read_csv(DATA_DIR / "tartanaviation_adsb_19k_clean.csv")

print("Dataset Shape:", df.shape)
print(df.head())


# =========================================
# Feature Selection
# =========================================
features = [
    "altitude_ft",
    "ground_speed_kts",
    "heading_deg",
    "latitude",
    "longitude",
    "range_nm",
    "bearing_deg"
]

df = df[["aircraft_id"] + features]

print("\nSelected Features Dataset:")
print(df.head())


# =========================================
# Data Cleaning
# =========================================
df = df.drop_duplicates()
df = df.dropna()

print("\nClean Dataset Shape:", df.shape)


# =========================================
# Scaling
# =========================================
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# =========================================
# Model Training
# =========================================
model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42
)

model.fit(X_scaled)


# =========================================
# Prediction
# =========================================
predictions = model.predict(X_scaled)

df["prediction"] = predictions

df["label"] = df["prediction"].map({
    1: "Normal",
    -1: "Anomaly"
})

print("\nPrediction Results:")
print(df.head())


# =========================================
# Save Output
# =========================================
df.to_csv(DATA_DIR / "adsb_predictions.csv", index=False)

print("\nPrediction dataset saved")


# =========================================
# Separate Normal & Anomaly
# =========================================
normal_aircraft = df[df["label"] == "Normal"]
anomaly_aircraft = df[df["label"] == "Anomaly"]

print("\nNormal Aircraft Count:", len(normal_aircraft))
print("Anomaly Aircraft Count:", len(anomaly_aircraft))


# =========================================
# Feature Comparison
# =========================================
comparison = pd.DataFrame({
    "Normal Mean": normal_aircraft[features].mean(),
    "Anomaly Mean": anomaly_aircraft[features].mean()
})

print("\nFeature Mean Comparison:")
print(comparison)


# =========================================
# User Input
# =========================================
normal_id = int(input("\nEnter Normal Aircraft ID: "))
anomaly_id = int(input("Enter Anomaly Aircraft ID: "))

one_normal = normal_aircraft[normal_aircraft["aircraft_id"] == normal_id].iloc[0]
one_anomaly = anomaly_aircraft[anomaly_aircraft["aircraft_id"] == anomaly_id].iloc[0]


# =========================================
# Display Aircraft Details
# =========================================
print("\n==============================")
print("Normal Aircraft Details")
print("==============================")

for col in df.columns:
    print(col, ":", one_normal[col])

print("\n==============================")
print("Anomaly Aircraft Details")
print("==============================")

for col in df.columns:
    print(col, ":", one_anomaly[col])


# =========================================
# Single Comparison
# =========================================
single_comparison = pd.DataFrame({
    "Feature": features,
    "Normal Aircraft": one_normal[features].values,
    "Anomaly Aircraft": one_anomaly[features].values
})

print("\nSingle Aircraft Feature Comparison:")
print(single_comparison)


# =========================================
# 🚨 SMART ANOMALY ALERT SYSTEM (UPDATED)
# =========================================
print("\n==============================")
print("ANOMALY ALERT SYSTEM")
print("==============================")

if one_anomaly["label"] == "Anomaly":

    reasons = []

    # Existing rules
    if one_anomaly["altitude_ft"] > normal_aircraft["altitude_ft"].mean():
        reasons.append("Abnormal Altitude")

    if one_anomaly["ground_speed_kts"] > normal_aircraft["ground_speed_kts"].mean():
        reasons.append("Unusual Ground Speed")

    if abs(one_anomaly["heading_deg"] - normal_aircraft["heading_deg"].mean()) > 30:
        reasons.append("Unexpected Heading Change")

    if abs(one_anomaly["latitude"] - normal_aircraft["latitude"].mean()) > 1:
        reasons.append("Unusual Latitude Position")

    if abs(one_anomaly["longitude"] - normal_aircraft["longitude"].mean()) > 1:
        reasons.append("Unusual Longitude Position")

    # 🔥 NEW: Deviation from Normal (Explainable AI)
    deviation = one_anomaly[features] - normal_aircraft[features].mean()

    print("\n⚠ ALERT: Suspicious Aircraft Detected")
    print("Aircraft ID:", one_anomaly["aircraft_id"])

    print("\nDeviation from Normal Aircraft:")
    for i in range(len(features)):
        print(features[i], ":", round(deviation[i], 2))

    if reasons:
        print("\nReason for Anomaly:", ", ".join(reasons))
    else:
        print("\nReason: General abnormal behaviour detected")

else:
    print("Selected aircraft is normal")