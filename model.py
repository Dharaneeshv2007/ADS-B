import pandas as pd

# Load precomputed predictions
df = pd.read_csv("adsb_predictions.csv")

features = [
    "altitude_ft",
    "ground_speed_kts",
    "heading_deg",
    "latitude",
    "longitude",
    "range_nm",
    "bearing_deg"
]

# Split normal aircraft
normal_aircraft = df[df["label"] == "Normal"]


def get_aircraft_result(aircraft_id):

    aircraft_rows = df[df["aircraft_id"] == aircraft_id]

    if aircraft_rows.empty:
        return {"error": "Aircraft ID not found"}

    # 🔥 RULE: If ANY row is anomaly → treat as anomaly
    if "Anomaly" in aircraft_rows["label"].values:
        label = "Anomaly"
    else:
        label = "Normal"

    # take one row for feature display
    aircraft = aircraft_rows.iloc[0]

    result = {
        "aircraft_id": int(aircraft_id),
        "label": label
    }

    if label == "Anomaly":
        reasons = []

        if aircraft["altitude_ft"] > normal_aircraft["altitude_ft"].mean():
            reasons.append("Abnormal Altitude")

        if aircraft["ground_speed_kts"] > normal_aircraft["ground_speed_kts"].mean():
            reasons.append("Unusual Ground Speed")

        if abs(aircraft["heading_deg"] - normal_aircraft["heading_deg"].mean()) > 30:
            reasons.append("Unexpected Heading Change")

        if abs(aircraft["latitude"] - normal_aircraft["latitude"].mean()) > 1:
            reasons.append("Unusual Latitude Position")

        if abs(aircraft["longitude"] - normal_aircraft["longitude"].mean()) > 1:
            reasons.append("Unusual Longitude Position")

        result["reasons"] = reasons

    return result