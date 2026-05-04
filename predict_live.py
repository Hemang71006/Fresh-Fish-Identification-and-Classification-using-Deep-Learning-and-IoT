import serial
import time
import joblib
import numpy as np
import csv

# ---- Serial connection ----
ser = serial.Serial("COM5", 115200, timeout=2)
time.sleep(2)

# ---- Load trained model ----
rf, le = joblib.load("freshness_rf.joblib")

print("Live prediction started... Press Ctrl+C to stop.")

with open("live_predictions.csv", "a", newline="") as f:
    writer = csv.writer(f)
    # write header if file is empty
    if f.tell() == 0:
        writer.writerow(["Time_s", "Temperature_C",
                         "Humidity_pct", "Gas_raw", "Predicted_Label"])

    try:
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if not line:
                continue

            parts = line.split(",")
            # Expecting: Time_s,Temperature_C,Humidity_pct,Gas_raw,Label
            if len(parts) >= 4:
                try:
                    time_s     = parts[0]
                    temp       = float(parts[1])
                    humidity   = float(parts[2])
                    gas        = float(parts[3])

                    pred_idx   = rf.predict([[temp, humidity, gas]])[0]
                    pred_label = le.inverse_transform([pred_idx])[0]

                    # 🟢 Console output (same as earlier)
                    print(f"{time_s},{temp},{humidity},{gas}  Prediction: {pred_label}")

                    # 🟢 Save to CSV
                    writer.writerow([time_s, temp, humidity, gas, pred_label])
                    f.flush()
                except ValueError:
                    print("Skipping invalid line...")
            else:
                print("Skipping invalid line...")

    except KeyboardInterrupt:
        print("\nStopped by user.")
