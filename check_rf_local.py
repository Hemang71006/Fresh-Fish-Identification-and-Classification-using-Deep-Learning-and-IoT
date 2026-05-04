# check_rf_local.py
import joblib
import numpy as np

model, le = joblib.load("freshness_rf.joblib")  # we saved (clf, le) earlier? if only clf, adapt
# If you saved only clf (no label encoder) do:
# clf = joblib.load("freshness_rf.joblib"); le = None

# Example sensor reading (replace with live values if you want)
sample = [[28.5, 65.0, 420]]  # [Temperature_C, Humidity_pct, Gas_raw]

try:
    pred_idx = model.predict(sample)[0]
    # If you have label encoder:
    try:
        label = le.inverse_transform([pred_idx])[0]
    except Exception:
        # if le not present, map indices manually
        label_map = ['Fresh','Semi-Fresh','Spoiled']
        label = label_map[pred_idx]
    print("Predicted freshness:", label)
except Exception as e:
    print("Error:", e)
