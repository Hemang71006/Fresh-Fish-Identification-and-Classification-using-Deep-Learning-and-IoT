# label_relative.py
import pandas as pd
INPUT = "fish_readings.csv"
OUTPUT = "fish_readings_labeled_relative.csv"
BASELINE_READINGS = 3         # recommended
DELTA_FRESH = 0.20            # <=20% increase -> Fresh
DELTA_SEMI = 0.6              # 20-60% -> Semi-Fresh, >60% -> Spoiled
TEMP_SPOILED = 37.0           # temp priority override

df = pd.read_csv(INPUT)
gas_baseline = df['Gas_raw'].iloc[:BASELINE_READINGS].mean()
print(f"Gas baseline (mean of first {BASELINE_READINGS}): {gas_baseline:.1f}")

def label_row(r):
    temp = r['Temperature_C']
    gas = r['Gas_raw']
    if temp >= TEMP_SPOILED:
        return "Spoiled"
    if gas_baseline <= 0:
        return "Unknown"
    delta = (gas - gas_baseline) / gas_baseline
    if delta <= DELTA_FRESH:
        return "Fresh"
    elif delta <= DELTA_SEMI:
        return "Semi-Fresh"
    else:
        return "Spoiled"

df['Label'] = df.apply(label_row, axis=1)
print(df['Label'].value_counts())
df.to_csv(OUTPUT, index=False)
print("Saved ->", OUTPUT)
