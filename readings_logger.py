import serial
import time
import csv

# Serial settings
PORT = "COM5"          # Your ESP32 COM port
BAUD = 115200          # Match Arduino baud rate

# CSV file name
CSV_FILE = "fish_readings.csv"

# Interval for saving to CSV (seconds)
SAVE_INTERVAL = 60   # Save every 60 seconds

# Open serial port
ser = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(2)  # Wait for ESP32 to reset

print(f"Logging data to {CSV_FILE} every {SAVE_INTERVAL} seconds. Press Ctrl+C to stop.\n")

last_save = time.time()

# Open CSV in append mode so data is not erased if script is restarted
with open(CSV_FILE, mode="a", newline="") as file:
    writer = csv.writer(file)

    # Write header only if file is empty
    if file.tell() == 0:
        writer.writerow(["Time_s", "Temperature_C", "Humidity_pct", "Gas_raw", "Label"])

    try:
        while True:
            line = ser.readline().decode(errors="ignore").strip()

            if line:  # If we got something
                print(line)  # ✅ Always show on screen

                now = time.time()
                if now - last_save >= SAVE_INTERVAL:
                    # Save line to CSV
                    values = line.split(",")
                    if len(values) == 5:
                        writer.writerow(values)
                        file.flush()  # Ensure data is written
                        print("💾 Saved to CSV:", values)
                        last_save = now

    except KeyboardInterrupt:
        print("\nStopped logging.")
    finally:
        ser.close()


