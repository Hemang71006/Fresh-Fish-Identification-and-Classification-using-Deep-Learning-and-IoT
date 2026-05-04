import serial

ser = serial.Serial("COM5", 115200, timeout=2)
print("Opened:", ser.name)

while True:
    line = ser.readline().decode(errors="ignore").strip()
    if line:
        print(">>", line)
