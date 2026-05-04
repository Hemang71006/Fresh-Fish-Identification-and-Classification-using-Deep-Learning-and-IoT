from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import joblib
import serial
import threading
import time

# ------------------- Global -------------------
sensor_data = None   # latest sensor reading

# ------------------- Initialize Flask -------------------
app = Flask(__name__)

# ------------------- Load Models -------------------
fish_model = load_model('optimized_fish_classifier_mobilenetv2.keras')
fresh_model = joblib.load('freshness_rf.joblib')[0]  # adjust if joblib file is just the model

fish_labels = {
    0: 'Black Sea Sprat',
    1: 'Gilt-Head Bream',
    2: 'Hourse Mackerel',
    3: 'Red Mullet',
    4: 'Red Sea Bream',
    5: 'Sea Bass',
    6: 'Shrimp',
    7: 'Striped Red Mullet',
    8: 'Trout'
}
fresh_labels = ['Fresh', 'Semi Fresh', 'Spoiled']

# ------------------- Helper Functions -------------------
def prepare_image(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# ------------------- Serial Reading Thread -------------------
def read_serial(port='COM5', baud=115200):
    """
    Continuously read sensor data from the ESP32 and store latest values.
    Keeps trying if the port is temporarily unavailable.
    """
    global sensor_data
    while True:
        try:
            with serial.Serial(port, baud, timeout=2) as ser:
                print(f"COM port {port} opened successfully")
                time.sleep(5)  # allow ESP32 to finish boot messages
                while True:
                    line = ser.readline().decode(errors='ignore').strip()
                    if not line:
                        continue
                    if line[0].isdigit():
                        parts = line.split(",")
                        if len(parts) >= 4:
                            try:
                                # Temperature, Humidity, Gas_raw
                                sensor_data = [
                                    float(parts[1]),
                                    float(parts[2]),
                                    float(parts[3])
                                ]
                            except ValueError:
                                pass
        except Exception as e:
            print(f"Serial error: {e} — retrying in 2 seconds")
            time.sleep(2)

# Start serial reading in a background thread
threading.Thread(target=read_serial, daemon=True).start()

# ------------------- Routes -------------------
@app.route('/')
def home():
    """
    Serve the front-end page from templates/index.html.
    Access this from phone or laptop:
       http://<your-PC-LAN-IP>:5000/
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    POST endpoint for fish type & freshness prediction.
    Expects: multipart/form-data with key 'image'
    Returns: JSON { fish_type: ..., freshness: ... }
    """
    global sensor_data

    # ---- Fish type from image ----
    image_file = request.files.get('image')
    if not image_file:
        return jsonify({'error': 'No image uploaded'}), 400

    img = Image.open(image_file)
    img_arr = prepare_image(img)
    fish_pred = int(np.argmax(fish_model.predict(img_arr)))
    fish_type = fish_labels[fish_pred]

    # ---- Freshness from sensor ----
    if sensor_data is None:
        return jsonify({'error': 'No sensor data yet'}), 400
    try:
        fresh_pred = fresh_model.predict([sensor_data])[0]
        freshness = fresh_labels[int(fresh_pred)]
    except Exception as e:
        return jsonify({'error': f'Freshness prediction failed: {str(e)}'}), 500

    return jsonify({'fish_type': fish_type, 'freshness': freshness})

# ------------------- Main -------------------
if __name__ == '__main__':
    # Use_reloader=False prevents Flask from starting a 2nd process that reopens COM5.
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)








