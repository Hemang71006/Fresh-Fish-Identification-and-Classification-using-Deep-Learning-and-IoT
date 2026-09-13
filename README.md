# Fresh Fish Identification and Classification using Deep Learning and IoT

## Overview

This project presents a smart system for identifying fish species and determining fish freshness using **Deep Learning and IoT**.

The system has two main components:

- **Fish Species Identification:** A MobileNetV2-based deep learning model is used to classify fish images into **9 different fish species**.
- **Freshness Detection:** IoT sensors connected to an ESP32 are used to collect real-time sensor readings. A **Random Forest** model uses these readings to classify the fish as **Fresh, Semi-Fresh, or Spoiled**.

The final system combines both outputs through a web-based interface to provide fish identification and freshness information.

---

## Project Workflow

```text
                    Fish Image
                        |
                        v
              MobileNetV2 Model
                        |
                        v
              Fish Species (9 Types)


ESP32 + Sensors
(DHT11 + MQ135)
        |
        v
 Live Sensor Readings
        |
        v
   Random Forest
        |
        v
Fresh / Semi-Fresh / Spoiled

                |
                v
          Web Application
                |
                v
      Fish Type + Freshness
```

---

## Technologies Used

### Deep Learning
- Python
- TensorFlow / Keras
- MobileNetV2
- Image Classification

### Machine Learning
- Random Forest
- Pandas
- NumPy
- Scikit-learn

### IoT
- ESP32
- DHT11
- MQ135
- Serial Communication

### Web Application
- Flask
- HTML
- Python

---

## Models

### 1. Fish Species Classification

A **MobileNetV2** transfer learning model is used for image-based fish species classification.

- Input: Fish image
- Number of classes: **9 fish species**
- Model: **MobileNetV2**
- Validation accuracy: approximately **96%**

The trained model is stored as:

```text
optimized_fish_classifier_mobilenetv2.keras
```

### 2. Fish Freshness Classification

Freshness is determined **only using IoT sensor readings**, not from the fish image.

Sensor readings are collected for:

- Fresh fish
- Semi-fresh fish
- Spoiled fish

The collected sensor dataset is used to train a **Random Forest** classifier.

The trained model is stored as:

```text
freshness_rf.joblib
```

---

## IoT Sensor Integration

The system uses an **ESP32** to collect real-time sensor readings.

### DHT11

Used to obtain:

- Temperature
- Humidity

### MQ135

Used to obtain gas-related readings that are used as an input during fish freshness analysis.

The ESP32 sends the readings through **serial communication** to the Python application.

The sensor data follows a comma-separated format such as:

```text
Time_s,Temperature_C,Humidity_pct,Gas_raw,Label
```

---

## Dataset

### Fish Species Dataset

**Dataset Name:** A Large Scale Fish Dataset

The dataset contains **9,000 fish images across 9 fish categories**.

The nine categories are:

1. Gilt-Head Bream
2. Red Sea Bream
3. Sea Bass
4. Red Mullet
5. Horse Mackerel
6. Black Sea Sprat
7. Striped Red Mullet
8. Trout
9. Shrimp

The dataset was used to train the MobileNetV2-based fish species classification model.

### Freshness Dataset

For freshness classification, sensor readings were collected from:

- Fresh fish
- Semi-fresh fish
- Spoiled fish

The collected readings were organized into datasets and used to train the Random Forest freshness classification model.

---

## Project Structure

```text
Fresh-Fish-Identification-and-Classification-using-Deep-Learning-and-IoT/
│
├── templates/
│   └── ...
│
├── test_images/
│
├── cnn_fish_classifier.py
├── predict_fish.py
├── fish_freshness_training.py
├── train_rf.py
├── predict_live.py
├── readings_logger.py
├── app_backend.py
├── test_serial.py
│
├── fish_readings.csv
├── fish_readings_labeled_relative.csv
├── predictions.csv
├── live_predictions.csv
│
├── optimized_fish_classifier_mobilenetv2.keras
├── freshness_rf.joblib
│
├── Figure_1.png
├── Figure_2.png
├── requirements.txt
└── README.md
```

---

## Setup

Install the required Python dependencies:

```powershell
pip install -r requirements.txt
```

Make sure the trained model files are present in the project root:

```text
optimized_fish_classifier_mobilenetv2.keras
freshness_rf.joblib
```

---

## Run the Web Application

Start the Flask backend:

```powershell
python app_backend.py
```

Then open the application in a browser:

```text
http://localhost:5000/
```

The web application allows the user to provide a fish image and use the connected sensor system for freshness prediction.

---

## Live Sensor Prediction

The live prediction scripts require an ESP32 or compatible sensor device connected through a configured serial port.

If the ESP32 is not connected to `COM5`, update the configured port in the relevant script.

### Log Sensor Readings

```powershell
python readings_logger.py
```

### Run Live Freshness Prediction

```powershell
python predict_live.py
```

The system reads the live sensor values and uses the trained Random Forest model to predict:

```text
Fresh
Semi-Fresh
Spoiled
```

---

## Results

### Fish Species Classification

The MobileNetV2-based model achieved approximately:

**96% validation accuracy**

### Freshness Classification

The Random Forest model predicts freshness using live sensor readings and classifies the fish into:

- Fresh
- Semi-Fresh
- Spoiled

---

## Key Features

- Image-based identification of 9 fish species
- Deep learning using MobileNetV2
- Real-time IoT sensor integration
- ESP32-based sensor data collection
- DHT11 temperature and humidity monitoring
- MQ135 gas-level monitoring
- Random Forest-based freshness prediction
- Flask-based web interface
- Live sensor-based prediction

---

## Future Improvements

- Improve the size and diversity of the sensor dataset
- Add additional gas and environmental sensors
- Improve model accuracy with more training data
- Deploy the system on a cloud/server environment
- Develop a dedicated mobile application
- Add real-time monitoring and visualization

---

## Authors

**Hemang**  
**Bhavya Soni**
