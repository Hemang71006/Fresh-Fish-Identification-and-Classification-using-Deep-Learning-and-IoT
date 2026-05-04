import os
import numpy as np
import csv
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model('optimized_fish_classifier_mobilenetv2.keras')

# Class labels (same as training)
class_indices = {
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

# Test image folder
test_dir = 'test_images'
image_size = (224, 224)

# Store predictions
predictions_list = []

# Loop through images
for filename in os.listdir(test_dir):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(test_dir, filename)
        img = image.load_img(img_path, target_size=image_size)
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        prediction = model.predict(img_array)
        class_index = np.argmax(prediction[0])
        class_name = class_indices[class_index]
        confidence = float(np.max(prediction[0]))

        # Show image
        plt.imshow(img)
        plt.title(f"{filename} → {class_name}")
        plt.axis('off')
        plt.show()

        # Save prediction
        predictions_list.append([filename, class_name, round(confidence, 4)])

# Save all predictions to CSV
csv_path = "predictions.csv"
with open(csv_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Image", "Predicted Class", "Confidence"])
    writer.writerows(predictions_list)

print(f"\n✅ All predictions saved to: {csv_path}")



