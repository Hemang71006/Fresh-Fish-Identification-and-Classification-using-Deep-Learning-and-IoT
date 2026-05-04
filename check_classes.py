import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

data_dir = "archive/Fish_Dataset"

datagen = ImageDataGenerator(rescale=1./255)

train_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

print("Class Indices (mapping):", train_generator.class_indices)
