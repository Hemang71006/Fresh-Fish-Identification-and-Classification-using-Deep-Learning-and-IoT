import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os
import matplotlib.pyplot as plt

# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30
CLASS_NAMES = ['Fresh', 'Semi Fresh', 'Spoiled']  # Must match folder names exactly
DATA_DIR = "freshness_archive/Freshness Fish Dataset"  # Path to your dataset

# Verify dataset structure
for class_name in CLASS_NAMES:
    class_dir = os.path.join(DATA_DIR, class_name)
    if not os.path.exists(class_dir):
        raise FileNotFoundError(f"Directory not found: {class_dir}")
    num_images = len(os.listdir(class_dir))
    print(f"{class_name}: {num_images} images")

# Create separate train and validation directories (temporary)
os.makedirs('temp_train', exist_ok=True)
os.makedirs('temp_val', exist_ok=True)
for class_name in CLASS_NAMES:
    os.makedirs(f'temp_train/{class_name}', exist_ok=True)
    os.makedirs(f'temp_val/{class_name}', exist_ok=True)
    
    # Manually split 80/20
    images = os.listdir(os.path.join(DATA_DIR, class_name))
    split_idx = int(0.8 * len(images))
    
    # Copy to train
    for img in images[:split_idx]:
        src = os.path.join(DATA_DIR, class_name, img)
        dst = os.path.join('temp_train', class_name, img)
        if not os.path.exists(dst):  # Skip if already copied
            os.link(src, dst)  # Creates hard link (faster than copy)
    
    # Copy to validation
    for img in images[split_idx:]:
        src = os.path.join(DATA_DIR, class_name, img)
        dst = os.path.join('temp_val', class_name, img)
        if not os.path.exists(dst):
            os.link(src, dst)

# Data generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='reflect'
)

val_datagen = ImageDataGenerator(rescale=1./255)

# Training data
train_generator = train_datagen.flow_from_directory(
    'temp_train',
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Validation data
val_generator = val_datagen.flow_from_directory(
    'temp_val',
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

print(f"\nTraining samples: {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")

# Model architecture
model = Sequential([
    EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(*IMAGE_SIZE, 3),
        pooling='avg'
    ),
    Dropout(0.5),
    Dense(256, activation='relu'),
    Dense(3, activation='softmax')
])

model.layers[0].trainable = False  # Freeze base model

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True),
    ModelCheckpoint('best_model.h5', save_best_only=True)
]

# Training
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    validation_data=val_generator,
    validation_steps=val_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Clean up temporary directories
import shutil
shutil.rmtree('temp_train')
shutil.rmtree('temp_val')

# Plot and save results
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Loss')
plt.legend()
plt.savefig('training_history.png')
plt.show()

model.save('fish_freshness_model.h5')
print("Training complete! Model saved.")