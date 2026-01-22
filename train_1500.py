import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint

# -----------------------------
# PARAMETERS (OPTIMIZED)
# -----------------------------
IMAGE_SIZE = (160, 160)      # ↓ smaller = faster
BATCH_SIZE = 64              # ↑ bigger batch = fewer steps
EPOCHS = 10
DATASET_PATH = "image_dataset"

# -----------------------------
# DATA LOADING (PARALLEL)
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

# -----------------------------
# CNN MODEL (LIGHTWEIGHT)
# -----------------------------
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(160,160,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# -----------------------------
# COMPILE MODEL
# -----------------------------
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# CHECKPOINT (RESUME SAFE)
# -----------------------------
checkpoint = ModelCheckpoint(
    "best_model.h5",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# -----------------------------
# TRAIN MODEL (FAST MODE)
# -----------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[checkpoint],
    workers=4,                 # parallel loading
    use_multiprocessing=True
)

# -----------------------------
# SAVE FINAL MODEL
# -----------------------------
model.save("deepfake_image_model_final.h5")

print("✅ Training completed faster and model saved!")
