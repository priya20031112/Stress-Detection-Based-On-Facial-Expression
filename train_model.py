"""
Stress Detection Based on Facial Expression
Train CNN + DNN model on FER2013 dataset
Team: G Hari Priya, N Aasritha Devi, Shaik Asma, Shaik Zayan
Guide: Dr D Anusha
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import os

# ─── Configuration ────────────────────────────────────────────────────────────
IMG_SIZE    = 48        # FER2013 images are 48x48 grayscale
NUM_CLASSES = 7         # angry, disgust, fear, happy, sad, surprise, neutral
BATCH_SIZE  = 64
EPOCHS      = 50
MODEL_PATH  = "model/stress_model.h5"

EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# ─── Load FER2013 Dataset ─────────────────────────────────────────────────────
def load_fer2013(csv_path="fer2013.csv"):
    """Load and preprocess the FER2013 dataset from CSV."""
    data = pd.read_csv(csv_path)

    pixels_train = data[data['Usage'] == 'Training']['pixels'].tolist()
    labels_train = data[data['Usage'] == 'Training']['emotion'].tolist()

    pixels_val = data[data['Usage'] == 'PublicTest']['pixels'].tolist()
    labels_val = data[data['Usage'] == 'PublicTest']['emotion'].tolist()

    def parse(pixels, labels):
        X = np.array([
            np.fromstring(p, dtype=int, sep=' ').reshape(IMG_SIZE, IMG_SIZE, 1)
            for p in pixels
        ], dtype='float32') / 255.0
        y = to_categorical(labels, NUM_CLASSES)
        return X, y

    X_train, y_train = parse(pixels_train, labels_train)
    X_val,   y_val   = parse(pixels_val,   labels_val)

    print(f"Training samples : {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    return X_train, y_train, X_val, y_val


# ─── Build CNN + DNN Model ────────────────────────────────────────────────────
def build_model():
    """
    CNN feature extractor followed by a DNN classifier.
    CNN layers  → extract spatial facial features (edges, eyes, mouth, expressions)
    DNN layers  → learn higher-level emotional patterns → Softmax output
    """
    model = Sequential([
        # ── CNN Block 1 ──────────────────────────────────────────────────────
        Conv2D(32, (3, 3), activation='relu', padding='same',
               input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        Conv2D(32, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # ── CNN Block 2 ──────────────────────────────────────────────────────
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # ── CNN Block 3 ──────────────────────────────────────────────────────
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # ── Flatten → DNN ────────────────────────────────────────────────────
        Flatten(),

        # ── DNN Hidden Layer 1 ───────────────────────────────────────────────
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),

        # ── DNN Hidden Layer 2 ───────────────────────────────────────────────
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),

        # ── Output (Softmax) ─────────────────────────────────────────────────
        Dense(NUM_CLASSES, activation='softmax'),
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()
    return model


# ─── Train ────────────────────────────────────────────────────────────────────
def train():
    X_train, y_train, X_val, y_val = load_fer2013()

    # Data augmentation to improve generalisation
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
    )
    datagen.fit(X_train)

    model = build_model()
    os.makedirs("model", exist_ok=True)

    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1),
    ]

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    plot_history(history)
    print(f"\nModel saved to {MODEL_PATH}")


# ─── Plot Training History ────────────────────────────────────────────────────
def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history['accuracy'],     label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()

    axes[1].plot(history.history['loss'],     label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('model/training_history.png')
    plt.show()


if __name__ == '__main__':
    train()
