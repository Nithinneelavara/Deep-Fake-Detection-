import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import Xception
from tensorflow.keras import layers, models, optimizers

# Path to dataset
DATASET_PATH = "real-vs-fake"

# Image size and batch size
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15

# Directories
train_dir = os.path.join(DATASET_PATH, "train")
valid_dir = os.path.join(DATASET_PATH, "valid")
test_dir  = os.path.join(DATASET_PATH, "test")

# ✅ Data generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True
)

valid_test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary'
)

valid_data = valid_test_datagen.flow_from_directory(
    valid_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary'
)

test_data = valid_test_datagen.flow_from_directory(
    test_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='binary', shuffle=False
)

# ✅ Load pretrained Xception base
base_model = Xception(weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
base_model.trainable = False  # freeze base

# ✅ Add custom classification head
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid")  # binary classification
])

model.compile(optimizer=optimizers.Adam(learning_rate=0.0001),
              loss="binary_crossentropy",
              metrics=["accuracy"])

model.summary()

# ✅ Train model
history = model.fit(train_data, validation_data=valid_data, epochs=EPOCHS)

# ✅ Evaluate on test set
loss, acc = model.evaluate(test_data)
print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")

# ✅ Save model and metadata for Flask
os.makedirs("../backend/model", exist_ok=True)

# Save accuracy
with open("../backend/model/accuracy.txt", "w") as f:
    f.write(f"{acc*100:.2f}")

# Save trained model
model.save("../backend/model/deepfake_model.h5")
print("✅ Model saved at backend/model/deepfake_model.h5")

# ✅ Save class indices (important for correct prediction mapping)
with open("../backend/model/class_indices.json", "w") as f:
    json.dump(train_data.class_indices, f)
print("✅ Class indices saved at backend/model/class_indices.json")
