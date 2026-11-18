import os
import glob
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras import layers, models, optimizers

print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version: {keras.__version__}")

# Set seeds
np.random.seed(42)
tf.random.set_seed(42)

IMG_SIZE = (224, 224)
BATCH_SIZE = 8

# Collect image paths
lsd_paths = glob.glob("training_data/LUMPY_SKIN/*.jpg")
normal_paths = glob.glob("training_data/NORMAL_SKIN/*.jpg")

print(f"Found {len(lsd_paths)} LUMPY SKIN images")
print(f"Found {len(normal_paths)} NORMAL SKIN images")

# Generate augmented training batches
def augment_image(img):
    # Random horizontal flip
    if np.random.rand() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    # Random crop / zoom
    if np.random.rand() > 0.4:
        w, h = img.size
        crop_factor = np.random.uniform(0.75, 0.95)
        cw, ch = int(w * crop_factor), int(h * crop_factor)
        x1 = np.random.randint(0, w - cw)
        y1 = np.random.randint(0, h - ch)
        img = img.crop((x1, y1, x1 + cw, y1 + ch))
    # Random rotate
    if np.random.rand() > 0.5:
        angle = np.random.uniform(-20, 20)
        img = img.rotate(angle)
    return img

X_train, y_train = [], []

# Create 20 augmented variations per image
AUG_PER_IMAGE = 20

for p in lsd_paths:
    try:
        raw = Image.open(p).convert("RGB")
        # Original
        X_train.append(np.array(raw.resize(IMG_SIZE), dtype=np.float32))
        y_train.append([1.0, 0.0]) # Class 0: Lumpy Skin
        for _ in range(AUG_PER_IMAGE):
            aug = augment_image(raw).resize(IMG_SIZE)
            X_train.append(np.array(aug, dtype=np.float32))
            y_train.append([1.0, 0.0])
    except Exception as e:
        print(f"Error reading {p}: {e}")

for p in normal_paths:
    try:
        raw = Image.open(p).convert("RGB")
        X_train.append(np.array(raw.resize(IMG_SIZE), dtype=np.float32))
        y_train.append([0.0, 1.0]) # Class 1: Normal Skin
        for _ in range(AUG_PER_IMAGE):
            aug = augment_image(raw).resize(IMG_SIZE)
            X_train.append(np.array(aug, dtype=np.float32))
            y_train.append([0.0, 1.0])
    except Exception as e:
        print(f"Error reading {p}: {e}")

X_train = np.array(X_train, dtype=np.float32)
y_train = np.array(y_train, dtype=np.float32)

# Shuffle
indices = np.arange(len(X_train))
np.random.shuffle(indices)
X_train = X_train[indices]
y_train = y_train[indices]

print(f"Total augmented dataset: {len(X_train)} samples")
X_train = preprocess_input(X_train)

# Build Model with MobileNetV2 backbone
base_weights = "models_weights/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights=base_weights
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(2, activation='softmax')
])

model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training classification head...")
history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=12,
    verbose=1
)

# Fine-tune the top layers of MobileNetV2
print("Fine-tuning top 20 layers of MobileNetV2...")
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=5,
    verbose=1
)

# Save the trained model
os.makedirs("models_weights", exist_ok=True)
save_path = "models_weights/trained_lsd_mobilenetv2.keras"
model.save(save_path)
print(f"Model saved successfully to {save_path}!")

# Test on validation images
test_samples = [
    ("/Users/kuvalesh/.gemini/antigravity/brain/4901ddd8-f335-4da1-933d-073dd045ffa2/.user_uploaded/media_1794978959830_d5eb0447.jpg", "User Cow 1 (Severe Head LSD)"),
    ("/Users/kuvalesh/.gemini/antigravity/brain/4901ddd8-f335-4da1-933d-073dd045ffa2/.user_uploaded/media_1794978982541_b674c458.jpg", "User Cow 2 (Severe Body LSD)"),
    ("test_user_cow.jpg", "User Cow 3 (Healthy Holstein Cow)"),
    ("assets/Lumpy-Skin-Disease.jpg", "Asset LSD Reference"),
    ("assets/Normal-Skin-Sample.jpg", "Asset Normal Control")
]

print("\n" + "=" * 60)
print("TESTING TRAINED DEEP LEARNING MODEL ON ALL CASES:")
print("=" * 60)

for path, desc in test_samples:
    img = Image.open(path).convert("RGB").resize(IMG_SIZE)
    x = np.expand_dims(np.array(img, dtype=np.float32), 0)
    x = preprocess_input(x)
    preds = model.predict(x, verbose=0)[0]
    lsd_p, norm_p = float(preds[0]), float(preds[1])
    verdict = "⚠️ POSITIVE FOR LSD" if lsd_p >= 0.5 else "✅ NORMAL / HEALTHY"
    print(f"{desc}:")
    print(f"  Prediction : {verdict}")
    print(f"  LSD Prob   : {lsd_p*100:.2f}% | Normal Prob: {norm_p*100:.2f}%\n")
