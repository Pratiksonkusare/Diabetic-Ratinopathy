"""
label_image.py

Loads the trained Keras diabetic retinopathy model (model 2: EfficientNetB0,
fine-tuned, AdamW, 81% test accuracy) and runs a prediction on a single
image, applying the SAME preprocessing (circle_crop) used during training.
"""

import os
import cv2
import numpy as np
from tensorflow.keras import Input
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

# ---- Config ----
# Loading weights-only (not the full saved model) to avoid Keras version
# mismatches between the Colab environment the model was trained in and
# the local environment running this app.
WEIGHTS_PATH = "model2_weights.weights.h5"
IMG_SIZE = 224

CLASS_NAMES = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative"
}

_model = None


def build_model():
    """Rebuild the exact architecture used during training (model 2:
    EfficientNetB0 base, 256->128 dense head, fine-tuned top layers)."""
    inputs = Input(shape=(224, 224, 3))
    base_model = EfficientNetB0(input_shape=(224, 224, 3), include_top=False, weights=None)
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.2)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(5, activation="softmax")(x)
    return Model(inputs, outputs)


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(WEIGHTS_PATH):
            raise FileNotFoundError(
                f"Weights file not found at '{WEIGHTS_PATH}'. "
                f"Place the trained weights alongside this script."
            )
        _model = build_model()
        _model.load_weights(WEIGHTS_PATH)
    return _model


def crop_image_from_gray(img, tol=7):
    """Crop away the black background, keeping only the region with real content."""
    if img.ndim == 2:
        mask = img > tol
        return img[np.ix_(mask.any(1), mask.any(0))]

    elif img.ndim == 3:
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mask = gray_img > tol

        check_shape = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))].shape[0]
        if check_shape == 0:
            return img
        else:
            img1 = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))]
            img2 = img[:, :, 1][np.ix_(mask.any(1), mask.any(0))]
            img3 = img[:, :, 2][np.ix_(mask.any(1), mask.any(0))]
            img = np.stack([img1, img2, img3], axis=-1)
        return img


def circle_crop(img_path, sigmaX=30, img_size=IMG_SIZE):
    """Load an image, crop to the retina circle, resize, and correct lighting.

    Must match training preprocessing exactly.
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    img = crop_image_from_gray(img)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))

    height, width, _ = img.shape
    x, y = int(width / 2), int(height / 2)
    r = np.amin((x, y))

    circle_mask = np.zeros((height, width), np.uint8)
    cv2.circle(circle_mask, (x, y), int(r), 1, thickness=-1)
    img = cv2.bitwise_and(img, img, mask=circle_mask)

    img = crop_image_from_gray(img)
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), sigmaX), -4, 128)
    return img


def main(image_path):
    """
    Preprocess -> predict -> return (label, confidence, all_class_probabilities).
    """
    model = get_model()

    processed = circle_crop(image_path)

    batch = np.expand_dims(processed, axis=0).astype(np.float32)
    batch = preprocess_input(batch)

    preds = model.predict(batch, verbose=0)[0]
    predicted_class = int(np.argmax(preds))
    confidence = float(preds[predicted_class])

    all_probs = {CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(preds)}

    return CLASS_NAMES[predicted_class], confidence, all_probs


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    label, confidence, all_probs = main(args.image)
    print(f"Prediction: {label} ({confidence:.2%})")
    print(all_probs)
