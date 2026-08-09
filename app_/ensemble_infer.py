"""
ensemble_infer.py

Runs inference through all three models trained in ../03_ensemble_training.ipynb
(EfficientNetB0, EfficientNetB3, ConvNeXtTiny) and combines their predictions
using the strategy + weights recorded in models/ensemble_config.json.

Design choice: Grad-CAM (in gradcam.py) is only computed on the EfficientNetB0
model, since it's the one already wired up with layer-name-specific heatmap
logic. The *diagnosis and confidence* shown to the user come from the full
3-model ensemble; the heatmap is presented as "what the base model looked at"
rather than an ensemble-wide attention map. This is called out explicitly so
it's not accidentally overstated as more than it is.

If the ensemble artifacts (weights + config produced by the training
notebook) haven't been copied into models/ yet, every public function here
raises EnsembleNotAvailable so callers (app.py / gradcam.py) can fall back to
the single-model path instead of crashing.
"""

import json
import os

import numpy as np
from tensorflow.keras import Input
from tensorflow.keras.applications import ConvNeXtTiny, EfficientNetB0, EfficientNetB3
from tensorflow.keras.applications.convnext import preprocess_input as convnext_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model

import label_image  # reuses circle_crop preprocessing + CLASS_NAMES + IMG_SIZE

CLASS_NAMES = label_image.CLASS_NAMES
IMG_SIZE = label_image.IMG_SIZE

MODELS_DIR = "models"
CONFIG_PATH = os.path.join(MODELS_DIR, "ensemble_config.json")
STACKER_PATH = os.path.join(MODELS_DIR, "stacker.joblib")
WEIGHT_PATHS = {
    "b0": os.path.join(MODELS_DIR, "b0_weights.weights.h5"),
    "b3": os.path.join(MODELS_DIR, "b3_weights.weights.h5"),
    "convnext": os.path.join(MODELS_DIR, "convnext_weights.weights.h5"),
}
PREPROCESS_FNS = {
    "b0": effnet_preprocess,
    "b3": effnet_preprocess,
    "convnext": convnext_preprocess,
}
DISPLAY_NAMES = {
    "b0": "EfficientNetB0",
    "b3": "EfficientNetB3",
    "convnext": "ConvNeXtTiny",
}


class EnsembleNotAvailable(Exception):
    """Raised when models/ doesn't yet contain the weights + config produced
    by 03_ensemble_training.ipynb."""


def _build_head(base_model, inputs):
    """Same 256->128 dense head used for every backbone in the training
    notebook, so load_weights() lines up topologically."""
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.2)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(5, activation="softmax")(x)
    return Model(inputs, outputs)


def _build_b0():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    base = EfficientNetB0(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    return _build_head(base, inputs)


def _build_b3():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    base = EfficientNetB3(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    return _build_head(base, inputs)


def _build_convnext():
    inputs = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    base = ConvNeXtTiny(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=None)
    return _build_head(base, inputs)


_BUILDERS = {"b0": _build_b0, "b3": _build_b3, "convnext": _build_convnext}

_models = {}
_config = None
_stacker = None


def _ensure_loaded():
    global _config, _stacker

    if _config is not None:
        return

    missing = [p for p in list(WEIGHT_PATHS.values()) + [CONFIG_PATH] if not os.path.exists(p)]
    if missing:
        raise EnsembleNotAvailable(
            "Ensemble artifacts not found: " + ", ".join(missing) + ". "
            "Run 03_ensemble_training.ipynb (in the project root) and copy its "
            "output files (b0_weights.weights.h5, b3_weights.weights.h5, "
            "convnext_weights.weights.h5, ensemble_config.json[, stacker.joblib]) "
            "into app_/models/."
        )

    with open(CONFIG_PATH) as f:
        _config = json.load(f)

    for name in _config["model_order"]:
        model = _BUILDERS[name]()
        model.load_weights(WEIGHT_PATHS[name])
        _models[name] = model

    if _config["strategy"] == "stacking":
        if not os.path.exists(STACKER_PATH):
            raise EnsembleNotAvailable(f"strategy is 'stacking' but {STACKER_PATH} is missing.")
        import joblib
        _stacker = joblib.load(STACKER_PATH)


def is_available():
    """Cheap check callers can use before deciding which code path to take."""
    try:
        _ensure_loaded()
        return True
    except EnsembleNotAvailable:
        return False


def get_b0_model():
    """Expose the loaded B0 model so gradcam.py can compute its heatmap on
    the exact same weights used in the ensemble, without loading a second
    copy via label_image.get_model()."""
    _ensure_loaded()
    return _models["b0"]


def predict_ensemble(image_path):
    """Preprocess -> run all 3 models -> combine per ensemble_config.json.

    Returns a dict with the combined label/confidence/probabilities, plus a
    'per_model' breakdown (each backbone's own vote + confidence) so the UI
    can show model-by-model agreement, and the reported held-out test
    accuracy/QWK for context.
    """
    _ensure_loaded()

    original = label_image.circle_crop(image_path)

    per_model_probs = {}
    per_model_result = {}
    for name, model in _models.items():
        batch = np.expand_dims(original, axis=0).astype(np.float32)
        batch = PREPROCESS_FNS[name](batch)
        probs = model.predict(batch, verbose=0)[0]
        per_model_probs[name] = probs

        pred_idx = int(np.argmax(probs))
        per_model_result[name] = {
            "model": DISPLAY_NAMES.get(name, name),
            "label": CLASS_NAMES[pred_idx],
            "confidence": round(float(probs[pred_idx]), 4),
        }

    order = _config["model_order"]
    stack = np.stack([per_model_probs[n] for n in order], axis=0)

    if _config["strategy"] == "stacking":
        meta_x = np.concatenate([per_model_probs[n] for n in order]).reshape(1, -1)
        ensemble_probs = _stacker.predict_proba(meta_x)[0]
    else:
        weights = np.array(_config["weights"], dtype=np.float32)
        ensemble_probs = np.tensordot(weights, stack, axes=(0, 0))

    pred_idx = int(np.argmax(ensemble_probs))
    confidence = float(ensemble_probs[pred_idx])
    all_probs = {CLASS_NAMES[i]: round(float(p), 4) for i, p in enumerate(ensemble_probs)}

    return {
        "label": CLASS_NAMES[pred_idx],
        "confidence": round(confidence, 4),
        "probabilities": all_probs,
        "per_model": per_model_result,
        "strategy": _config["strategy"],
        "reported_test_accuracy": _config.get("test_accuracy"),
        "reported_test_qwk": _config.get("test_qwk"),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    result = predict_ensemble(args.image)
    print(json.dumps(result, indent=2))
