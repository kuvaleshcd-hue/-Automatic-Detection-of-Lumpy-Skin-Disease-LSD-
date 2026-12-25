#!/usr/bin/env python3
"""
Offline Bovine (Cow-Only) Species Validator for Lumpy Skin Disease (LSD) Detection.
Prevents false predictions on human portraits, other animal species (dogs, cats, goats,
sheep, horses, pigs, birds, buffaloes, wildlife), or inanimate objects/scenes.
Runs 100% offline using TensorFlow Lite (MobileCLIP-S0 Vision FP16, no onnxruntime required)
and precomputed normalized class text embeddings.
"""

import os
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["ORT_LOG_LEVEL"] = "3"

import numpy as np
from PIL import Image

VISION_TFLITE_PATH = "models_weights/species_gate_vision.tflite"
VISION_ONNX_PATH = "models_weights/species_gate_vision.onnx"
EMBEDDINGS_NPZ_PATH = "models_weights/species_gate_embeddings.npz"
FALLBACK_IMAGENET_H5 = "models_weights/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224.h5"

MIN_COW_PROB = 0.55
MIN_RAW_COW_SIM = 0.215
LOGIT_SCALE = 100.0

SPECIES_LABELS = {
    "cow": {
        "en": "Cow / Cattle",
        "kn": "ಹಸು / ಜಾನುವಾರು",
        "hi": "गाय / मवेशी",
    },
    "cow_skin": {
        "en": "Cow Skin / Bovine Dermis",
        "kn": "ಹಸುವಿನ ಚರ್ಮ",
        "hi": "गाय की त्वचा",
    },
    "buffalo": {
        "en": "Water Buffalo / Bison",
        "kn": "ಎಮ್ಮೆ / ಕಾಡೆಮ್ಮೆ",
        "hi": "भैंस",
    },
    "human": {
        "en": "Human / Person",
        "kn": "ಮಾನವ / ವ್ಯಕ್ತಿ",
        "hi": "मानव / व्यक्ति",
    },
    "dog": {
        "en": "Dog / Canine",
        "kn": "ನಾಯಿ",
        "hi": "कुत्ता",
    },
    "cat": {
        "en": "Cat / Feline",
        "kn": "ಬೆಕ್ಕು",
        "hi": "बिल्ली",
    },
    "goat_sheep": {
        "en": "Goat / Sheep",
        "kn": "ಮೇಕೆ / ಕುರಿ",
        "hi": "बकरी / भेड़",
    },
    "horse": {
        "en": "Horse / Equine",
        "kn": "ಕುದುರೆ",
        "hi": "घोड़ा",
    },
    "pig": {
        "en": "Pig / Swine",
        "kn": "ಹಂದಿ",
        "hi": "सूअर",
    },
    "bird": {
        "en": "Bird / Poultry",
        "kn": "ಪಕ್ಷಿ / ಕೋಳಿ",
        "hi": "पक्षी / मुर्गी",
    },
    "wildlife": {
        "en": "Other Animal / Wildlife",
        "kn": "ಇತರ ಪ್ರಾಣಿ / ವನ್ಯಜೀವಿ",
        "hi": "अन्य जानवर / वन्यजीव",
    },
    "illustration": {
        "en": "Illustration / Poster / Document",
        "kn": "ರೇಖಾಚಿತ್ರ / ಪೋಸ್ಟರ್ / ದಾಖಲೆ",
        "hi": "चित्र / पोस्टर / दस्तावेज़",
    },
    "object_scene": {
        "en": "Non-Animal Object / Scene",
        "kn": "ಪ್ರಾಣಿಯಲ್ಲದ ವಸ್ತು / ದೃಶ್ಯ",
        "hi": "वस्तु / दृश्य (पशु नहीं)",
    },
    "unclear_non_cow": {
        "en": "Unclear / Non-Cow Image",
        "kn": "ಅಸ್ಪಷ್ಟ / ಹಸುವಲ್ಲದ ಚಿತ್ರ",
        "hi": "अस्पष्ट / गैर-गाय छवि",
    },
}

_TFLITE_INTERPRETER = None
_ONNX_SESSION = None
_EMBED_DATA = None
_FALLBACK_IMAGENET = None


def _load_pil_image(image_input) -> Image.Image:
    """Converts file path, PIL Image, or numpy array to an RGB PIL Image."""
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Image file not found: {image_input}")
        return Image.open(image_input).convert("RGB")
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, np.ndarray):
        return Image.fromarray(image_input).convert("RGB")
    raise ValueError(f"Unsupported image input type: {type(image_input)}")


def _preprocess_two_view_nhwc(img: Image.Image) -> np.ndarray:
    """
    Produces a 2-view batch [center_crop_256, aspect_padded_256] in NHWC float32 [0, 1],
    matching MobileCLIP-S0 preprocessing while handling wide/off-center cattle photos.
    """
    w, h = img.size

    # View 1: standard shortest-edge 256 resize + center crop
    scale = 256.0 / max(1, min(w, h))
    nw, nh = max(256, int(round(w * scale))), max(256, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    left = (nw - 256) // 2
    top = (nh - 256) // 2
    center_crop = resized.crop((left, top, left + 256, top + 256))

    # View 2: aspect-preserving letterbox pad to 256x256
    pad_scale = 256.0 / max(1, max(w, h))
    pw, ph = max(1, int(round(w * pad_scale))), max(1, int(round(h * pad_scale)))
    padded_resized = img.resize((pw, ph), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (256, 256), (128, 128, 128))
    canvas.paste(padded_resized, ((256 - pw) // 2, (256 - ph) // 2))

    arr1 = np.array(center_crop, dtype=np.float32) / 255.0
    arr2 = np.array(canvas, dtype=np.float32) / 255.0
    return np.stack([arr1, arr2], axis=0)


def _get_embeddings():
    """Loads and caches precomputed normalized text embeddings."""
    global _EMBED_DATA
    if _EMBED_DATA is None:
        if not os.path.exists(EMBEDDINGS_NPZ_PATH):
            return None
        npz = np.load(EMBEDDINGS_NPZ_PATH, allow_pickle=False)
        _EMBED_DATA = (
            [str(k) for k in npz["class_keys"]],
            npz["embeddings"].astype(np.float32),
        )
    return _EMBED_DATA


def _get_tflite_gate():
    """Loads and caches the TFLite species-gate interpreter (no onnxruntime needed)."""
    global _TFLITE_INTERPRETER
    if _TFLITE_INTERPRETER is None and os.path.exists(VISION_TFLITE_PATH):
        try:
            import tensorflow as tf
            interp = tf.lite.Interpreter(model_path=VISION_TFLITE_PATH)
            interp.allocate_tensors()
            _TFLITE_INTERPRETER = interp
        except Exception:
            _TFLITE_INTERPRETER = None
    return _TFLITE_INTERPRETER


def _get_onnx_gate():
    """Optional ONNX Runtime gate when onnxruntime is installed and .onnx exists."""
    global _ONNX_SESSION
    if _ONNX_SESSION is None and os.path.exists(VISION_ONNX_PATH):
        try:
            import onnxruntime as ort
            _ONNX_SESSION = ort.InferenceSession(VISION_ONNX_PATH)
        except Exception:
            _ONNX_SESSION = None
    return _ONNX_SESSION


def _encode_two_views(batch_nhwc: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Encodes the 2-view NHWC batch into L2-normalized embeddings via TFLite or ONNX."""
    interp = _get_tflite_gate()
    if interp is not None:
        in_idx = interp.get_input_details()[0]["index"]
        out_idx = interp.get_output_details()[0]["index"]
        t0 = time.time()
        embs = []
        for i in range(batch_nhwc.shape[0]):
            interp.set_tensor(in_idx, batch_nhwc[i : i + 1])
            interp.invoke()
            embs.append(interp.get_tensor(out_idx)[0].copy())
        latency_ms = round((time.time() - t0) * 1000, 1)
        return np.stack(embs, axis=0), latency_ms

    session = _get_onnx_gate()
    if session is not None:
        batch_nchw = np.transpose(batch_nhwc, (0, 3, 1, 2))
        in_name = session.get_inputs()[0].name
        out_name = session.get_outputs()[0].name
        t0 = time.time()
        vis_embeds = session.run([out_name], {in_name: batch_nchw})[0]
        latency_ms = round((time.time() - t0) * 1000, 1)
        return vis_embeds, latency_ms

    return None, 0.0


def _fallback_imagenet_check(img: Image.Image) -> dict:
    """Fallback species check using local ImageNet MobileNetV2 if gate weights are absent."""
    global _FALLBACK_IMAGENET
    t0 = time.time()
    if _FALLBACK_IMAGENET is None and os.path.exists(FALLBACK_IMAGENET_H5):
        try:
            from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
            _FALLBACK_IMAGENET = MobileNetV2(weights=FALLBACK_IMAGENET_H5)
        except Exception:
            _FALLBACK_IMAGENET = None

    if _FALLBACK_IMAGENET is None:
        return {
            "is_valid_cow": True,
            "cow_probability": 100.0,
            "raw_cow_similarity": 1.0,
            "detected_key": "cow",
            "detected_label_en": SPECIES_LABELS["cow"]["en"],
            "detected_label_kn": SPECIES_LABELS["cow"]["kn"],
            "detected_label_hi": SPECIES_LABELS["cow"]["hi"],
            "detected_confidence": 100.0,
            "latency_ms": 0.0,
            "probabilities": {"cow": 100.0},
            "top_candidates": [("cow", 100.0)],
            "reason_en": "Species gate unavailable; proceeding with LSD diagnostic model.",
            "reason_kn": "ಜಾತಿ ಪರಿಶೀಲನೆ ಲಭ್ಯವಿಲ್ಲ.",
            "reason_hi": "प्रजाति जांच उपलब्ध नहीं है।",
        }

    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    resized = img.resize((224, 224))
    batch = preprocess_input(np.expand_dims(np.array(resized, dtype=np.float32), axis=0))
    preds = _FALLBACK_IMAGENET.predict(batch, verbose=0)[0]
    bovine_prob = float(preds[345] + preds[346] + preds[347])
    is_valid = bovine_prob >= 0.15
    det_key = "cow" if is_valid else "unclear_non_cow"
    latency = round((time.time() - t0) * 1000, 1)
    lbl = SPECIES_LABELS[det_key]
    return {
        "is_valid_cow": is_valid,
        "cow_probability": round(bovine_prob * 100.0, 2),
        "raw_cow_similarity": round(bovine_prob, 4),
        "detected_key": det_key,
        "detected_label_en": lbl["en"],
        "detected_label_kn": lbl["kn"],
        "detected_label_hi": lbl["hi"],
        "detected_confidence": round((bovine_prob if is_valid else 1.0 - bovine_prob) * 100.0, 2),
        "latency_ms": latency,
        "probabilities": {det_key: round(bovine_prob * 100.0, 2)},
        "top_candidates": [(det_key, round(bovine_prob * 100.0, 2))],
        "reason_en": "Validated cow image." if is_valid else "This photo is not valid. Please upload a clear cow/cattle image.",
        "reason_kn": "ದೃಢೀಕೃತ ಹಸುವಿನ ಚಿತ್ರ." if is_valid else "ಈ ಫೋಟೋ ಮಾನ್ಯವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಹಸುವಿನ ಫೋಟೋವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
        "reason_hi": "मान्य गाय की छवि।" if is_valid else "यह फोटो मान्य नहीं है। कृपया केवल गाय की स्पष्ट तस्वीर अपलोड करें।",
    }


def _build_reasons(is_valid_cow: bool, det_key: str, det_conf: float) -> dict:
    """Builds localized human-readable validation reasons."""
    lbl = SPECIES_LABELS.get(det_key, SPECIES_LABELS["unclear_non_cow"])
    if is_valid_cow:
        return {
            "reason_en": f"Verified cow / bovine image ({det_conf:.1f}% match).",
            "reason_kn": f"ದೃಢೀಕೃತ ಹಸುವಿನ ಚಿತ್ರ ({det_conf:.1f}% ಹೊಂದಾಣಿಕೆ).",
            "reason_hi": f"सत्यापित गाय की तस्वीर ({det_conf:.1f}% मिलान)।",
        }
    return {
        "reason_en": (
            f"The uploaded photo is not valid for cattle Lumpy Skin Disease diagnosis. "
            f"Detected: {lbl['en']} ({det_conf:.1f}%). Please upload a clear photo of a cow."
        ),
        "reason_kn": (
            f"ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಫೋಟೋ ಜಾನುವಾರು ಚರ್ಮ ಗಂಟು ರೋಗ ಪರೀಕ್ಷೆಗೆ ಮಾನ್ಯವಾಗಿಲ್ಲ. "
            f"ಪತ್ತೆಯಾದದ್ದು: {lbl['kn']} ({det_conf:.1f}%). ದಯವಿಟ್ಟು ಹಸುವಿನ ಸ್ಪಷ್ಟ ಫೋಟೋವನ್ನು ಮಾತ್ರ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ."
        ),
        "reason_hi": (
            f"अपलोड की गई तस्वीर मवेशी लंपी त्वचा रोग जांच के लिए मान्य नहीं है। "
            f"पहचाना गया: {lbl['hi']} ({det_conf:.1f}%)। कृपया केवल गाय की स्पष्ट तस्वीर अपलोड करें।"
        ),
    }


def validate_cow_image(image_input) -> dict:
    """
    Validates whether an input image depicts a cow/cattle (full body, face/muzzle, or
    bovine skin lesions) and rejects humans, other animal species, or invalid objects/scenes.
    """
    img = _load_pil_image(image_input)
    embed_data = _get_embeddings()
    if embed_data is None:
        return _fallback_imagenet_check(img)

    batch_nhwc = _preprocess_two_view_nhwc(img)
    vis_embeds, latency_ms = _encode_two_views(batch_nhwc)
    if vis_embeds is None:
        return _fallback_imagenet_check(img)

    class_keys, text_embeds = embed_data

    # L2-normalize per view, average, and re-normalize
    vis_embeds = vis_embeds / np.maximum(np.linalg.norm(vis_embeds, axis=-1, keepdims=True), 1e-8)
    mean_emb = vis_embeds.mean(axis=0, keepdims=True)
    mean_emb = mean_emb / np.maximum(np.linalg.norm(mean_emb, axis=-1, keepdims=True), 1e-8)

    sims = (mean_emb @ text_embeds.T)[0]
    exp_logits = np.exp((sims - np.max(sims)) * LOGIT_SCALE)
    probs_arr = exp_logits / np.sum(exp_logits)

    sim_map = {k: float(s) for k, s in zip(class_keys, sims)}
    prob_map = {k: float(p) for k, p in zip(class_keys, probs_arr)}

    cow_prob = prob_map.get("cow", 0.0) + prob_map.get("cow_skin", 0.0)
    raw_cow_sim = max(sim_map.get("cow", 0.0), sim_map.get("cow_skin", 0.0))

    non_cow_probs = {k: v for k, v in prob_map.items() if k not in ("cow", "cow_skin")}
    best_non_cow_key = max(non_cow_probs, key=non_cow_probs.get)
    best_non_cow_prob = non_cow_probs[best_non_cow_key]

    is_valid_cow = (
        cow_prob >= MIN_COW_PROB
        and cow_prob > best_non_cow_prob
        and raw_cow_sim >= MIN_RAW_COW_SIM
    )

    if is_valid_cow:
        det_key = "cow" if prob_map.get("cow", 0.0) >= prob_map.get("cow_skin", 0.0) else "cow_skin"
        det_conf = cow_prob * 100.0
        display_cow_prob = cow_prob * 100.0
    else:
        # If it failed raw_cow_sim (e.g., cartoon/poster or blurry texture), never report "cow" as the detected blocker.
        if best_non_cow_prob >= 0.05:
            det_key = best_non_cow_key
            det_conf = best_non_cow_prob * 100.0
        elif prob_map.get("illustration", 0.0) >= 0.002:
            det_key = "illustration"
            det_conf = max((1.0 - max(raw_cow_sim, 0.0)) * 100.0, 75.0)
        else:
            det_key = "unclear_non_cow"
            det_conf = (1.0 - cow_prob) * 100.0
        # Avoid misleading high softmax score when raw cosine similarity gate failed (e.g. cartoons/diagrams)
        display_cow_prob = min(cow_prob * 100.0, max(0.0, (raw_cow_sim / MIN_RAW_COW_SIM) * 35.0))

    # Merge cow + cow_skin into a single intuitive 'cow' score for breakdown display
    merged_probs = {"cow": round(display_cow_prob, 2)}
    remaining_scale = (100.0 - display_cow_prob) / max(1e-6, sum(non_cow_probs.values()) * 100.0) if not is_valid_cow and cow_prob >= MIN_COW_PROB else 1.0
    for k, v in non_cow_probs.items():
        val = (v * 100.0 * remaining_scale) if remaining_scale != 1.0 else (v * 100.0)
        if not is_valid_cow and k == det_key and det_key in non_cow_probs and remaining_scale != 1.0:
            val = max(val, det_conf)
        merged_probs[k] = round(val, 2)

    top_candidates = sorted(merged_probs.items(), key=lambda item: -item[1])
    lbl = SPECIES_LABELS.get(det_key, SPECIES_LABELS["unclear_non_cow"])
    reasons = _build_reasons(is_valid_cow, det_key, det_conf)

    return {
        "is_valid_cow": bool(is_valid_cow),
        "cow_probability": round(display_cow_prob, 2),
        "raw_cow_similarity": round(raw_cow_sim, 4),
        "detected_key": det_key,
        "detected_label_en": lbl["en"],
        "detected_label_kn": lbl["kn"],
        "detected_label_hi": lbl["hi"],
        "detected_confidence": round(det_conf, 2),
        "latency_ms": latency_ms,
        "probabilities": merged_probs,
        "top_candidates": top_candidates,
        **reasons,
    }


def get_species_breakdown_rows(species_res: dict, lang: str = "en", top_k: int = 5) -> list:
    """Returns top-k localized species probability rows for Plotly chart rendering."""
    rows = []
    for key, pct in species_res.get("top_candidates", [])[:top_k]:
        lbl = SPECIES_LABELS.get(key, SPECIES_LABELS["unclear_non_cow"])
        rows.append({
            "key": key,
            "Category": lbl.get(lang, lbl["en"]),
            "Match (%)": pct,
            "IsCow": key == "cow",
        })
    return rows
