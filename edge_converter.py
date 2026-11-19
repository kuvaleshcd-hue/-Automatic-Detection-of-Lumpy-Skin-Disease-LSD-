#!/usr/bin/env python3
"""
Model Compression & Edge Export Engine for Lumpy Skin Disease (LSD) Detection
Converts trained Keras MobileNetV2 into:
  1. Standard Float32 TensorFlow Lite (.tflite)
  2. Dynamic-Range INT8 Quantized TensorFlow Lite (.tflite) - High compression for rural edge devices
  3. ONNX Model (.onnx) - Cross-platform runtime for mobile, web, and IoT
"""

import os
import sys
import time
import tempfile
import numpy as np
from PIL import Image

def convert_keras_to_tflite(
    keras_model_path="models_weights/trained_lsd_mobilenetv2.keras",
    output_f32_path="models_weights/lsd_mobilenetv2.tflite",
    output_quant_path="models_weights/lsd_mobilenetv2_quantized.tflite"
):
    """Converts Keras model to Float32 and INT8 Quantized TFLite."""
    import tensorflow as tf
    from tensorflow import keras

    if not os.path.exists(keras_model_path):
        raise FileNotFoundError(f"Keras model not found at: {keras_model_path}")

    print(f"Loading Keras model from {keras_model_path}...")
    model = keras.models.load_model(keras_model_path)
    os.makedirs(os.path.dirname(output_f32_path), exist_ok=True)

    # 1. Convert to Standard Float32 TFLite
    print("Generating Float32 TensorFlow Lite model...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_f32 = converter.convert()
    with open(output_f32_path, "wb") as f:
        f.write(tflite_f32)
    f32_size = os.path.getsize(output_f32_path) / (1024 * 1024)
    print(f"  ✓ Float32 TFLite saved: {output_f32_path} ({f32_size:.2f} MB)")

    # 2. Convert to INT8 Dynamic-Range Quantized TFLite
    print("Generating INT8 Dynamic-Range Quantized TensorFlow Lite model...")
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_quant = converter.convert()
    with open(output_quant_path, "wb") as f:
        f.write(tflite_quant)
    quant_size = os.path.getsize(output_quant_path) / (1024 * 1024)
    print(f"  ✓ INT8 Quantized TFLite saved: {output_quant_path} ({quant_size:.2f} MB)")

    return output_f32_path, output_quant_path

def convert_keras_to_onnx(
    keras_model_path="models_weights/trained_lsd_mobilenetv2.keras",
    output_onnx_path="models_weights/lsd_mobilenetv2.onnx",
    opset=17
):
    """Converts Keras model to ONNX via temporary SavedModel export."""
    from tensorflow import keras

    if not os.path.exists(keras_model_path):
        raise FileNotFoundError(f"Keras model not found at: {keras_model_path}")

    print(f"Loading Keras model from {keras_model_path} for ONNX export...")
    model = keras.models.load_model(keras_model_path)
    os.makedirs(os.path.dirname(output_onnx_path), exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        saved_model_path = os.path.join(tmpdir, "saved_model")
        print(f"Exporting temporary SavedModel bundle to {saved_model_path}...")
        model.export(saved_model_path)

        cmd = (
            f"{sys.executable} -m tf2onnx.convert "
            f"--saved-model \"{saved_model_path}\" "
            f"--output \"{output_onnx_path}\" "
            f"--opset {opset}"
        )
        print("Invoking tf2onnx conversion pipeline...")
        exit_code = os.system(cmd)
        if exit_code != 0:
            raise RuntimeError(f"tf2onnx conversion failed with exit code: {exit_code}")

    onnx_size = os.path.getsize(output_onnx_path) / (1024 * 1024)
    print(f"  ✓ ONNX model saved: {output_onnx_path} ({onnx_size:.2f} MB)")
    return output_onnx_path

def benchmark_edge_models(sample_image="assets/Lumpy-Skin-Disease.jpg"):
    """Benchmarks inference latency and file size across all model formats."""
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    raw_img = Image.open(sample_image).convert("RGB").resize((224, 224))
    batch = np.expand_dims(np.array(raw_img, dtype=np.float32), axis=0)
    batch = preprocess_input(batch)

    results = []

    # 1. Keras model
    keras_path = "models_weights/trained_lsd_mobilenetv2.keras"
    if os.path.exists(keras_path):
        from tensorflow import keras
        k_model = keras.models.load_model(keras_path)
        # Warmup
        _ = k_model.predict(batch, verbose=0)
        times = []
        for _ in range(5):
            t0 = time.time()
            kp = k_model.predict(batch, verbose=0)[0]
            times.append((time.time() - t0) * 1000)
        results.append({
            "format": "TensorFlow Keras (Original)",
            "file": os.path.basename(keras_path),
            "size_mb": round(os.path.getsize(keras_path) / (1024 * 1024), 2),
            "compression_ratio": "1.0x (Baseline)",
            "latency_ms": round(float(np.mean(times)), 1),
            "lsd_prob": round(float(kp[0]), 4),
            "normal_prob": round(float(kp[1]), 4),
            "target": "Cloud Servers / Workstations",
            "offline_ready": False
        })

    # 2. TFLite Float32
    f32_path = "models_weights/lsd_mobilenetv2.tflite"
    if os.path.exists(f32_path):
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=f32_path)
        interp.allocate_tensors()
        in_idx = interp.get_input_details()[0]["index"]
        out_idx = interp.get_output_details()[0]["index"]
        times = []
        for _ in range(5):
            t0 = time.time()
            interp.set_tensor(in_idx, batch)
            interp.invoke()
            tp = interp.get_tensor(out_idx)[0]
            times.append((time.time() - t0) * 1000)
        k_size = results[0]["size_mb"] if results else 22.0
        size = round(os.path.getsize(f32_path) / (1024 * 1024), 2)
        comp = f"{round((1 - size / k_size) * 100, 1)}% reduction ({round(k_size / size, 1)}x)"
        results.append({
            "format": "TensorFlow Lite (Float32)",
            "file": os.path.basename(f32_path),
            "size_mb": size,
            "compression_ratio": comp,
            "latency_ms": round(float(np.mean(times)), 1),
            "lsd_prob": round(float(tp[0]), 4),
            "normal_prob": round(float(tp[1]), 4),
            "target": "Mid-tier Mobile / Edge Linux",
            "offline_ready": True
        })

    # 3. TFLite INT8 Quantized
    quant_path = "models_weights/lsd_mobilenetv2_quantized.tflite"
    if os.path.exists(quant_path):
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=quant_path)
        interp.allocate_tensors()
        in_idx = interp.get_input_details()[0]["index"]
        out_idx = interp.get_output_details()[0]["index"]
        times = []
        for _ in range(5):
            t0 = time.time()
            interp.set_tensor(in_idx, batch)
            interp.invoke()
            qp = interp.get_tensor(out_idx)[0]
            times.append((time.time() - t0) * 1000)
        k_size = results[0]["size_mb"] if results else 22.0
        size = round(os.path.getsize(quant_path) / (1024 * 1024), 2)
        comp = f"{round((1 - size / k_size) * 100, 1)}% reduction ({round(k_size / size, 1)}x)"
        results.append({
            "format": "TensorFlow Lite (INT8 Quantized)",
            "file": os.path.basename(quant_path),
            "size_mb": size,
            "compression_ratio": comp,
            "latency_ms": round(float(np.mean(times)), 1),
            "lsd_prob": round(float(qp[0]), 4),
            "normal_prob": round(float(qp[1]), 4),
            "target": "Rural Low-Cost Phones, Raspberry Pi, IoT",
            "offline_ready": True
        })

    # 4. ONNX Runtime
    onnx_path = "models_weights/lsd_mobilenetv2.onnx"
    if os.path.exists(onnx_path):
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path)
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        times = []
        for _ in range(5):
            t0 = time.time()
            op = sess.run([out_name], {in_name: batch})[0][0]
            times.append((time.time() - t0) * 1000)
        k_size = results[0]["size_mb"] if results else 22.0
        size = round(os.path.getsize(onnx_path) / (1024 * 1024), 2)
        comp = f"{round((1 - size / k_size) * 100, 1)}% reduction ({round(k_size / size, 1)}x)"
        results.append({
            "format": "ONNX Runtime (Cross-Platform)",
            "file": os.path.basename(onnx_path),
            "size_mb": size,
            "compression_ratio": comp,
            "latency_ms": round(float(np.mean(times)), 1),
            "lsd_prob": round(float(op[0]), 4),
            "normal_prob": round(float(op[1]), 4),
            "target": "Cross-Platform: Windows, macOS, iOS, Web",
            "offline_ready": True
        })

    return results

if __name__ == "__main__":
    print("=" * 60)
    print("Edge Model Compression & Export Pipeline")
    print("=" * 60)

    # Run conversions
    convert_keras_to_tflite()
    convert_keras_to_onnx()

    print("\n" + "=" * 60)
    print("Benchmarking Inference Latency & Model Sizes")
    print("=" * 60)
    benchmarks = benchmark_edge_models()
    for b in benchmarks:
        print(f"\n[{b['format']}] -> {b['file']}")
        print(f"  • Size: {b['size_mb']} MB ({b['compression_ratio']})")
        print(f"  • Latency: {b['latency_ms']} ms")
        print(f"  • Predictions: LSD={b['lsd_prob']}, Normal={b['normal_prob']}")
        print(f"  • Target: {b['target']}")
        print(f"  • Offline Ready: {b['offline_ready']}")
