import tensorflow as tf
import numpy as np
model_path = r'C:\Users\ksmcn\PycharmProjects\modelConverter\yolov5nu.onnx'

from onnx_tf.backend import prepare
import onnx

# Load ONNX model
onnx_model = onnx.load("yolov5nu.onnx")

# Convert ONNX to TensorFlow model
tf_model = prepare(onnx_model)
tf_model.export_graph("yolo_tf_saved_model")

# Load the ONNX model as TensorFlow
converter = tf.lite.TFLiteConverter.from_saved_model(model_path)

# Apply INT8 quantization
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = lambda: [
    [np.random.rand(1, 320, 320, 3).astype(np.float32)] for _ in range(100)
]

# Convert and save the INT8 quantized model
tflite_model = converter.convert()
with open("yolo_int8.tflite", "wb") as f:
    f.write(tflite_model)
