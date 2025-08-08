import onnx
from onnx_tf.backend import prepare

# Load the ONNX model
onnx_model_path = "./models/dynamic_quantized.onnx"
onnx_model = onnx.load(onnx_model_path)

# Convert to TensorFlow
tf_rep = prepare(onnx_model)

# Export the model to .pb format
tf_rep.export_graph("./models/saved_model/model.pb")

import tensorflow as tf

# Convert the TensorFlow model to TFLite format
converter = tf.lite.TFLiteConverter.from_saved_model("./models/model.pb")
tflite_model = converter.convert()

# Save the TFLite model
with open("model.tflite", "wb") as f:
    f.write(tflite_model)

print("Model successfully converted to TFLite format.")