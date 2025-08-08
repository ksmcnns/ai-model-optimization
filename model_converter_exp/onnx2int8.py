import os
import cv2
import numpy as np
import tensorflow as tf

# Paths
saved_model_dir = r'C:\Users\ksmcn\PycharmProjects\modelConverter\bestv11n_saved_model'
tflite_model_path = r'C:\Users\ksmcn\PycharmProjects\modelConverter\model.tflite'
val_images_path = r'C:\Users\ksmcn\OneDrive\Masaüstü\military-object-dataset\val\images'  # Path to your validation images
image_size = (640, 640)  # Model's input size

# Step 1: Representative Dataset Generator
def representative_data_gen():
    # List all image files in the validation folder
    image_files = [os.path.join(val_images_path, f) for f in os.listdir(val_images_path) if f.endswith(('.jpg', '.png', '.jpeg'))]

    for img_path in image_files:
        # Read the image
        img = cv2.imread(img_path)

        # Check if the image was successfully loaded
        if img is None:
            print(f"Warning: Unable to load image {img_path}. Skipping...")
            continue

        # Preprocess the image
        img = cv2.resize(img, image_size)  # Resize to model's input size
        img = img.astype(np.float32) / 255.0  # Normalize to [0, 1]
        img = np.expand_dims(img, axis=0)  # Add batch dimension
        yield [img]

# Step 2: Load the TensorFlow SavedModel
print("Loading TensorFlow SavedModel...")
model = tf.saved_model.load(saved_model_dir)

# Step 3: Convert to TFLite with INT8 Quantization
print("Converting SavedModel to TFLite with INT8 quantization...")
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen  # Use representative dataset for calibration
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8  # Quantize inputs to INT8
converter.inference_output_type = tf.int8  # Quantize outputs to INT8

# Convert the model
tflite_model = converter.convert()

# Step 4: Save the TFLite model
print(f"Saving quantized TFLite model to {tflite_model_path}...")
with open(tflite_model_path, 'wb') as f:
    f.write(tflite_model)

print("Quantized TFLite model saved successfully!")
