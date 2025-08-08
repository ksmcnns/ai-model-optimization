import os
import numpy as np
import cv2
from onnxruntime.quantization import quantize_static, QuantType, QuantFormat, CalibrationDataReader

# Define paths
onnx_model_path = "./models/yolov8n.onnx"  # Path to your ONNX model
quantized_model_path = "./models/yolov8n_int8.onnx"  # Path to save the quantized model
calibration_images_dir = r"C:\Users\ksmcn\calibration-dataset"  # Directory containing calibration images

# Step 1: List all valid images
image_paths = [
    os.path.join(calibration_images_dir, img)
    for img in os.listdir(calibration_images_dir)
    if img.endswith(('.jpg', '.png', '.jpeg'))
]

if not image_paths:
    print("Error: No valid images found in the calibration directory.")
    exit()

# Step 2: Define a custom CalibrationDataReader
class ImageDataReader(CalibrationDataReader):
    def __init__(self, image_paths):
        self.image_paths = image_paths
        self.index = 0

    def get_next(self):
        if self.index >= len(self.image_paths):
            return None

        image_path = self.image_paths[self.index]
        self.index += 1

        # Read image
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not read image: {image_path}. Skipping.")
            return self.get_next()  # Skip to the next image

        # Resize to model input size (e.g., 640x640)
        frame = cv2.resize(frame, (640, 640))
        # Normalize to [0, 1]
        image_data = frame.astype(np.float32) / 255.0
        # Transpose from (H, W, C) to (C, H, W)
        image_data = np.transpose(image_data, (2, 0, 1))
        # Add batch dimension
        image_data = np.expand_dims(image_data, axis=0)

        return {"images": image_data}

# Step 3: Perform static quantization
try:
    calibration_data_reader = ImageDataReader(image_paths)
    quantize_static(
        model_input=onnx_model_path,  # Input ONNX model
        model_output=quantized_model_path,  # Output INT8 ONNX model
        calibration_data_reader=calibration_data_reader,  # Pass the CalibrationDataReader
        quant_format=QuantFormat.QOperator,  # Quantization format
        weight_type=QuantType.QInt8,  # INT8 weights
    )
    print(f"Quantized model saved to {quantized_model_path}")
except Exception as e:
    print(f"Error during quantization: {e}")