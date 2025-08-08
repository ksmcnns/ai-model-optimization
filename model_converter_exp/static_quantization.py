import os
import numpy as np
import cv2
from onnxruntime.quantization import CalibrationDataReader, quantize_static, QuantType, QuantFormat

# Define paths
onnx_model_path = "./models/yolov8n.onnx"  # Path to your ONNX model
quantized_model_path = "./models/yolov8n_int8.onnx"  # Path to save the quantized model
calibration_images_dir = r"C:\Users\ksmcn\OneDrive\Masaüstü\calibration-dataset"  # Directory containing calibration images

# Step 1: Create a CalibrationDataReader
class ImageCalibrationDataReader(CalibrationDataReader):
    def __init__(self, image_paths):
        self.image_paths = image_paths
        self.idx = 0  # Index to track the current image
        self.input_name = "images"  # Input tensor name (update if different)

    def preprocess(self, image_path):
        # Load image
        frame = cv2.imread(image_path)
        # Resize to model input size (e.g., 640x640)
        frame = cv2.resize(frame, (640, 640))
        # Normalize to [0, 1]
        image_data = frame.astype(np.float32) / 255.0
        # Transpose from (H, W, C) to (C, H, W)
        image_data = np.transpose(image_data, (2, 0, 1))
        # Add batch dimension
        image_data = np.expand_dims(image_data, axis=0)
        return image_data

    def get_next(self):
        if self.idx >= len(self.image_paths):
            return None
        # Load and preprocess the next image
        image_path = self.image_paths[self.idx]
        input_data = self.preprocess(image_path)
        self.idx += 1
        return {self.input_name: input_data}  # Return as a dictionary

# Step 2: List all images in the calibration directory
image_paths = [os.path.join(calibration_images_dir, img) for img in os.listdir(calibration_images_dir) if img.endswith(('.jpg', '.png', '.jpeg'))]

# Step 3: Perform static quantization
data_reader = ImageCalibrationDataReader(image_paths)

quantize_static(
    model_input=onnx_model_path,  # Input ONNX model
    model_output=quantized_model_path,  # Output INT8 ONNX model
    calibration_data_reader=data_reader,  # Calibration data reader
    quant_format=QuantFormat.QOperator,  # Quantization format
    weight_type=QuantType.QInt8,  # INT8 weights
)

print(f"Quantized model saved to {quantized_model_path}")
