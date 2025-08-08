import sys
import cv2
import numpy as np
from openvino.runtime import Core

# OpenVINO model paths
model_xml = r"C:\Users\ksmcn\PycharmProjects\modelConverter\yolov5nu_openvino_model\yolov5nu.xml"
model_bin = r"C:\Users\ksmcn\PycharmProjects\modelConverter\yolov5nu_openvino_model\yolov5nu.bin"

# Initialize OpenVINO runtime
ie = Core()
model = ie.read_model(model=model_xml, weights=model_bin)
compiled_model = ie.compile_model(model=model, device_name="CPU")  # Use "MYRIAD" for Intel Movidius VPU

# Get input and output layers
input_layer = compiled_model.input(0)
output_layer = compiled_model.outputs[0]

# Class names (update with your model's actual class names)
names = {i: f"Class {i}" for i in range(100)}

# Open video source
video_source = 0  # Use 0 for webcam or specify a video file path
cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print(f"Error: Could not open video source: {video_source}")
    exit()

print("Object detection started with OpenVINO...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or cannot read the frame.")
        break

    # Preprocess the frame
    input_shape = input_layer.shape[2:]  # Model's input shape
    preprocessed_frame = cv2.resize(frame, (input_shape[1], input_shape[0]))
    preprocessed_frame = preprocessed_frame.transpose(2, 0, 1)  # HWC to CHW
    preprocessed_frame = np.expand_dims(preprocessed_frame, axis=0)  # Add batch dimension
    preprocessed_frame = preprocessed_frame.astype(np.float32) / 255.0

    # Perform inference
    results = compiled_model([preprocessed_frame])[output_layer]

    # Process detections
    for detection in results[0]:  # Iterate over detections
        # Check if detection is valid
        if detection[4] > 0.5:  # Confidence threshold
            x_min, y_min, x_max, y_max = (
                int(detection[0] * frame.shape[1]),
                int(detection[1] * frame.shape[0]),
                int(detection[2] * frame.shape[1]),
                int(detection[3] * frame.shape[0]),
            )
            conf = detection[4]
            class_id = int(detection[5])
            label = f"{names.get(class_id, 'unknown')} {conf:.2f}"

            # Draw bounding box and label
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
            cv2.putText(
                frame, label, (x_min, y_min - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1
            )

    # Display the frame with detections
    cv2.imshow("OpenVINO Object Detection", frame)

    # Break loop if 'Enter' is pressed
    if cv2.waitKey(1) & 0xFF == 13:
        break

# Release video resources
cap.release()
cv2.destroyAllWindows()
