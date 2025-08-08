import cv2
import numpy as np
import onnxruntime as ort

# Path to the quantized model
quantized_model_path = "./models/yolov8n_int8.onnx"

# Load the ONNX model
session = ort.InferenceSession(quantized_model_path, providers=["CPUExecutionProvider"])

# Get input and output details
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Define input image size (adjust as per your model's requirements)
input_height, input_width = 640, 640  # Replace with your model's input size if different

# Open the webcam
cap = cv2.VideoCapture(0)  # Use 0 for default webcam

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting webcam... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Preprocess the frame
    img = cv2.resize(frame, (input_width, input_height))  # Resize to model input size
    img = img.astype(np.float32) / 255.0  # Normalize to [0, 1]
    img = np.transpose(img, (2, 0, 1))  # Convert (H, W, C) to (C, H, W)
    img = np.expand_dims(img, axis=0)  # Add batch dimension

    # Run inference
    results = session.run([output_name], {input_name: img})

    # Postprocess the results
    detections = results[0][0]  # Assuming the first output contains detection data
    for detection in detections:
        x1, y1, x2, y2, score, class_id = detection[:6]
        if score > 0.5:  # Confidence threshold
            # Scale the coordinates back to the original frame size
            x1 = int(x1 * frame.shape[1])
            y1 = int(y1 * frame.shape[0])
            x2 = int(x2 * frame.shape[1])
            y2 = int(y2 * frame.shape[0])
            label = f"Class {int(class_id)}: {score:.2f}"

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Display the frame with detections
    cv2.imshow("Webcam Test with Quantized Model", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
