import time
import cv2
from ultralytics import YOLO

# Load the quantized ONNX model
model_path = r"C:\Users\ksmcn\PycharmProjects\modelConverter\torch_pruned\yolov8n_pruned.pt"
model = YOLO(model_path)

# Open the webcam
video_source = 0  # Webcam
cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    print(f"Error: Could not open video source: {video_source}")
    exit()

print("Object detection started...")
frame_count = 0
total_time = 0

while cap.isOpened():
    ret, frame = cap.read()
    start_time = time.time()

    if not ret:
        print("End of video or cannot read the frame.")
        break

    # Resize frame to match model input size (1280x1280)
    resized_frame = cv2.resize(frame, (640,640))  # Resize to model's required shape
    # Ensure correct shape before passing to YOLO model
    print(f"Input shape before inference: {resized_frame.shape}")

    # Run inference
    results = model.track(resized_frame, persist=True)  # Use detect() if track() is not needed

    # Draw results on frame
    annotated_frame = results[0].plot()
    cv2.imshow("YOLO Object Detection", annotated_frame)

    # FPS calculation
    end_time = time.time()
    elapsed_time = end_time - start_time
    total_time += elapsed_time
    frame_count += 1
    avg_fps = frame_count / total_time if total_time > 0 else 0

    print(f"Average FPS: {avg_fps:.2f}")

    # Break loop if 'Enter' is pressed
    if cv2.waitKey(1) & 0xFF == 13:
        break

cap.release()
cv2.destroyAllWindows()
