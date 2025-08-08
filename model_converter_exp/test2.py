import time
import cv2
from ultralytics import YOLO

# Define paths
pruned_model_path = r"C:\Users\ksmcn\PycharmProjects\modelConverter\best_pruned.pt"  # Ensure this is a valid YOLO model
data_yaml_path = r"C:\Users\ksmcn\military-object-dataset\data.yaml"

# Load the pruned model directly
try:
    model = YOLO(pruned_model_path)
    print("Pruned model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Validate the model on the test dataset
print("Validating the model...")
validation_results = model.val(data=data_yaml_path)  # Use your dataset's YAML file
print(f"Validation results: {validation_results}")

# Open a webcam or video source for live inference
video_source = 0  # Use 0 for webcam, or replace with a video file path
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

    # Resize frame to model's input size (640x640)
    resized_frame = cv2.resize(frame, (640, 640))

    # Run inference
    results = model.predict(source=resized_frame, imgsz=640)  # Inference with resized frame

    # Draw results on the frame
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
