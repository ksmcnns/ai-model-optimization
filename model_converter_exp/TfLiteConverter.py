from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.export(format="openvino", imgsz=640)  # Daha küçük giriş boyutları

