from ultralytics import YOLO
model = YOLO("yolov3-tinyu.pt")
model.export(format="tflite", imgsz=640)  # Daha küçük giriş boyutları

