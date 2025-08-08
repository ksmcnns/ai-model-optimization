from ultralytics import YOLO
import torch.onnx

## An instance of your model
model = YOLO('yolov5n.pt')
model.info()
## Export the model
torch_out = model.export(format='openvino', imgsz=640)