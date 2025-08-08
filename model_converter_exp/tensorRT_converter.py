import torch
from torch_tensorrt import compile
from ultralytics import YOLO

# YOLOv8 modelini yükle
model = YOLO('yolov8n.pt').model  # PyTorch modeline erişim
model.eval()

# Örnek giriş boyutlarını tanımlayın (1, 3, 640, 640)
example_input = torch.randn(1, 3, 640, 640).cuda()

# TensorRT optimizasyonu (FP16)
trt_model = compile(
    model,
    inputs=[torch_tensorrt.Input(example_input.shape)],  # Giriş boyutları
    enabled_precisions={torch.float16},  # FP16 hassasiyeti
    truncate_long_and_double=True,  # TensorRT limitleri için
    workspace_size=1 << 30  # 1 GB çalışma alanı
)

# TensorRT modelini kaydet
torch.jit.save(trt_model, "yolov8n_fp16_trt.ts")
print("Model TensorRT formatında kaydedildi.")
