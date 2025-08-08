import torch
import torch.quantization
from ultralytics import YOLO

# Load and quantize the model
model_path = r"C:\Users\ksmcn\PycharmProjects\modelConverter\bestv11n_pruned.pt"
model = YOLO(model_path).model.eval()

quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)

# Save the full model (NOT just state_dict!)
quantized_model_path = r"C:\Users\ksmcn\PycharmProjects\modelConverter\bestv11n_dynamic_quantized.pt"
torch.save(quantized_model, quantized_model_path)
print(f"✅ Dynamic Quantized model saved at {quantized_model_path}")
