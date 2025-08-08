import torch
from torch.nn.utils import prune
from ultralytics import YOLO

# Load the YOLO model
model = YOLO('yolov8n.pt').model  # Access the raw PyTorch model


# Function to prune the YOLO model
def prune_yolo_model(model, amount=0.3):
    """
    Prune convolutional layers in the YOLO model.

    Args:
        model: The PyTorch model to prune.
        amount: The fraction of weights to prune.
    """
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            print(f"Pruning layer: {name}")
            prune.ln_structured(module, name="weight", amount=amount, n=2, dim=0)
            # Remove the pruning reparametrization for inference
            prune.remove(module, "weight")


# Apply pruning to the YOLO model
prune_yolo_model(model, amount=0.3)

# Save the pruned model
pruned_model_path = "./torch_pruned/yolov8n_pruned.pt"
torch.save({'model': model.state_dict()}, pruned_model_path)

print(f"Pruned model saved at {pruned_model_path}")
