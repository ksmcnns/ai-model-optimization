import torch
import torch.nn.utils.prune as prune
from ultralytics import YOLO

def prune_model(model,amount=0.3):
    for module in model.modules():
        if isinstance(module,torch.nn.Conv2d):
            prune.l1_unstructured(module,name='weight',amount=amount)
            prune.remove(module,'weight')
    return model

model = YOLO('yolo11n.pt')

dataset_yaml = r'C:\Users\ksmcn\PycharmProjects\openvino\datasets\coco128\coco128.yaml'
results = model.val(data= dataset_yaml)
print(f"mAP50-95: {results.box.map}")

torch_model = model.model
print(torch_model)

print("Pruning model...")
pruned_torch_model = prune_model(torch_model,amount=0.1)
print("Model pruned")

model.model = pruned_torch_model
model.save('yolo11n_pruned.pt')

print('Pruned model saved')

model = YOLO('yolo11n_pruned.pt')
results = model.val(data = dataset_yaml)
print(f"mAP50-95: {results.box.map}")


