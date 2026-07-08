import torch
import torch.nn as nn
from torchvision import models

MODEL_PATH = r'D:\YOLO_Project\feature_extractor_resnet.pth'
ONNX_PATH = r'D:\YOLO_Project\feature_extractor_resnet.onnx'
FEATURE_DIM = 512
IMAGE_SIZE = 224

# 加载 ResNet18
checkpoint = torch.load(MODEL_PATH, map_location='cpu')
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, FEATURE_DIM)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 导出 ONNX（opset=12，固定输入形状，不加 dynamic_axes）
dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    opset_version=12,
    input_names=['input'],
    output_names=['feature']
)

print(f'✅ ONNX模型已保存到: {ONNX_PATH}')