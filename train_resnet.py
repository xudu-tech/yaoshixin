import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader

# ==================== 配置 ====================
DATA_DIR = r'D:\YOLO_Project\medicine_crops'          # 你裁剪好的6个药品文件夹
OUTPUT_MODEL = r'D:\YOLO_Project\feature_extractor_resnet.pth'
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
IMAGE_SIZE = 224
FEATURE_DIM = 512





# ==================== 数据准备 ====================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

class_names = dataset.classes
num_classes = len(class_names)
print(f"类别数: {num_classes}")
print(f"类别名: {class_names}")
print(f"总图片数: {len(dataset)}")

# ==================== 模型 ====================
# 使用 ResNet18（只有标准卷积，无深度可分离卷积，无 dilations，完美兼容 RK3588 NPU）
model = models.resnet18(pretrained=True)
# 替换最后的全连接层，输出 512 维特征向量
model.fc = nn.Linear(model.fc.in_features, FEATURE_DIM)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

# ==================== 损失函数与优化器 ====================
criterion = nn.TripletMarginLoss(margin=0.3)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==================== 训练循环 ====================
print(f"\n使用设备: {device}")
print(f"开始训练...\n")

best_loss = float('inf')

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    batch_count = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        features = model(images)

        if len(images) >= 3:
            anchor = features[0::3]
            positive = features[1::3]
            negative = features[2::3]

            min_len = min(len(anchor), len(positive), len(negative))
            anchor, positive, negative = anchor[:min_len], positive[:min_len], negative[:min_len]

            if min_len > 0:
                loss = criterion(anchor, positive, negative)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                batch_count += 1

    avg_loss = total_loss / max(batch_count, 1)
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    # 自动保存最优模型
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save({
            'model_state_dict': model.state_dict(),
            'class_names': class_names,
            'feature_dim': FEATURE_DIM
        }, OUTPUT_MODEL)
        print(f"已保存最优模型 (Loss: {best_loss:.4f})")

print(f"\n训练完成！最优Loss: {best_loss:.4f}")
print(f"最优模型已保存到: {OUTPUT_MODEL}")