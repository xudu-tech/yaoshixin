import os
import cv2
from ultralytics import YOLO
from pathlib import Path

# 配置路径
MODEL_PATH = r'D:\YOLO_Project\runs\detect\train3\weights\best.pt'  # 你的6分类模型
TRAIN_IMAGES_DIR = r'D:\YOLO_Project\medicine\images\train'
TRAIN_LABELS_DIR = r'D:\YOLO_Project\medicine\labels\train'
OUTPUT_DIR = r'D:\YOLO_Project\medicine_crops'  # 裁剪后的ROI存放位置

# 类别名映射（和你的temp_data.yaml保持一致）
CLASS_NAMES = {0: 'jgj', 1: 'heh', 2: 'jyh', 3: 'xch', 4: 'fyj', 5: 'blf'}

# 创建输出文件夹
for name in CLASS_NAMES.values():
    os.makedirs(os.path.join(OUTPUT_DIR, name), exist_ok=True)

# 加载YOLO模型
model = YOLO(MODEL_PATH)

# 遍历训练集图片
image_files = [f for f in os.listdir(TRAIN_IMAGES_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))]
print(f"共找到 {len(image_files)} 张图片，开始裁剪...")

crop_count = {name: 0 for name in CLASS_NAMES.values()}

for i, img_file in enumerate(image_files):
    img_path = os.path.join(TRAIN_IMAGES_DIR, img_file)

    # 读取图片
    img = cv2.imread(img_path)
    if img is None:
        continue

    # 用YOLO检测药盒
    results = model(img, verbose=False)

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for j, box in enumerate(boxes):
            # 获取检测框坐标和类别
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())

            # 只保留置信度>0.8的高质量裁剪
            if conf < 0.8:
                continue

            class_name = CLASS_NAMES.get(cls_id, 'unknown')
            if class_name == 'unknown':
                continue

            # 裁剪ROI
            crop = img[y1:y2, x1:x2]
            if crop.shape[0] < 20 or crop.shape[1] < 20:
                continue  # 太小了，跳过

            # 保存
            crop_name = f"{os.path.splitext(img_file)[0]}_crop{j}.jpg"
            crop_path = os.path.join(OUTPUT_DIR, class_name, crop_name)
            cv2.imwrite(crop_path, crop)
            crop_count[class_name] += 1

    if (i + 1) % 50 == 0:
        print(f"已处理 {i + 1}/{len(image_files)} 张...")

print("\n裁剪完成！各类别数量：")
for name, count in crop_count.items():
    print(f"  {name}: {count} 张")