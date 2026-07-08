from ultralytics import YOLO
import yaml
import os
# 获取当前脚本所在的绝对路径，确保各处路径一致
base_dir = os.path.dirname(os.path.abspath(__file__))
# 1. 创建临时yaml文件
data_config = {
    'path': os.path.join(base_dir, 'medicine'),  # 数据集根目录
    'train': 'images/train',  # 训练图片相对于path的路径
    'val': 'images/val',      # 验证图片相对于path的路径
    'names': {
        0: 'jgj',
        1: 'heh',
        2: 'jyh',
        3: 'xch',
        4: 'fyj',
        5: 'blf',
    }
}
# 2. 确保临时文件写入到正确的绝对路径
temp_yaml = os.path.join(base_dir, 'temp_data.yaml')
with open(temp_yaml, 'w', encoding='utf-8') as f:
    yaml.dump(data_config, f, allow_unicode=True)
print(f"临时配置文件已创建: {temp_yaml}")
# 3. 加载模型（确保 yolov8n.pt 在 base_dir 下）
model = YOLO(os.path.join(base_dir, 'yolov8n.pt'))
# 4. 开始训练
model.train(
    data=temp_yaml,  # 使用相同的变量，确保路径一致
    epochs=50,
    imgsz=416,
    batch=16,
    # 以下是增强泛化能力的关键参数
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=10,


    translate=0.1,
    scale=0.5,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.0,
    copy_paste=0.0,
)