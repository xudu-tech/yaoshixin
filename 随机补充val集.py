import os
import random
import shutil

# 路径配置
train_images_dir = r'D:\YOLO_Project\medicine\images\train'
train_labels_dir = r'D:\YOLO_Project\medicine\labels\train'
val_images_dir = r'D:\YOLO_Project\medicine\images\val'
val_labels_dir = r'D:\YOLO_Project\medicine\labels\val'

# 确保所有文件夹存在
os.makedirs(val_images_dir, exist_ok=True)
os.makedirs(val_labels_dir, exist_ok=True)

# 支持的图片格式
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')


def get_image_files(directory):
    """获取目录下所有图片文件名（不含扩展名）"""
    return [os.path.splitext(f)[0] for f in os.listdir(directory) if f.lower().endswith(IMAGE_EXTENSIONS)]


def get_image_files_with_ext(directory):
    """获取目录下所有图片文件名（含扩展名）"""
    return [f for f in os.listdir(directory) if f.lower().endswith(IMAGE_EXTENSIONS)]


# ========== 第一步：把验证集所有文件移回训练集 ==========
print("=" * 50)
print("第一步：将验证集所有文件移回训练集")
print("=" * 50)

val_images = get_image_files_with_ext(val_images_dir)
print(f"验证集现有 {len(val_images)} 张图片")

moved_back = 0
for img_file in val_images:
    name = os.path.splitext(img_file)[0]
    ext = os.path.splitext(img_file)[1]

    # 移动图片
    src_img = os.path.join(val_images_dir, img_file)
    dst_img = os.path.join(train_images_dir, img_file)
    shutil.move(src_img, dst_img)

    # 移动对应的标注文件
    src_txt = os.path.join(val_labels_dir, f"{name}.txt")
    if os.path.exists(src_txt):
        dst_txt = os.path.join(train_labels_dir, f"{name}.txt")
        shutil.move(src_txt, dst_txt)

    print(f"已移回训练集：{name}")
    moved_back += 1

print(f"\n第一步完成！共将 {moved_back} 张图片及对应标注移回训练集。\n")

# ========== 第二步：重新随机抽取1/10作为验证集 ==========
print("=" * 50)
print("第二步：从训练集中随机抽取1/10作为新验证集")
print("=" * 50)

# 获取合并后训练集中的所有图片
train_images = get_image_files(train_images_dir)
total_count = len(train_images)
num_to_move = max(1, total_count // 10)

print(f"合并后训练集共有 {total_count} 张图片")
print(f"将随机抽取 {num_to_move} 张移动到验证集（比例：{num_to_move / total_count * 100:.1f}%）")

# 随机抽取
selected = random.sample(train_images, num_to_move)

# 移动文件
moved_count = 0
for name in selected:
    # 查找图片文件的实际扩展名
    src_img = None
    for ext in IMAGE_EXTENSIONS:
        possible_path = os.path.join(train_images_dir, f"{name}{ext}")
        if os.path.exists(possible_path):
            src_img = possible_path
            dst_img = os.path.join(val_images_dir, f"{name}{ext}")
            break

    if src_img is None:
        print(f"警告：找不到图片文件 {name}.*")
        continue

    # 移动图片
    shutil.move(src_img, dst_img)

    # 移动对应的标注文件
    src_txt = os.path.join(train_labels_dir, f"{name}.txt")
    dst_txt = os.path.join(val_labels_dir, f"{name}.txt")
    if os.path.exists(src_txt):
        shutil.move(src_txt, dst_txt)
    else:
        print(f"警告：{name} 没有对应的标注文件")

    print(f"已移动到验证集：{name}")
    moved_count += 1

print(f"\n第二步完成！共移动 {moved_count} 张图片及对应标注到验证集。")

# ========== 最终统计 ==========
print("\n" + "=" * 50)
print("最终数据集分布")
print("=" * 50)
final_train = len(get_image_files(train_images_dir))
final_val = len(get_image_files(val_images_dir))
print(f"训练集：{final_train} 张")
print(f"验证集：{final_val} 张")
print(f"总计：{final_train + final_val} 张")