import os

# 请确认这两个路径是否正确
images_dir = r'/medicine\images\train'
labels_dir = r'/medicine\labels\train'

# 获取所有标注文件名（不含扩展名）
label_names = {os.path.splitext(f)[0] for f in os.listdir(labels_dir) if f.endswith('.txt')}

# 删除没有对应标注的图片
deleted_count = 0
for img_file in os.listdir(images_dir):
    if not img_file.endswith('.jpg'):
        continue
    name = os.path.splitext(img_file)[0]
    if name not in label_names:
        os.remove(os.path.join(images_dir, img_file))
        print(f"已删除：{img_file}")
        deleted_count += 1

print(f"\n清理完成！共删除 {deleted_count} 张无标注图片。")