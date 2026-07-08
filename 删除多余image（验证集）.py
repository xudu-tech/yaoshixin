import os

# 请确认这两个路径是否正确
images_dir = r'/medicine\images\val'
labels_dir = r'/medicine\labels\val'

# 获取所有图片文件名（不含扩展名）
image_names = {os.path.splitext(f)[0] for f in os.listdir(images_dir) if f.endswith('.jpg')}

# 删除没有对应图片的标注文件
deleted_count = 0
for txt_file in os.listdir(labels_dir):
    if not txt_file.endswith('.txt'):
        continue
    name = os.path.splitext(txt_file)[0]
    if name not in image_names:
        os.remove(os.path.join(labels_dir, txt_file))
        print(f"已删除多余标注：{txt_file}")
        deleted_count += 1

print(f"\n验证集清理完成！共删除 {deleted_count} 个无对应图片的标注文件。")