import os

# 请务必确认这两个路径是否正确
images_dir = r'D:\YOLO检测代码\medicine\images\train'
labels_dir = r'D:\YOLO检测代码\medicine\labels\train'

# 获取所有图片文件名（不含扩展名）
image_names = {os.path.splitext(f)[0] for f in os.listdir(images_dir) if f.endswith('.jpg')}

# 删除那些有标注文件但没对应图片的txt
deleted_count = 0
for txt_file in os.listdir(labels_dir):
    if not txt_file.endswith('.txt'):
        continue
    name = os.path.splitext(txt_file)[0]
    if name not in image_names:
        file_path = os.path.join(labels_dir, txt_file)
        os.remove(file_path)
        deleted_count += 1
        print(f"已删除: {txt_file}")

print(f"\n完成！共删除 {deleted_count} 个多余标注文件。")